import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model import Net

CAT_COLS = ['protocol_type', 'service', 'flag']


def extract_data(db_path: Path | str) -> pd.DataFrame:
    """Извлекает все записи сетевых соединений из SQLite-базы данных."""
    path = Path(db_path)
    if not path.exists():
        print(f'Ошибка: файл базы данных не найден: {path}')
        raise SystemExit(1)

    try:
        conn = sqlite3.connect(path)
        df = pd.read_sql('SELECT * FROM connections ORDER BY id', conn)
        conn.close()
    except sqlite3.Error as e:
        print(f'Ошибка при чтении базы данных {path}: {e}')
        raise SystemExit(1)

    return df


def transform_features(df: pd.DataFrame, preprocessing_path: Path | str) -> torch.Tensor:
    """Применяет сохранённые encoder и scaler к признакам из DataFrame."""
    path = Path(preprocessing_path)
    try:
        prep = joblib.load(path)
    except FileNotFoundError:
        print(f'Ошибка: файл предобработки не найден: {path}')
        raise SystemExit(1)
    except Exception as e:
        print(f'Ошибка при загрузке файла предобработки {path}: {e}')
        raise SystemExit(1)

    features = prep['features']
    encoder = prep['encoder']
    scaler = prep['scaler']

    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        print(f'Ошибка: в данных отсутствуют необходимые колонки: {missing_cols}')
        raise SystemExit(1)

    df_selected = df[features]
    cat_cols = [col for col in features if col in CAT_COLS]
    num_cols = [col for col in features if col not in CAT_COLS]

    X_cat = encoder.transform(df_selected[cat_cols])
    X_num = scaler.transform(df_selected[num_cols])

    X_np = np.hstack([X_cat, X_num])
    return torch.tensor(X_np, dtype=torch.float32)


def load_model(model_path: Path | str, input_dim: int) -> nn.Module:
    """Загружает веса обученной модели Net и переводит её в режим инференса."""
    path = Path(model_path)
    try:
        state_dict = torch.load(path, map_location='cpu', weights_only=True)
    except FileNotFoundError:
        print(f'Ошибка: файл весов модели не найден: {path}')
        raise SystemExit(1)
    except Exception as e:
        print(f'Ошибка при загрузке весов модели {path}: {e}')
        raise SystemExit(1)

    model = Net(input_dim=input_dim)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict(model: nn.Module, X: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Выполняет предсказание классов и вероятностей атаки на тензоре признаков."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        predictions = torch.argmax(logits, dim=1).numpy()
        probabilities = torch.softmax(logits, dim=1).numpy()
        attack_prob = probabilities[:, 1]

    return predictions, attack_prob


def run_pipeline(
    db_path: Path | str,
    model_path: Path | str,
    preprocessing_path: Path | str,
    output_path: Path | str
) -> None:
    """Запускает полный ETL-пайплайн: извлечение, предобработка, инференс и сохранение в CSV."""
    df = extract_data(db_path)
    print(f'[1/4] Extract: извлечено {len(df)} строк из базы данных.')

    X = transform_features(df, preprocessing_path)
    print(f'[2/4] Transform: сформирован тензор формы {tuple(X.shape)}.')

    model = load_model(model_path, input_dim=X.shape[1])
    predictions, attack_prob = predict(model, X)
    attack_count = int((predictions == 1).sum())
    print(f'[3/4] Predict: выполнено {len(predictions)} прогнозов, обнаружено атак: {attack_count}.')

    if len(predictions) != len(df):
        print(
            f'Ошибка валидации: число прогнозов ({len(predictions)}) '
            f'не совпадает с числом строк в базе ({len(df)}). Файл не записан.'
        )
        raise SystemExit(1)

    out_file = Path(output_path)
    try:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        result_df = pd.DataFrame({
            'id': df['id'],
            'prediction': predictions,
            'attack_probability': attack_prob
        })
        result_df.to_csv(out_file, index=False)
        print(f'[4/4] Load: прогнозы успешно сохранены в {out_file}.')
    except OSError as e:
        print(f'Ошибка при сохранении выходного файла {out_file}: {e}')
        raise SystemExit(1)
