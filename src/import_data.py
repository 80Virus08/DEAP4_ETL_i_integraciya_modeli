import os
import sqlite3
from pathlib import Path

import joblib
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

FEATURES = [
    'protocol_type', 'service', 'flag',
    'duration', 'src_bytes', 'dst_bytes', 'logged_in', 'wrong_fragment',
    'count', 'srv_count', 'serror_rate', 'rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_serror_rate', 'dst_host_rerror_rate'
]

CAT_COLS = ['protocol_type', 'service', 'flag']


def main() -> None:
    """Скачивает NSL-KDD, обучает preprocessing на train и импортирует test в SQLite."""
    base_dir = Path(__file__).parent
    data_dir = base_dir / 'data'
    models_dir = base_dir / 'models'
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = kagglehub.dataset_download('hassan06/nslkdd')
    train_file = os.path.join(dataset_path, 'KDDTrain+.txt')
    test_file = os.path.join(dataset_path, 'KDDTest+.txt')

    df_train = pd.read_csv(train_file, header=None, names=COLUMNS)
    df_test = pd.read_csv(test_file, header=None, names=COLUMNS)

    X = df_train[FEATURES]
    y = (df_train['label'] != 'normal').astype(int)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    num_cols = [col for col in FEATURES if col not in CAT_COLS]

    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    encoder.fit(X_tr[CAT_COLS])

    scaler = StandardScaler()
    scaler.fit(X_tr[num_cols])

    preprocessing_path = models_dir / 'preprocessing.pkl'
    joblib.dump(
        {'scaler': scaler, 'encoder': encoder, 'features': FEATURES},
        preprocessing_path
    )

    df_test_db = df_test.drop(columns=['difficulty']).copy()
    df_test_db['is_attack'] = (df_test_db['label'] != 'normal').astype(int)

    db_path = data_dir / 'nslkdd.db'
    conn = sqlite3.connect(db_path)
    df_test_db.to_sql('connections', conn, if_exists='replace', index_label='id')
    conn.close()

    print(f'Размер обучающей части (X_tr): {len(X_tr)} строк')
    print(f'Размер тестовой выборки в БД:  {len(df_test_db)} строк')
    print(f'Preprocessing сохранён в:      {preprocessing_path}')


if __name__ == '__main__':
    main()
