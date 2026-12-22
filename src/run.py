from pathlib import Path

from pipeline import run_pipeline


if __name__ == '__main__':
    base_dir = Path(__file__).parent

    db_path = base_dir / 'data' / 'nslkdd.db'
    model_path = base_dir / 'models' / 'mlp_model.pth'
    preprocessing_path = base_dir / 'models' / 'preprocessing.pkl'
    output_path = base_dir / 'output' / 'predictions.csv'

    run_pipeline(
        db_path=db_path,
        model_path=model_path,
        preprocessing_path=preprocessing_path,
        output_path=output_path
    )
