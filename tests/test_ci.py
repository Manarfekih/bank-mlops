import os

from ci.train_ci import train_and_save
from data.generate_data import make_synthetic
from training.features import FEATURES, TARGET


def test_synthetic_data_has_expected_columns():
    df = make_synthetic(200)
    assert set(FEATURES + [TARGET]).issubset(df.columns)
    assert set(df[TARGET].unique()) <= {0, 1}


def test_training_beats_random_and_saves_model(tmp_path):
    out = str(tmp_path / "model.joblib")
    auc = train_and_save(out)
    assert os.path.exists(out)
    assert auc > 0.6  # better than random guessing (0.5)
