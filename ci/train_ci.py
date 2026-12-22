
import os
import sys

import joblib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from data.generate_data import make_synthetic
from training.features import FEATURES, TARGET, build_pipeline, lightgbm_model


def train_and_save(out_path, n=3000):
    df = make_synthetic(n)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=42)
    pipe = build_pipeline(lightgbm_model(n_estimators=50))
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(pipe, out_path)
    return auc


if __name__ == "__main__":
    path = "api/model/model.joblib"
    if os.path.exists(path) and "--force" not in sys.argv:
        print(f"{path} already exists: using the committed model.")
    else:
        print(f"Trained a synthetic model, roc_auc={train_and_save(path):.3f}")
