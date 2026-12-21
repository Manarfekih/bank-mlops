
import argparse
import os

import mlflow
from sklearn.metrics import roc_auc_score

from training.features import build_pipeline, lightgbm_model, load_data, split_data
from training.train_mlflow import EXPERIMENT


def main(data_path, max_rows):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    mlflow.sklearn.autolog()  

    X, y = load_data(data_path, max_rows)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    with mlflow.start_run(run_name="autolog_lightgbm"):
        pipe = build_pipeline(lightgbm_model())
        pipe.fit(X_train, y_train)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        mlflow.log_metric("roc_auc", auc)  
        print(f"autolog_lightgbm roc_auc={auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    main(args.data, args.max_rows)
