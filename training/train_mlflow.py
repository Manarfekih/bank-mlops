import argparse
import warnings
import os

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, roc_auc_score

from training.features import (build_pipeline, lightgbm_model, load_data,
                               logistic_regression, split_data, xgboost_model)

warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")  

EXPERIMENT = "bank-term-deposit"



RUNS = [
    #Baseline
    ("logreg", lambda pos: logistic_regression(),
     {"model_type": "logreg"}),

    ("lightgbm", lambda pos: lightgbm_model(
        n_estimators=500, num_leaves=31
    ), {
        "model_type": "lightgbm",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31
    }),

    ("lightgbm_small", lambda pos: lightgbm_model(
        n_estimators=200, num_leaves=15
    ), {
        "model_type": "lightgbm",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15
    }),

    ("xgboost", lambda pos: xgboost_model(
        pos, n_estimators=300, max_depth=4
    ), {
        "model_type": "xgboost",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4
    }),
]



def main(data_path, max_rows):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)

    X, y = load_data(data_path, max_rows)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)  # X_test stays untouched here

    for name, make_model, params in RUNS:
        with mlflow.start_run(run_name=name):
            pipe = build_pipeline(make_model(y_train.mean()))
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_val)[:, 1]          
            auc = roc_auc_score(y_val, proba)
            acc = accuracy_score(y_val, proba > 0.5)

            mlflow.log_params(params)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_metric("roc_auc", auc)          
            mlflow.log_metric("accuracy", acc)
            predictions = pipe.predict(X_val)

            mlflow.sklearn.log_model(
                pipe,
                "model",
                signature=infer_signature(X_val, predictions)
            )
            print(f"{name:12s} roc_auc={auc:.4f} accuracy={acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    main(args.data, args.max_rows)
