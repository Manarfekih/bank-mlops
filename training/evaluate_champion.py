"""Final step of the model work: score the champion ONCE on the held-out TEST set.

Use the same --data and --max-rows as for train_mlflow, so the split is identical.

    python -m training.evaluate_champion --data data/train.csv
"""
import argparse
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from registry.register_model import MODEL_NAME
from training.features import load_data, split_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")

    X, y = load_data(args.data, args.max_rows)
    _, _, X_test, _, _, y_test = split_data(X, y)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"TEST ROC-AUC of the champion: {auc:.4f}\n")
    print(classification_report(y_test, proba > 0.5))
    print("Confusion matrix (rows = truth, columns = prediction):")
    print(confusion_matrix(y_test, proba > 0.5))

    # keep the result next to the model in MLflow
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    MlflowClient().log_metric(version.run_id, "test_roc_auc", auc)
    print(f"\nLogged test_roc_auc on run {version.run_id}")
