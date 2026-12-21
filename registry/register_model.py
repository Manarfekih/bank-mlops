
import os

import mlflow
from mlflow import MlflowClient

from training.read_runs import best_run

MODEL_NAME = "bank-term-deposit"

if __name__ == "__main__":
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )

    best, _ = best_run()

    version = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)
    print(f"Registered {MODEL_NAME} version {version.version} -> alias 'champion'")
