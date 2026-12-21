
import os
import sys

import mlflow
from mlflow import MlflowClient

from registry.register_model import MODEL_NAME

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m registry.move_alias <version>")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", sys.argv[1])
    print(f"Alias 'champion' now points to version {sys.argv[1]}")
