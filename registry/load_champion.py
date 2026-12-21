
import os

import mlflow.sklearn

from data.generate_data import make_synthetic
from registry.register_model import MODEL_NAME
from training.features import FEATURES

if __name__ == "__main__":
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    sample = make_synthetic(3)[FEATURES] 
    print(model.predict_proba(sample)[:, 1])
