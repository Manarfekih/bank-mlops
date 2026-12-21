
import os

import joblib
import mlflow.sklearn

from registry.register_model import MODEL_NAME

if __name__ == "__main__":
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    clf = model.named_steps["clf"]
    if "device" in clf.get_params():     
        clf.set_params(device="cpu")
    os.makedirs("api/model", exist_ok=True)
    joblib.dump(model, "api/model/model.joblib")
    print("Saved api/model/model.joblib")
