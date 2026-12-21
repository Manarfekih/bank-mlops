
import os

import mlflow

from training.train_mlflow import EXPERIMENT


def best_run():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              order_by=["metrics.roc_auc DESC"])
    if runs.empty:
        raise SystemExit("No runs found. Run training/train_mlflow.py first.")
    return runs.iloc[0], runs


if __name__ == "__main__":
    best, runs = best_run()
    cols = ["tags.mlflow.runName", "metrics.roc_auc", "metrics.accuracy", "run_id"]
    print(runs[[c for c in cols if c in runs.columns]].to_string(index=False))
    print(f"\nBest run: {best['tags.mlflow.runName']}  (roc_auc={best['metrics.roc_auc']:.4f})")
