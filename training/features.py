"""Shared code: columns, preprocessing and models (same choices as the Kaggle notebook).

Every script (notebook, MLflow training, CI) imports from here,
so the preprocessing is written only once.
"""
import os

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

TARGET = "y"

# --- Columns, grouped by how they are encoded -------------------------------
NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
BINARY = ["default", "housing", "loan"]                  # no / yes  -> 0 / 1
ONE_HOT = ["job", "marital", "contact", "poutcome"]      # no natural order
ORDERED = ["education", "month"]                         # natural order

EDUCATION_ORDER = ["primary", "secondary", "tertiary", "unknown"]
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun",
               "jul", "aug", "sep", "oct", "nov", "dec"]

FEATURES = NUMERIC + BINARY + ONE_HOT + ORDERED   # "id" is NOT a feature


def split_xy(df):
    """Return X (the feature columns only) and y (the target, 0/1)."""
    return df[FEATURES], df[TARGET]


def load_data(path, max_rows=None):
    """Read the CSV (optionally a random sample of max_rows) and return X, y."""
    df = pd.read_csv(path)
    if max_rows:
        df = df.sample(n=min(max_rows, len(df)), random_state=42)
    return split_xy(df)


def split_data(X, y, seed=42):
    """60% train / 20% validation / 20% test, with the same share of subscribers in each.

    * train      -> fit the models
    * validation -> compare the models and pick the best one
    * test       -> used ONCE at the end, for the final honest score
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=seed)  # 0.25 of 80% = 20%
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """Turn the raw columns into numbers a model can use."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("binary", OrdinalEncoder(categories=[["no", "yes"]] * len(BINARY)), BINARY),
        ("one_hot", OneHotEncoder(handle_unknown="ignore"), ONE_HOT),
        ("ordered", OrdinalEncoder(categories=[EDUCATION_ORDER, MONTH_ORDER],
                                   handle_unknown="use_encoded_value", unknown_value=-1),
         ORDERED),
    ])


def build_pipeline(model):
    """Preprocessing + a model in a single object (this is what we save and serve)."""
    return Pipeline([("prep", build_preprocessor()), ("clf", model)])


# --- The three models of the notebook ---------------------------------------
# class_weight / scale_pos_weight compensate for the imbalance (~12% of clients subscribe).

def logistic_regression():
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def lightgbm_model(n_estimators=1000, learning_rate=0.05, num_leaves=63):
    return LGBMClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
        colsample_bytree=0.8, class_weight="balanced", random_state=42, verbose=-1)


def xgboost_model(positive_rate, n_estimators=1000, learning_rate=0.05, max_depth=6, device=None):
    """positive_rate = share of 1s in y, e.g. y_train.mean().

    device: "cpu" (default) or "cuda" (NVIDIA GPU, local training only).
    If not given it is read from the XGB_DEVICE environment variable, so nothing breaks
    on machines (CI, Docker, your partner's laptop) without a GPU.
    """
    device = device or os.getenv("XGB_DEVICE", "cpu")
    return XGBClassifier(device=device, 
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
        min_child_weight=6, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, tree_method="hist", eval_metric="auc",
        scale_pos_weight=(1 - positive_rate) / positive_rate, random_state=42)
