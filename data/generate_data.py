"""Generate a small SYNTHETIC dataset with the same columns as the Kaggle data.

Used only by the tests and the CI (where the real Kaggle data is not available).
Run it by hand to get a quick file to play with:
    python -m data.generate_data
"""
import numpy as np
import pandas as pd

# The real category values of the Kaggle data
CHOICES = {
    "job": ["management", "blue-collar", "technician", "admin.", "services", "retired",
            "self-employed", "entrepreneur", "unemployed", "housemaid", "student", "unknown"],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["yes", "no"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "unknown", "telephone"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["unknown", "failure", "success", "other"],
}


def make_synthetic(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "balance": rng.normal(1000, 2500, n).astype(int),
        "day": rng.integers(1, 32, n),
        "duration": rng.integers(5, 1500, n),
        "campaign": rng.integers(1, 15, n),
        "pdays": rng.choice([-1, 30, 90, 200], n),
        "previous": rng.integers(0, 6, n),
    })
    for col, values in CHOICES.items():
        df[col] = rng.choice(values, n)
    # the target depends (noisily) on a few columns so a model can learn something
    score = (
        0.004 * df["duration"]
        + 1.5 * (df["poutcome"] == "success")
        + 0.0002 * df["balance"]
        - 0.3 * df["campaign"]
        - 3.0
    )
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return df


if __name__ == "__main__":
    make_synthetic(5000).to_csv("data/synthetic_sample.csv", index=False)
    print("Wrote data/synthetic_sample.csv")
