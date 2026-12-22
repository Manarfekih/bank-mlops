# Data

Only one file is needed: **`data/train.csv`** (the labelled Kaggle file, 750 000 rows, target column `y`).

Download it from https://www.kaggle.com/competitions/playground-series-s5e8/data
(log in and accept the competition rules first). Ignore `test.csv` and `sample_submission.csv`:
they have no answers, and we do not make Kaggle submissions.

Instead, our code cuts `train.csv` into **train 60% / validation 20% / test 20%**
(`split_data` in `training/features.py`, fixed seed, so everyone gets the same split).

The file is ignored by Git (see `.gitignore`). The column `id` is never used as a feature.
