# Bank Term Deposit - MLOps project

Binary classification: will a bank client subscribe to a term deposit? (Kaggle
Playground S5E8, metric **ROC-AUC**; we only use `train.csv`, split into train / validation / test.) The project covers the whole MLOps chain:
model -> Git -> MLflow -> registry + API -> Docker -> CI/CD.

```
train.csv -> notebook / train_mlflow.py -> MLflow runs -> registry (champion)
          -> export model.joblib -> FastAPI -> Docker image -> GitHub Actions -> GHCR
```

## Project map

| Folder / file | What it is | Lab |
|---|---|---|
| `data/` | `train.csv` goes here (see `data/README.md`); `generate_data.py` makes fake data for tests | 1 |
| `notebooks/bank_model.ipynb` | first exploration and 2 compared models | 1 |
| `training/features.py` | shared code: column groups, preprocessing, 3 models (LogReg, LightGBM, XGBoost) | 1 |
| `training/train_mlflow.py`, `train_autolog.py`, `read_runs.py`, `evaluate_champion.py` | tracked training, autolog, compare runs (validation), final test score | 3 |
| `registry/` | register the model, move the alias, load it, export it to `api/model/` | 4 |
| `api/app.py` | FastAPI: `/health`, `/predict` | 4 |
| `tests/test_api.py`, `tests/test_ci.py` | tests | 4, 6 |
| `docker/Dockerfile`, `docker/docker-compose.yml` | API image, API + MLflow | 5 |
| `.github/workflows/ci.yml`, `Jenkinsfile`, `ci/train_ci.py` | CI/CD | 6 |
| `docs/GUIDE.md` | full step-by-step guide (start here) | all |
| `docs/REFLEXION.md` | your reflection on the runs | 2 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```
Download `train.csv` from Kaggle into `data/` first (the only file needed, see `data/README.md`). Run every script **from the repo root**
with `python -m folder.script` (not `python folder/script.py`).

## Step by step

```bash
# Lab 1 - notebook
jupyter notebook notebooks/bank_model.ipynb      # pip install notebook if needed

# Lab 3 - tracked runs (add --max-rows 100000 for a quicker try)
python -m training.train_mlflow --data data/train.csv
python -m training.train_autolog --data data/train.csv
python -m training.read_runs                      # compare runs, shows the best
mlflow ui --backend-store-uri sqlite:///mlflow.db # http://localhost:5000

# Lab 4 - registry + API
python -m registry.register_model                 # best run -> alias "champion"
python -m training.evaluate_champion --data data/train.csv   # final score on the held-out TEST set
python -m registry.load_champion                  # check it loads
python -m registry.export_model                   # -> api/model/model.joblib
uvicorn api.app:app --reload                      # http://localhost:8000/docs
pytest -v

# Lab 5 - Docker
docker build -f docker/Dockerfile -t bank-api .
docker run -p 8000:8000 bank-api
docker compose -f docker/docker-compose.yml up --build   # API + MLflow, one command

# Lab 6 - CI/CD: just push (see below)
```

Test the API from a terminal:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"age":40,"job":"admin.","marital":"married","education":"secondary","default":"no","balance":1200,"housing":"yes","loan":"no","contact":"cellular","day":15,"month":"may","duration":300,"campaign":2,"pdays":-1,"previous":0,"poutcome":"unknown"}'
```

## Git workflow (Lab 2)

```bash
git init && git add . && git commit -m "Initial structure"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
git switch -c develop && git push -u origin develop       # CI publishes from develop
git switch -c feature/<name>                              # one branch per task, then merge via Pull Request
```
Make small commits with clear messages (`Add FastAPI /predict`, not `update`).

## Important: the model and the CI

Kaggle data is not available inside GitHub Actions. So after Lab 4, **commit the real
`api/model/model.joblib`** (it is only a few MB). The CI sees it and uses it
(`ci/train_ci.py`). If the file is absent, the CI trains a small model on synthetic
data, only so tests and the image build can run.

## CI/CD setup

* **GitHub Actions** (`.github/workflows/ci.yml`): on push/PR to `main` or `develop`:
  install -> model -> `pytest` -> build image. On a push to `develop` the image is
  also pushed to `ghcr.io/<user>/<repo>`.
  In the repo: Settings -> Actions -> General -> Workflow permissions -> *Read and write*.
* **Jenkins** (`Jenkinsfile`): same stages. Edit `IMAGE`, create a Jenkins credential
  `ghcr-credentials` (GitHub user + token with `write:packages`), and add the GitHub
  webhook `http://<jenkins-url>/github-webhook/` (Jenkins must be reachable from the
  Internet, e.g. via ngrok). Use a *Multibranch Pipeline* job so `branch 'develop'` works.
