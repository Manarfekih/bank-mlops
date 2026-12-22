# Complete guide: from zero to a working MLOps chain

Follow the steps **in order**. Each step ends with a **checkpoint** (how you know it worked)
and a **git commit** (so your history is clean, which is graded).

Legend: `$` = type this in a terminal, opened **in the project root folder** (`bank-mlops/`).
Windows users: use PowerShell or Git Bash. Where a command differs, both versions are shown.

---

## 0. Install the tools (once)

| Tool | Why | Check it works |
|---|---|---|
| Python 3.11 or 3.12 | everything | `python --version` |
| Git | version control | `git --version` |
| A GitHub account | repository + CI + image registry | log in on github.com |
| Docker Desktop | Lab 5 (start it before using Docker!) | `docker --version` |
| VS Code (optional) | editor | |

Also: create a free Kaggle account, open
https://www.kaggle.com/competitions/playground-series-s5e8/data, click **Join Competition / accept rules**,
then download `train.csv`. It is the **only** file you need: we cut it into train / validation / test ourselves.

---

## 1. Project setup (10 min)

1. Unzip `bank-mlops.zip`, open the `bank-mlops` folder in a terminal.
2. Put `train.csv` in the `data/` folder -> `data/train.csv`.
3. Create the virtual environment and install everything:

```bash
python -m venv .venv
# Mac/Linux:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows Git Bash:
source .venv/Scripts/activate

pip install -r requirements-dev.txt
```

If PowerShell blocks activation: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Checkpoint:** `pytest -v` shows `7 passed`.
(Tests use fake data, so they work even before you do anything else.)

---

## 2. Git and GitHub FIRST (Lab 2) - do this before anything else

Doing Git at the start means every later step becomes a nice commit.

### 2.1 Create the GitHub repository
On github.com -> **New repository** -> name it e.g. `bank-mlops` -> **Public** (easier for GHCR) ->
do **not** tick "Add README" or ".gitignore" (we already have them) -> Create.

### 2.2 Push the project

```bash
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin https://github.com/<YOUR_USER>/bank-mlops.git
git push -u origin main
```

If Git asks who you are: 
`git config --global user.name "Your Name"` and `git config --global user.email "you@mail.com"`.
GitHub asks for a **token**, not your password: GitHub -> Settings -> Developer settings ->
Personal access tokens -> generate one with `repo` and `write:packages` scopes.

### 2.3 Create the `develop` branch (the CI publishes the image from it)

```bash
git switch -c develop
git push -u origin develop
```

### 2.4 Working rules for the two of you
* `main` = stable, `develop` = integration, `feature/<task>` = one branch per task.
* Daily loop:
```bash
git switch develop && git pull
git switch -c feature/mlflow-training
# ... work ...
git add .
git commit -m "Add MLflow training script"
git push -u origin feature/mlflow-training
```
Then on GitHub open a **Pull Request** feature -> develop, the other member reviews, then **Merge**.
* Commit messages: short and meaningful ("Add /predict validation"), never "update" or "fix".
* Both members must have commits (the grader looks at the history).
* Never commit `data/train.csv`, `mlflow.db` or `mlruns/` (already in `.gitignore`).

**Checkpoint:** you see the code on GitHub, with branches `main` and `develop`.

---

## 3. Lab 1 - Notebook and first models

```bash
pip install notebook                 # once (or open the .ipynb in VS Code instead)
jupyter notebook notebooks/bank_model.ipynb
```
Run the cells from top to bottom. The notebook: loads the data, checks it, explores it (plots),
preprocesses, splits **train 60% / validation 20% / test 20%**, trains **3 models** (Logistic Regression,
LightGBM, XGBoost), compares them on the validation set, picks the best, then scores it **once** on the test set. Training on the full 750 000 rows takes a few minutes. For a quick
first try, set `SAMPLE_ROWS = 100_000` in the first code cell, then set it back to `None`.

Then **write the conclusion** in the last cell (which model is best, by how much, why).
The shared preprocessing and models live in `training/features.py`: read it, you will be asked about it.

**Checkpoint:** a validation ranking table, then a test score. With all the data you should get about
**LightGBM 0.968, XGBoost 0.967, Logistic Regression 0.935** (validation ROC-AUC), and a test score very close to the best validation one.

*Why 3 parts?* Validation is used to make choices (which model). If we also reported the score on the same rows, it would be
slightly optimistic. The test set is only looked at once, at the end.

*GPU:* XGBoost uses the CPU by default so nothing breaks on other machines. To use your NVIDIA GPU, uncomment
`os.environ["XGB_DEVICE"] = "cuda"` in the notebook; for the scripts, set the variable first
(PowerShell: `$env:XGB_DEVICE="cuda"`, Git Bash / Linux: `export XGB_DEVICE=cuda`). Needs the full `xgboost` package, not `xgboost-cpu`.

```bash
git add . && git commit -m "Lab 1: notebook with two compared models"
```

---

## 4. Lab 3 - MLflow tracking

```bash
python -m training.train_mlflow --data data/train.csv --max-rows 100000
python -m training.train_autolog --data data/train.csv --max-rows 100000
python -m training.read_runs
```
Remove `--max-rows` for the final run on all the data: LightGBM and XGBoost use 1000 trees each,
so this takes several minutes. (`lightgbm_small` is a lighter variant so you have 2 LightGBM runs to compare.)

Open the MLflow web interface and look at the runs:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
-> http://localhost:5000 -> experiment `bank-term-deposit` -> select runs -> **Compare**.
Take a screenshot (useful for the presentation).

**Checkpoint:** 5 runs listed, `read_runs` prints the best one.

```bash
git add . && git commit -m "Lab 3: MLflow tracked training and run comparison"
```

---

## 5. Lab 4 - Registry, export, API, tests

### 5.1 Register and export the best model
```bash
python -m registry.register_model     # best run (validation score) -> registry, alias "champion"
python -m training.evaluate_champion --data data/train.csv   # final TEST score of the champion (add the same --max-rows as in training, if you used it)
python -m registry.load_champion      # prints 3 probabilities = it loads fine
python -m registry.export_model       # creates api/model/model.joblib
```
(Optional demo: train again, then `python -m registry.move_alias 2` to promote version 2.)

### 5.2 Run the API
```bash
uvicorn api.app:app --reload
```
Open http://localhost:8000/docs -> click `POST /predict` -> **Try it out** -> Execute.
`GET /health` must show `"model_loaded": true`.
Try an invalid value (age = 5): you get **422**, that's the input validation.

### 5.3 Tests
```bash
pytest -v
```

**Checkpoint:** API answers, tests pass.

### 5.4 Commit the real model (important for CI)
`api/model/model.joblib` is small, **commit it** so GitHub builds the image with the real model:
```bash
git add api/model/model.joblib
git add .
git commit -m "Lab 4: registry scripts, FastAPI API, tests, exported model"
```

---

## 6. Lab 5 - Docker

**Start Docker Desktop first** (wait until it says "running").

### 6.1 Build and run the API alone
```bash
docker build -f docker/Dockerfile -t bank-api .
docker run --rm -p 8000:8000 bank-api
```
Open http://localhost:8000/health -> `{"status":"ok","model_loaded":true}`.
Stop with `Ctrl+C`.

### 6.2 API + MLflow with ONE command
```bash
docker compose -f docker/docker-compose.yml up --build
```
* API: http://localhost:8000/docs
* MLflow: http://localhost:5000
Stop: `Ctrl+C`, then `docker compose -f docker/docker-compose.yml down`.

### 6.3 Docker problems
| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | start Docker Desktop |
| `port is already allocated` | stop `uvicorn`/`mlflow ui` still running, or change the left port: `"8001:8000"` |
| `libgomp.so.1: cannot open shared object file` | the Dockerfile must contain the `libgomp1` install line (it does; keep it) |
| `model_loaded: false` | `api/model/model.joblib` was missing at build time: run `python -m registry.export_model`, then rebuild |
| Build is slow | normal the first time; next builds use the cache |

```bash
git add . && git commit -m "Lab 5: Dockerfile and docker-compose"
```

---

## 7. Lab 6 - CI/CD with GitHub Actions

### 7.1 One-time GitHub setting
Repo -> **Settings -> Actions -> General -> Workflow permissions -> "Read and write permissions"** -> Save.

### 7.2 Trigger the pipeline
The workflow file is `.github/workflows/ci.yml`. It runs on every push / PR to `main` or `develop`:
1. install dependencies, 2. use the committed model, 3. `pytest`, 4. build the Docker image,
5. **only on `develop`**: push the image to GHCR.

```bash
git switch develop
git merge main            # bring your work into develop (or merge your PR on GitHub)
git push
```
Go to the repo -> **Actions** tab -> watch the run. Green check = success.

### 7.3 Find and use your published image
Repo main page -> right side **Packages** -> `bank-mlops`.
If it is private: Package -> **Package settings -> Change visibility -> Public**.

```bash
docker pull ghcr.io/<your_user_lowercase>/bank-mlops:latest
docker run --rm -p 8000:8000 ghcr.io/<your_user_lowercase>/bank-mlops:latest
```
(Username and repo name must be lowercase in the image name.)

**Checkpoint:** the container pulled from GHCR answers on `/health`.

### 7.4 If the Actions run is red
Click the failing step and read the log. Common causes:
| Error | Fix |
|---|---|
| `denied: permission_denied` at push | do step 7.1 |
| tests fail on `model` | make sure `api/model/model.joblib` is committed, or delete it and let CI train a synthetic one |
| `uses: ...` not found / YAML error | check indentation in `ci.yml` (spaces, never tabs) |

---

## 8. Lab 6 - Jenkins (do this last, it is the fiddliest part)

The `Jenkinsfile` does the same stages as GitHub Actions. You need to show it exists and
explain it; a live demo is optional unless your teacher requires it.

Minimal setup (Jenkins in Docker):
```bash
docker run -d --name jenkins -p 8080:8080 -p 50000:50000 \
  -v jenkins_home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  jenkins/jenkins:lts
```
Then in the Jenkins container you must install Python (`python3`, `python3-venv`) and the Docker CLI.
1. Open http://localhost:8080, finish the setup wizard.
2. Edit `IMAGE` in the `Jenkinsfile` (your GitHub user, lowercase).
3. New item -> **Multibranch Pipeline** -> Git source = your repo URL.
4. Manage Jenkins -> Credentials -> add `ghcr-credentials` (username + GitHub token with `write:packages`).
5. **Webhook:** GitHub repo -> Settings -> Webhooks -> payload URL `http://<public-url>/github-webhook/`,
   content type `application/json`. Jenkins on your laptop is not reachable by GitHub, so expose it
   with ngrok (`ngrok http 8080`) and use that URL.

I have not been able to test Jenkins or Docker myself, so expect to debug this part.

---

## 9. Final checklist (before the demo)

- [ ] Repo has: README, `.gitignore`, `.dockerignore`, requirements files, Dockerfile, compose, workflow, Jenkinsfile, tests
- [ ] Branches `main` + `develop`, commits from both members, readable history
- [ ] `docs/REFLEXION.md` filled in
- [ ] Notebook conclusion written
- [ ] MLflow shows >= 2 compared runs, best model registered as champion
- [ ] `docker compose -f docker/docker-compose.yml up --build` works from a clean clone
- [ ] Actions run is green and the image is on GHCR
- [ ] **Test on a fresh clone**: `git clone <url>` in another folder, then follow the README

## 10. The 5-minute demo script

1. Show the diagram of the chain (slide).
2. `git switch develop`, make a tiny visible change (e.g. add a field to the `/health` response), commit, push.
3. Show the **Actions** tab running (install, tests, build, push).
4. Show the new image in **Packages**.
5. `docker run -p 8000:8000 ghcr.io/<user>/bank-mlops:latest` then open `/docs` and call `/predict`.

Tip: rehearse once the day before. If the CI is slow, have a green run already open in another tab.

## 11. Oral questions: be ready to explain (everyone, all parts)

* Why ROC-AUC and not accuracy? (imbalanced classes)
* Why split into train / validation / test? What is each part used for? Why is the test set used only once?
* What is an MLflow run / experiment / registry / alias? Why "champion"?
* What does `/health` do? What does validation return on bad input (422) and why?
* Dockerfile line by line. Why copy `requirements.txt` before the code? (layer cache)
* What does docker-compose do? What ports are used?
* What does each CI step do? Why does the image get pushed only from `develop`?
* Why does the CI use a committed model instead of the Kaggle data?
* Difference between GitHub Actions and Jenkins? What is a webhook?
* What is the difference between `main`, `develop` and `feature/*`?

## 12. Suggested split between the two members
| Member A | Member B |
|---|---|
| Notebook, MLflow training, registry | FastAPI, tests, Docker |
| Git workflow, README | GitHub Actions, Jenkinsfile |
Then **swap explanations** for the oral part: each one must be able to explain the other's work.
