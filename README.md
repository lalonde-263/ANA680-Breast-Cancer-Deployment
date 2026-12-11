# ANA 680 — Breast Cancer Model Deployment

Zachary LaLonde | Module 2 | National University

This educational project deploys the XGBoost classifier selected in Module 1 (97.08% accuracy) with a Flask form, a serialized model, and a GitHub Actions CI/CD workflow to Heroku. It is not a clinical decision tool.

## Model and dataset

The included `data/breast-cancer-wisconsin.data` is the exact original UCI file used in Module 1. The course file previously labeled CSV contained documentation; the `.data` file contains the actual observations. There are 699 original rows, 16 incomplete rows, and 683 complete rows. The sample code number is not used as a predictor. Nine integer diagnostic feature scores range from 1 to 10. Original labels are 2 (benign) and 4 (malignant); XGBoost is trained on 0 and 1 and converted back on prediction.

The model was retrained with the identical stratified 75/25 split and random state 42. The 512 training records and 171 held-out records yielded 97.08% test accuracy. The confusion matrix (rows actual, columns predicted; label order 2, 4) is `[[106, 5], [0, 60]]`. The saved pickle reproduces the held-out predictions. These are dataset-specific experimental results, not evidence of clinical safety.

Dataset attribution: Wolberg, W. (1992). Breast Cancer Wisconsin (Original). UCI Machine Learning Repository. https://doi.org/10.24432/C5HP4Z . CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Source: https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original . The supplied raw file is unchanged; missing-row removal, ID exclusion and label mapping occur in the training script.

## 1. Local virtual environment (Mac)

Unzip this package. Open Terminal, type `cd ` (with a trailing space), drag the extracted project folder into Terminal, and press Enter. Run these commands in that directory. Use Python 3.13 (the model was generated with Python 3.13 and XGBoost 3.1.3).

```sh
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s tests -v
python app.py
```

If `python3 --version` does not show 3.13, use a Python 3.13 interpreter instead, for example `python3.13 -m venv .venv` if available. If using the previously configured Anaconda python-starter environment, its Python executable can be used to create the new venv. If XGBoost reports a missing OpenMP library on macOS, install `libomp` using Homebrew (`brew install libomp`) if Homebrew is available, then rerun the tests. Do not upload `.venv` to GitHub.

Open http://127.0.0.1:5000 in a browser. Enter the reference record below and confirm class 2. Press Control+C in Terminal to stop Flask. The production web process is declared in `Procfile` using Gunicorn.

| Input | Reference value |
|---|---:|
| Clump thickness | 5 |
| Uniformity of cell size | 2 |
| Uniformity of cell shape | 2 |
| Marginal adhesion | 2 |
| Single epithelial cell size | 1 |
| Bare nuclei | 1 |
| Bland chromatin | 2 |
| Normal nucleoli | 1 |
| Mitoses | 1 |

Expected prediction: Benign (class 2). The `/health` endpoint returns `{"status":"ok","model":"XGBoost"}` (JSON field order may vary).

## 2. Create the GitHub repository

Create a new empty repository on GitHub, e.g. `ana680-breast-cancer-deployment`. Public is convenient for the instructor; for a private repository, grant the instructor access. Only the public UCI dataset is included; never enter or upload private patient data. Leave the repository empty (no auto-created README, license or .gitignore) if using the commands below.

Use Terminal in the extracted project directory:

```sh
git init -b main
git add .
git status
git commit -m "Add breast cancer XGBoost Flask deployment"
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the example remote URL with the actual URL from GitHub. Authenticate using GitHub's supported HTTPS credentials (GitHub CLI or a personal access token through a credential helper, not your account password). Alternatively, use GitHub Desktop to add the local repository and publish it. Ensure the `.github/workflows/deploy.yaml` and `.python-version` hidden files are committed (`git add .` includes them). Never commit your credentials. The initial workflow may fail at deployment until the Heroku settings below are configured; that is expected. Keep the actual logs if this occurs.

## 3. Create the Heroku application

Sign in at https://dashboard.heroku.com. Create a new app using a unique app name and the Cedar generation (the workflow uses Heroku Git). Use the Python buildpack if the app does not automatically detect it. Choose a dyno plan after reviewing charges. Heroku may require billing verification; avoid activating resources without reviewing the costs. The Basic dyno is billed by usage up to its monthly price; Eco has a separate subscription and may sleep. Do not add a database or other paid add-ons for this project.

In the Heroku account settings, obtain an API key or create an authorized token that permits deploys for this app. Keep it secret; never paste it in chat, code, logs, or README. Use the token only in GitHub Actions secrets. The workflow authenticates to Heroku Git and queries the Platform API for the real app URL.

In your GitHub repository, open Settings > Secrets and variables > Actions. Under Secrets create a repository secret `HEROKU_API_KEY` containing the Heroku token. Under Variables create a repository variable `HEROKU_APP_NAME` with the exact Heroku app name. Do not place the token in a variable.

## 4. Run CI/CD

In GitHub, open Actions > Test and deploy to Heroku > Run workflow, select main, and run it. The workflow also runs on pushes to main; pull requests run tests but do not deploy. The `test` job installs dependencies and runs model and Flask route tests. Only after a successful test job does the `deploy` job push the tested revision to Heroku and check both the live health endpoint and the reference prediction. Do not turn on a competing automatic Heroku GitHub deploy; this assignment uses GitHub Actions as the deployment mechanism.

If the web process is not running after deployment, open Heroku > Resources and check that one web dyno is enabled on the chosen plan. Review billing first. Heroku dashboard > Open app provides the real URL (it may contain a generated suffix). Copy this URL, open the form, and repeat the reference prediction. Check that the Actions run has a green success status for both jobs.

## 5. Submit

- Actual GitHub repository URL (grant instructor access if private).
- Actual Heroku application URL from Open app, not a guessed hostname.
- If any failure remains, save the actual GitHub Actions job logs and Heroku build/runtime logs and describe the troubleshooting steps. Do not present local testing as proof of cloud deployment. The included `DEVELOPMENT_LOG.txt` records the checks actually performed while preparing this package.

For troubleshooting: GitHub Actions > failed run > failed step; download logs using the run menu. On Heroku use Activity > build log and More > View logs, or `heroku logs --tail --app YOUR-APP-NAME` with the Heroku CLI. Check the exact secret/variable names, Python version, package installation, presence of `Procfile`, and model pickle compatibility. Never publish credentials; redact sensitive values from logs. Keep the app running until it is graded, then remove it or scale down according to your needs and verify billing.

## Project files

- `train_model.py` — retraining, evaluation, pickle creation, and reload check
- `breast_cancer_model.pkl` — actual retrained XGBoost classifier
- `model_results.json` — measured results and reference input/output
- `model_utils.py` — shared feature order, validation and prediction logic
- `app.py`, `templates/index.html`, `static/style.css` — Flask application
- `.github/workflows/deploy.yaml` — test and Heroku deployment workflow
- `Procfile`, `requirements.txt`, `.python-version`, `.gitignore` — runtime and repository configuration
- `tests/` — model and Flask tests
- `data/` — original public UCI dataset

References: Heroku Python support https://devcenter.heroku.com/articles/python-support ; Heroku Git deployment https://devcenter.heroku.com/articles/git ; Heroku authentication https://devcenter.heroku.com/articles/authentication ; GitHub Actions https://docs.github.com/en/actions .
