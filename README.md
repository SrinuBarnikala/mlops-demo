# mlops-demo

Minimal DVC + MLflow + DagsHub demo. Same code runs locally (VS Code) and on Google Colab.

| Where | What runs |
|---|---|
| Local (Windows, `.venv-dvc` with only DVC) | `git`, `dvc` commands, editing files |
| Colab kernel (`run.ipynb`) | all Python: `src/generate_data.py`, `src/inspect_data.py`, `src/train.py` |

## Scripts
- `src/generate_data.py` - writes messy `data/raw/customers.csv` (never overwrites).
- `src/inspect_data.py [--clean]` - data-quality report; `--clean` writes `data/processed/customers_clean.csv`.
- `src/train.py` - trains Linear Regression + Random Forest, logs 2 runs to DagsHub MLflow.

## Config
- `params.yaml` - paths, seed, model params. Paths are relative to `PROJECT_ROOT` (defaults to the repo root).
- Credentials only via env vars: `DAGSHUB_OWNER`, `DAGSHUB_REPO`, `DAGSHUB_TOKEN` (Colab: Secrets panel).
