"""Train 2 models on the cleaned data; log both runs to the remote (DagsHub) MLflow server.
Required env vars: DAGSHUB_OWNER, DAGSHUB_REPO, DAGSHUB_TOKEN  (never hardcode them)."""
import hashlib
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
params = yaml.safe_load((ROOT / "params.yaml").read_text())
tp = params["train"]

missing = [v for v in ("DAGSHUB_OWNER", "DAGSHUB_REPO", "DAGSHUB_TOKEN") if not os.environ.get(v)]
if missing:
    raise SystemExit(f"Missing env vars: {missing}. Not falling back to local tracking.")
owner, repo = os.environ["DAGSHUB_OWNER"], os.environ["DAGSHUB_REPO"]
os.environ.setdefault("MLFLOW_TRACKING_URI", f"https://dagshub.com/{owner}/{repo}.mlflow")
os.environ["MLFLOW_TRACKING_USERNAME"] = owner
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ["DAGSHUB_TOKEN"]
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_experiment("customer-purchase")

data_path = ROOT / params["paths"]["clean"]
data_hash = hashlib.md5(data_path.read_bytes()).hexdigest()  # same md5 DVC stores in the .dvc file
df = pd.read_csv(data_path)
X = pd.get_dummies(df.drop(columns=["customer_id", tp["target"]]), columns=["gender"], dtype=float)
y = df[tp["target"]]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=tp["test_size"], random_state=params["seed"])

models = {
    "linear_regression": LinearRegression(**tp["linear_regression"]),
    "random_forest": RandomForestRegressor(random_state=params["seed"], **tp["random_forest"]),
}
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        mlflow.log_param("model_name", name)
        mlflow.log_params(model.get_params())
        mlflow.log_param("dataset_md5", data_hash)
        mlflow.log_param("dataset_path", params["paths"]["clean"])
        mlflow.log_metric("rmse", float(np.sqrt(mean_squared_error(y_te, pred))))
        mlflow.log_metric("mae", float(mean_absolute_error(y_te, pred)))
        mlflow.log_metric("r2", float(r2_score(y_te, pred)))
        mlflow.sklearn.log_model(model, "model")
        print(f"{name}: logged run {mlflow.active_run().info.run_id}")
