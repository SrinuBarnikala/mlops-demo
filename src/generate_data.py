"""Generate an intentionally messy customer dataset -> data/raw/customers.csv.
Refuses to overwrite an existing raw file (the raw data is never cleaned or replaced)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
params = yaml.safe_load((ROOT / "params.yaml").read_text())
out = ROOT / params["paths"]["raw"]
if out.exists():
    raise SystemExit(f"{out} already exists - refusing to overwrite raw data.")

rng = np.random.default_rng(params["seed"])
n = 28
df = pd.DataFrame({
    "customer_id": np.arange(1001, 1001 + n),
    "age": rng.integers(19, 65, n).astype("float"),
    "gender": rng.choice(["Male", "Female"], n),
    "annual_income": rng.normal(60000, 15000, n).round(0),
    "spending_score": rng.integers(5, 100, n),
})
df["purchase_amount"] = (df.annual_income * 0.004 + df.spending_score * 3
                         + rng.normal(0, 20, n)).round(2)

# --- intentional data-quality problems ---
df.loc[[3, 11], "age"] = np.nan                      # nulls in age
df.loc[[7, 19], "annual_income"] = np.nan            # nulls in annual_income
df.loc[[2, 9], "gender"] = ["male", "MALE"]          # inconsistent casing
df.loc[[5, 14], "gender"] = ["female", "FEMALE"]
df.loc[15, "annual_income"] = 950000                 # outlier
df.loc[22, "age"] = -5                               # invalid value
df = pd.concat([df, df.iloc[[0, 8]]], ignore_index=True)  # 2 duplicate rows

out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {out.relative_to(ROOT)}  shape={df.shape}")
