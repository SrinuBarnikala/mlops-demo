"""Data-quality report (DVC does NOT do this - it only tracks file contents).
Usage:  python src/inspect_data.py [path.csv]     report on raw (default) or given file
        python src/inspect_data.py --clean        also write the cleaned copy"""
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
params = yaml.safe_load((ROOT / "params.yaml").read_text())
args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = ROOT / (args[0] if args else params["paths"]["raw"])
df = pd.read_csv(path)
num = df.select_dtypes("number").drop(columns="customer_id")
max_age = params["clean"]["max_valid_age"]
k = params["clean"]["outlier_iqr_factor"]


def iqr_bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


invalid = (df.age < 0) | (df.age > max_age) | (df.annual_income < 0) | (df.purchase_amount < 0)

print(f"=== DATA REPORT: {path.relative_to(ROOT)} ===")
print(f"rows={len(df)}  columns={df.shape[1]}")
print(f"duplicate rows: {df.duplicated().sum()}")
print("\nnulls per column:\n" + df.isna().sum().to_string())
print(f"\nunique gender values: {sorted(df.gender.dropna().unique())}")
print("\nnumeric min / max:\n" + num.agg(["min", "max"]).T.to_string())
print("\npotential outliers (IQR rule):")
for c in num:
    lo, hi = iqr_bounds(num[c].dropna())
    o = df[(df[c] < lo) | (df[c] > hi)]
    if len(o):
        print(f"  {c}: {o[c].tolist()}  (bounds {lo:.0f}..{hi:.0f})")
print(f"\ninvalid records: {int(invalid.sum())}")
if invalid.any():
    print(df[invalid].to_string())

if "--clean" in sys.argv:
    c = df.drop_duplicates().copy()
    c["gender"] = c.gender.str.strip().str.capitalize()
    c.loc[(c.age < 0) | (c.age > max_age), "age"] = float("nan")
    lo, hi = iqr_bounds(c.annual_income.dropna())
    c["annual_income"] = c.annual_income.clip(lo, hi)
    c[["age", "annual_income"]] = c[["age", "annual_income"]].fillna(c[["age", "annual_income"]].median())
    out = ROOT / params["paths"]["clean"]
    out.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(out, index=False)
    print(f"\nWrote {out.relative_to(ROOT)}  shape={c.shape}")
