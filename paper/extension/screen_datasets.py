"""Screen the electrospinning-data.org release for further datasets suitable for inverse design.

Inputs are concentration, tip-to-collector distance, voltage and flow rate; the output is
fibre diameter. Only records with a single polymer, all five values present and the
concentration given in wt% are used, so that concentrations are comparable across studies.

Two kinds of candidate dataset are screened:

    single study   one DOI with at least MIN_ROWS records
    pooled         all qualifying records of one polymer, across studies, at least MIN_ROWS

A candidate is excluded if one of the four inputs is constant. Otherwise the default
Cogni-e-SpinID surrogate (20-member bootstrap ensemble of XGBoost models) is cross-validated on
unseen settings exactly as `cogniespinid train` does (replicates kept in one fold). Pooled
datasets are also tested on unseen studies (leave one study out, for studies with at least
5 records), which shows whether the model transfers to a laboratory it has not seen, and
with ordinary random 5-fold splits (mean of three shuffles). Random splits can place a
replicate of a test point in the training folds and therefore overstate accuracy when
settings are repeated; the difference shows how much.

Writes results/dataset_screen.csv.

Usage:
    python scripts/fetch_esd_data.py          # provides data/esd_v5_full.csv
    python paper/extension/screen_datasets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from cogniespinid.cli import XGB_DEFAULTS
from cogniespinid.models.ensemble import BootstrapEnsemble
from cogniespinid.validation import MIN_R2, cross_validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "data" / "esd_v5_full.csv"
MIN_ROWS = 30
COLUMNS = {"concentration": "concentration", "tip_collector_distance_cm": "distance", "voltage_kV": "voltage",
           "flow_rate_mL_h": "flow_rate", "fiber_diameter_nm": "diameter"}
INPUTS = ["concentration", "distance", "voltage", "flow_rate"]


def model():
    return BootstrapEnsemble(XGBRegressor(**XGB_DEFAULTS, n_jobs=1), n_members=20, seed=0)


def qualifying_records(path=RELEASE):
    raw = pd.read_csv(path, low_memory=False)
    rec = raw[raw["polymer_2"].isna() & (raw["concentration_unit"] == "wt%")]
    rec = rec.dropna(subset=list(COLUMNS)).rename(columns=COLUMNS)
    # a few records have no DOI: identify their study by publication title
    return rec.assign(doi=rec["doi"].fillna(rec["publication_title"]).fillna("unknown study").astype(str))


def leave_study_out_r2(g, min_rows=5):
    X, y = g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float)
    studies = g["doi"].to_numpy()
    pred = np.full_like(y, np.nan)
    for s in np.unique(studies):
        test = studies == s
        if test.sum() < min_rows or (~test).sum() < min_rows:
            continue
        pred[test] = model().fit(X[~test], y[~test]).predict(X[test])
    ok = ~np.isnan(pred)
    if ok.sum() == 0:
        return np.nan
    return 1 - np.sum((y[ok] - pred[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)


def random_folds_r2(g, seeds=(0, 1, 2)):
    from sklearn.model_selection import KFold

    X, y = g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float)
    scores = []
    for seed in seeds:
        pred = np.empty_like(y)
        for train, test in KFold(5, shuffle=True, random_state=seed).split(X):
            pred[test] = model().fit(X[train], y[train]).predict(X[test])
        scores.append(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(np.mean(scores))


def screen(g, kind, polymer, label):
    row = {"kind": kind, "polymer": polymer, "source": label, "n_studies": g["doi"].nunique(), "n_rows": len(g),
           "n_settings": len(g[INPUTS].drop_duplicates()),
           "solvents": "; ".join(sorted(g["solvents"].astype(str).unique()))[:60],
           "diameter_min": g["diameter"].min(), "diameter_max": g["diameter"].max()}
    fixed = [c for c in INPUTS if g[c].nunique() < 2]
    if fixed:
        row["status"] = "excluded: constant " + ", ".join(fixed)
        return row
    report = cross_validate(model(), g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float))
    row.update({"r2": report["r2"], "mae": report["mae"], "baseline_mae": report["baseline_mae"]})
    if row["n_studies"] > 1:
        row["r2_unseen_study"] = leave_study_out_r2(g)
        row["r2_random_folds"] = random_folds_r2(g)
    row["status"] = "reliable" if report["r2"] >= MIN_R2 else f"unreliable (R2 < {MIN_R2:g})"
    return row


def main():
    rec = qualifying_records()
    rows = []
    for (polymer, doi), g in rec.groupby(["polymer_1", "doi"]):
        if len(g) >= MIN_ROWS:
            rows.append(screen(g, "single study", polymer, doi))
    for polymer, g in rec.groupby("polymer_1"):
        if len(g) >= MIN_ROWS and g["doi"].nunique() > 1:
            rows.append(screen(g, "pooled", polymer, f"{g['doi'].nunique()} studies"))

    out = pd.DataFrame(rows).sort_values(["kind", "n_rows"], ascending=[False, False])
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / "results" / "dataset_screen.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 34):
        print(out.drop(columns=["solvents"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
