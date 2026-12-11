"""Screen the electrospinning-data.org release for further datasets suitable for inverse design.

A dataset qualifies for four-parameter design of fibre diameter if it comes from one source
(one DOI), contains a single polymer, has concentration, distance, voltage, flow rate and
diameter for every row, varies all four inputs, and has at least MIN_ROWS rows. Each
qualifying dataset is then cross-validated on unseen settings with the default eSpinID
surrogate (20-member bootstrap ensemble of XGBoost models), exactly as `espinid train` does.

Writes results/dataset_screen.csv (every single-polymer source with >= MIN_ROWS complete rows,
with the reason it was excluded or its cross-validation scores).

Usage:
    python scripts/fetch_esd_data.py          # provides data/esd_v5_full.csv
    python paper/extension/screen_datasets.py
"""

from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from espinid.cli import XGB_DEFAULTS
from espinid.models.ensemble import BootstrapEnsemble
from espinid.validation import MIN_R2, cross_validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "data" / "esd_v5_full.csv"
MIN_ROWS = 30
COLUMNS = {"concentration": "concentration", "tip_collector_distance_cm": "distance", "voltage_kV": "voltage",
           "flow_rate_mL_h": "flow_rate", "fiber_diameter_nm": "diameter"}
INPUTS = ["concentration", "distance", "voltage", "flow_rate"]


def main():
    raw = pd.read_csv(RELEASE, low_memory=False)
    single = raw[raw["polymer_2"].isna()].dropna(subset=list(COLUMNS)).rename(columns=COLUMNS)
    rows = []
    for (polymer, doi), g in single.groupby(["polymer_1", "doi"]):
        if len(g) < MIN_ROWS:
            continue
        fixed = [c for c in INPUTS if g[c].nunique() < 2]
        row = {"polymer": polymer, "doi": doi, "n_rows": len(g), "n_settings": len(g[INPUTS].drop_duplicates()),
               "diameter_min": g["diameter"].min(), "diameter_max": g["diameter"].max()}
        if fixed:
            row["status"] = "excluded: constant " + ", ".join(fixed)
        else:
            model = BootstrapEnsemble(XGBRegressor(**XGB_DEFAULTS, n_jobs=1), n_members=20, seed=0)
            report = cross_validate(model, g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float))
            row.update({k: report[k] for k in ("r2", "mae", "baseline_mae", "n_splits")})
            row["status"] = "reliable" if report["r2"] >= MIN_R2 else f"unreliable (R2 < {MIN_R2:g})"
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("n_rows", ascending=False)
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / "results" / "dataset_screen.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 40):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
