"""Download the latest electrospinning-data.org release and extract the Ziabari et al. (2010) PVA subset.

Usage:
    python scripts/fetch_esd_data.py [--out data] [--version-id ID]

Outputs (in --out):
    esd_<version>_full.csv          full platform release, unmodified
    ziabari2010_pva_full.csv        the 96 Ziabari records, all non-empty columns
    ziabari2010_pva.csv             model-ready table: concentration, distance, voltage, flow_rate, diameter
    esd_download_metadata.json      version, DOI, licence, download time, SHA-256 checksums

Source: Ziabari, Mottaghitalab & Haghi, Korean J. Chem. Eng. 27(1), 340-354 (2010),
doi:10.1007/s11814-009-0309-1. Dataset licence: CC BY 4.0 (electrospinning-data.org).
"""

import argparse
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

API = "https://api.electrospinning-data.org/cache/download"
ZIABARI_DOI = "10.1007/s11814-009-0309-1"

# platform column -> Cogni-e-SpinID feature name (README "Required Format")
MODEL_COLUMNS = {
    "concentration": "concentration",            # wt%
    "tip_collector_distance_cm": "distance",     # cm
    "voltage_kV": "voltage",                     # kV
    "flow_rate_mL_h": "flow_rate",               # mL/h
    "fiber_diameter_nm": "diameter",             # nm (target)
}
EXPECTED_ROWS = 96


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Cogni-e-SpinID-data-fetch"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--version-id", type=int, default=None, help="platform version id (default: latest)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    versions = json.loads(_get(f"{API}/versions"))
    if args.version_id is None:
        version = max(versions, key=lambda v: v["createdAt"])
    else:
        version = next(v for v in versions if v["id"] == args.version_id)
    tag = version["versionIdentifier"]
    print(f"Release {tag} (id {version['id']}), {version['recordCount']} records, DOI {version['doi']}")

    raw = _get(f"{API}/csv/{version['id']}")
    full_path = args.out / f"esd_{tag}_full.csv"
    full_path.write_bytes(raw)

    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    if len(df) != version["recordCount"]:
        raise SystemExit(f"Row count {len(df)} != advertised {version['recordCount']}")

    z = df[df["doi"].astype(str).str.strip().str.lower() == ZIABARI_DOI].dropna(axis=1, how="all")
    if len(z) != EXPECTED_ROWS:
        raise SystemExit(f"Expected {EXPECTED_ROWS} Ziabari records, found {len(z)}")
    units = z["concentration_unit"].unique().tolist()
    if units != ["wt%"]:
        raise SystemExit(f"Unexpected concentration units: {units}")

    z_full_path = args.out / "ziabari2010_pva_full.csv"
    z.to_csv(z_full_path, index=False)

    model = z[list(MODEL_COLUMNS)].rename(columns=MODEL_COLUMNS)
    if model.isna().any().any():
        raise SystemExit("Missing values in model columns")
    model_path = args.out / "ziabari2010_pva.csv"
    model.to_csv(model_path, index=False)

    meta = {
        "source": "https://electrospinning-data.org",
        "version": tag,
        "version_id": version["id"],
        "version_created": version["createdAt"],
        "dataset_doi": version["doi"],
        "license": version["license"],
        "record_count": version["recordCount"],
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filter": {"doi": ZIABARI_DOI, "rows": len(z)},
        "sha256": {p.name: sha256(p) for p in (full_path, z_full_path, model_path)},
    }
    (args.out / "esd_download_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {full_path.name}, {z_full_path.name} ({len(z)} rows), {model_path.name}")


if __name__ == "__main__":
    main()
