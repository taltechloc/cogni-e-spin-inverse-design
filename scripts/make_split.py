"""Create the development/test split used in the Scientific Reports article.

The split is an 80/20 `train_test_split` with `random_state=42` on the 96 Ziabari
records, in the row order of `ziabari2010_pva.csv`. It reproduces the published
held-out set (20 samples) exactly.

Usage:
    python scripts/make_split.py [--data main/data/ziabari2010_pva.csv] [--out main/data]

Outputs: dev.csv (76 rows), test.csv (20 rows).
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TEST_SIZE = 0.2
RANDOM_STATE = 42


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="main/data/ziabari2010_pva.csv", type=Path)
    ap.add_argument("--out", default="main/data", type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    dev, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    args.out.mkdir(parents=True, exist_ok=True)
    dev.to_csv(args.out / "dev.csv", index=False)
    test.to_csv(args.out / "test.csv", index=False)
    print(f"dev.csv: {len(dev)} rows, test.csv: {len(test)} rows")


if __name__ == "__main__":
    main()
