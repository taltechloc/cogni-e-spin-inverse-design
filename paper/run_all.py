"""Run the held-out evaluation of every optimizer used in the study.

Usage (from the repository root, after `python scripts/make_split.py`):
    python paper/run_all.py [--only pso de ...]

Each optimizer's script runs in its own folder and writes a time-stamped results
folder there (log.txt, candidates.csv, targets.csv, plots/).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PAPER = Path(__file__).resolve().parent
SCRIPTS = {
    "random_search": "random_search_eval.py",
    "grid_search": "grid_search_eval.py",
    "ga": "ga_eval.py",
    "de": "de_eval.py",
    "sa": "sa_eval.py",
    "pso": "pso_eval.py",
    "bo": "bo_eval.py",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(SCRIPTS), help="run only these optimizers")
    args = ap.parse_args()

    if not (PAPER.parent / "data" / "test.csv").exists():
        sys.exit("data/test.csv not found: run `python scripts/make_split.py` first")

    for name in args.only or SCRIPTS:
        t0 = time.time()
        print(f"=== {name} ===", flush=True)
        subprocess.run([sys.executable, SCRIPTS[name]], cwd=PAPER / name, check=True)
        print(f"=== {name} done in {time.time() - t0:.1f} s ===\n", flush=True)


if __name__ == "__main__":
    main()
