# cli.py
"""Command-line interface: `espinid train` and `espinid design`."""

import argparse
import sys

import pandas as pd

XGB_DEFAULTS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
                "colsample_bytree": 1.0, "random_state": 42}


def _key_values(items, kind):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--{kind} expects name=value, got '{item}'")
        name, value = item.split("=", 1)
        out[name.strip()] = float(value)
    return out


def cmd_train(args):
    from xgboost import XGBRegressor

    from espinid.bundle import ModelBundle
    from espinid.models.ensemble import BootstrapEnsemble

    df = pd.read_csv(args.data)
    if args.target not in df.columns:
        raise SystemExit(f"target column '{args.target}' not in {list(df.columns)}")
    X, y = df.drop(columns=[args.target]), df[args.target]
    base = XGBRegressor(**XGB_DEFAULTS, n_jobs=1)
    model = BootstrapEnsemble(base, n_members=args.ensemble, seed=args.seed) if args.ensemble > 1 else base
    model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
    ModelBundle.from_training_data(model, X, y).save(args.out)
    kind = f"bootstrap ensemble of {args.ensemble} XGBoost models" if args.ensemble > 1 else "XGBoost model"
    print(f"Trained {kind} on {len(df)} rows; saved to {args.out}")


def cmd_design(args):
    from espinid.bundle import ModelBundle
    from espinid.design import design

    bundle = ModelBundle.load(args.model)
    objective_params = {}
    if args.objective.upper() == "ROBUST":
        objective_params = {"uncertainty_weight": args.uncertainty_weight, "domain_weight": args.domain_weight}
    recipes = design(
        bundle.model,
        args.target,
        bundle.bounds_dict(),
        fixed=_key_values(args.fix, "fix"),
        steps=_key_values(args.step, "step"),
        optimizer=args.optimizer,
        objective=args.objective,
        objective_params=objective_params,
        reference_X=bundle.reference_X,
        n_recipes=args.n_recipes,
        tolerance=args.tolerance,
        n_restarts=args.restarts,
        seed=args.seed,
    )
    print(f"Target {args.target:g} | {recipes.attrs['n_within_tolerance']} of {recipes.attrs['n_evaluated']} "
          f"evaluated candidates within ±{recipes.attrs['tolerance']:.3g}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(recipes.round(4).to_string(index=False))
    if args.out:
        recipes.to_csv(args.out, index=False)
        print(f"Saved to {args.out}")


def build_parser():
    p = argparse.ArgumentParser(prog="espinid", description="Inverse design of electrospinning process parameters.")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train an XGBoost surrogate (or bootstrap ensemble) from a CSV file")
    t.add_argument("--data", required=True, help="CSV with process parameters and the target column")
    t.add_argument("--target", default="diameter", help="target column (default: diameter)")
    t.add_argument("--ensemble", type=int, default=20, help="bootstrap members; 1 = single model (default: 20)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True, help="output model bundle (.joblib)")
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("design", help="find distinct recipes for a target output")
    d.add_argument("--model", required=True, help="model bundle from `espinid train`")
    d.add_argument("--target", type=float, required=True, help="target output, e.g. diameter in nm")
    d.add_argument("--fix", nargs="*", metavar="NAME=VALUE", help="hold parameters fixed")
    d.add_argument("--step", nargs="*", metavar="NAME=STEP", help="instrument resolution per parameter")
    d.add_argument("--optimizer", default="PSO", help="PSO, DE, GA, SA, BO, RANDOM_SEARCH, GRID_SEARCH")
    d.add_argument("--objective", default="SURROGATE", help="SURROGATE or ROBUST")
    d.add_argument("--uncertainty-weight", type=float, default=1.0, help="ROBUST: lambda (default 1.0)")
    d.add_argument("--domain-weight", type=float, default=100.0, help="ROBUST: gamma in nm^2 (default 100)")
    d.add_argument("--n-recipes", type=int, default=5)
    d.add_argument("--tolerance", type=float, default=None, help="max |prediction - target|")
    d.add_argument("--restarts", type=int, default=5)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", help="save recipes to CSV")
    d.set_defaults(func=cmd_design)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
