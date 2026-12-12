# cli.py
"""Command-line interface: `cogniespinid train` and `cogniespinid design`."""

import argparse
import sys

import pandas as pd

from cogniespinid.validation import MIN_R2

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

    from cogniespinid.bundle import ModelBundle
    from cogniespinid.models.ensemble import BootstrapEnsemble
    from cogniespinid.validation import cross_validate, describe, is_reliable

    df = pd.read_csv(args.data)
    if args.target not in df.columns:
        raise SystemExit(f"target column '{args.target}' not in {list(df.columns)}")
    X, y = df.drop(columns=[args.target]), df[args.target]
    base = XGBRegressor(**XGB_DEFAULTS, n_jobs=1)
    model = BootstrapEnsemble(base, n_members=args.ensemble, seed=args.seed) if args.ensemble > 1 else base
    report = None
    if args.cv > 1:
        report = cross_validate(model, X.to_numpy(dtype=float), y.to_numpy(dtype=float), n_splits=args.cv)
    model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
    bundle = ModelBundle.from_training_data(model, X, y)
    bundle.validation = None if report is None else {**report, "min_r2": args.min_r2}
    bundle.save(args.out)
    kind = f"bootstrap ensemble of {args.ensemble} XGBoost models" if args.ensemble > 1 else "XGBoost model"
    print(f"Trained {kind} on {len(df)} rows; saved to {args.out}")
    if report is not None:
        print(describe(report, args.min_r2))
        if args.strict and not is_reliable(report, args.min_r2):
            raise SystemExit(2)


def cmd_design(args):
    from cogniespinid.bundle import ModelBundle
    from cogniespinid.design import design
    from cogniespinid.validation import MIN_R2, is_reliable

    bundle = ModelBundle.load(args.model)
    report = bundle.validation
    if report is None:
        print("Note: this model bundle has no cross-validation report; its reliability is unknown.")
    elif not is_reliable(report, report.get("min_r2", MIN_R2)):
        print(f"WARNING: this model's cross-validated R² is {report['r2']:.3f} (below {report.get('min_r2', MIN_R2):g}); "
              f"treat the recipes below as unreliable.")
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
    p = argparse.ArgumentParser(prog="cogniespinid", description="Inverse design of electrospinning process parameters.")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train an XGBoost surrogate (or bootstrap ensemble) from a CSV file")
    t.add_argument("--data", required=True, help="CSV with process parameters and the target column")
    t.add_argument("--target", default="diameter", help="target column (default: diameter)")
    t.add_argument("--ensemble", type=int, default=20, help="bootstrap members; 1 = single model (default: 20)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--cv", type=int, default=5,
                   help="folds for cross-validation on unseen settings; 0 = skip (default: 5)")
    t.add_argument("--min-r2", type=float, default=MIN_R2,
                   help="warn if the cross-validated R² is below this (default: 0.5)")
    t.add_argument("--strict", action="store_true", help="exit with status 2 if the model fails the check")
    t.add_argument("--out", required=True, help="output model bundle (.joblib)")
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("design", help="find distinct recipes for a target output")
    d.add_argument("--model", required=True, help="model bundle from `cogniespinid train`")
    d.add_argument("--target", type=float, required=True, help="target output, e.g. diameter in nm")
    d.add_argument("--fix", nargs="*", metavar="NAME=VALUE", help="hold parameters fixed")
    d.add_argument("--step", nargs="*", metavar="NAME=STEP", help="instrument resolution per parameter")
    d.add_argument("--optimizer", default="PSO", help="PSO, DE, GA, SA, BO, RANDOM_SEARCH, GRID_SEARCH")
    d.add_argument("--objective", default="SURROGATE", help="SURROGATE or ROBUST")
    d.add_argument("--uncertainty-weight", type=float, default=1.0, help="ROBUST: lambda (default 1.0)")
    d.add_argument("--domain-weight", type=float, default=100.0, help="ROBUST: gamma in nm^2 (default 100)")
    d.add_argument("--n-recipes", type=int, default=5)
    d.add_argument("--tolerance", type=float, default=None, help="maximum abs(prediction - target) for a recipe")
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
