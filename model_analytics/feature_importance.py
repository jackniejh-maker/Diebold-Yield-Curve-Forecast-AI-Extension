"""Feature importance for the saved XGBoost error models (read-only on existing files).

Save as main_model/feature_importance.py and run from the repo root:
    python -m main_model.feature_importance --kind beta
    python -m main_model.feature_importance --kind yield --config-id d2_n150_lr005

Outputs (new files only) go to data/feature_importance/:
    importance_<kind>_<config>.csv   per target and feature: mean|SHAP|, gain, permutation
    summary_<kind>_<config>.csv      aggregated across targets, with % share
    shap_values_<kind>_<config>.csv  row-level SHAP values (origin, k, target, target_name)

Notes:
  * SHAP uses XGBoost's exact TreeSHAP (pred_contribs); no `shap` package needed.
  * Saved models were trained at ONE origin (metadata cutoff). Importance here is
    in-sample on those training rows. For a historical scenario, retrain into a
    scratch directory first (see --retrain-origin).
  * Permutation importance is in-sample and shuffles whole columns; treat it as
    a sanity check, not evidence of out-of-sample value.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KINDS = {
    "beta": dict(models=ROOT / "data" / "error_correction",
                 data=ROOT / "data" / "MLdatabase.csv"),
    "yield": dict(models=ROOT / "data" / "yield_error_correction",
                  data=ROOT / "data" / "MLyielddatabase.csv"),
}
OUT_DIR = ROOT / "model_analytics" / "feature_importance"


def retrain(kind, origin, scratch):
    """Retrain at a historical origin into a scratch dir (writes only there)."""
    if kind == "beta":
        from main_model.train_error_models import train_error_models as train
    else:
        from main_model.train_yield_error_models import train_yield_error_models as train
    train(csv_path=KINDS[kind]["data"], output_dir=scratch, forecast_origin=origin)
    return Path(scratch)


def permutation_importance(model, X, y, rng, repeats=10):
    base = np.sqrt(np.mean((model.predict(X) - y) ** 2))
    out = {}
    for col in X.columns:
        rises = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            rises.append(np.sqrt(np.mean((model.predict(Xp) - y) ** 2)) - base)
        out[col] = float(np.mean(rises))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=KINDS, default="beta")
    p.add_argument("--config-id", default="d2_n100_lr005")
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    p.add_argument("--retrain-origin", help="Month-end; retrains into a scratch dir first.")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    models_dir = args.models_dir or KINDS[args.kind]["models"]
    data_path = args.data or KINDS[args.kind]["data"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.retrain_origin:
        models_dir = retrain(args.kind, args.retrain_origin,
                             args.output_dir / f"scratch_{args.kind}_{args.retrain_origin}")

    meta = json.loads((Path(models_dir) / "metadata.json").read_text())
    if args.config_id not in meta["configurations"]:
        raise SystemExit(f"{args.config_id} not in {sorted(meta['configurations'])}")
    features = meta["features"]
    cutoff = pd.Timestamp(meta["training"]["cutoff"])

    data = pd.read_csv(data_path, parse_dates=["origin", "target"])
    train = data.loc[data["target"] <= cutoff].reset_index(drop=True)
    X = train[features]
    print(f"{args.kind} / {args.config_id}: {len(train)} rows, cutoff {cutoff.date()}, "
          f"{train['origin'].nunique()} distinct origins")

    rng = np.random.default_rng(args.seed)
    rows, shap_frames = [], []
    for target, filename in meta["configurations"][args.config_id]["models"].items():
        model = XGBRegressor()
        model.load_model(Path(models_dir) / filename)
        y = train[target].to_numpy(dtype=float)

        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        shap_vals = contribs[:, :-1]  # last column is the bias term
        gain = model.get_booster().get_score(importance_type="total_gain")
        perm = permutation_importance(model, X, y, rng, args.repeats)

        for i, f in enumerate(features):
            rows.append({"target": target, "feature": f,
                         "mean_abs_shap": float(np.abs(shap_vals[:, i]).mean()),
                         "mean_shap": float(shap_vals[:, i].mean()),
                         "total_gain": float(gain.get(f, 0.0)),
                         "permutation_rmse_increase": perm[f]})
        frame = train[["origin", "k", "target"]].rename(columns={"target": "target_date"}).copy()
        frame.insert(3, "target_name", target)
        frame[features] = shap_vals
        shap_frames.append(frame)
        print(f"  done {target}")

    detail = pd.DataFrame(rows)
    # Aggregate: sum |SHAP| across targets (same units: percentage points).
    summary = detail.groupby("feature", as_index=False).agg(
        mean_abs_shap_sum=("mean_abs_shap", "sum"),
        total_gain=("total_gain", "sum"),
        permutation_rmse_increase=("permutation_rmse_increase", "mean"))
    summary["shap_share_pct"] = 100 * summary["mean_abs_shap_sum"] / summary["mean_abs_shap_sum"].sum()
    summary["gain_share_pct"] = 100 * summary["total_gain"] / summary["total_gain"].sum()
    summary = summary.sort_values("shap_share_pct", ascending=False).reset_index(drop=True)

    tag = f"{args.kind}_{args.config_id}"
    detail.to_csv(args.output_dir / f"importance_{tag}.csv", index=False)
    summary.to_csv(args.output_dir / f"summary_{tag}.csv", index=False)
    pd.concat(shap_frames).to_csv(args.output_dir / f"shap_values_{tag}.csv",
                                  index=False, date_format="%Y-%m-%d")
    print("\n", summary.round(3).to_string(index=False))
    print(f"\nSaved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
