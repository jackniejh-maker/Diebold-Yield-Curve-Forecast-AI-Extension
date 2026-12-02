"""SHAP importance, feature-group analysis, backward elimination and curve-PCA tests
for the XGBoost error models.

Run from the repository root:
    python -B -m model_analytics.feature_analysis                         # everything, both models
    python -B -m model_analytics.feature_analysis --model yield --task shap --plots
    python -B -m model_analytics.feature_analysis --model yield --task ablation --groups
    python -B -m model_analytics.feature_analysis --model yield --task ablation --pca-curve 3
    python -B -m model_analytics.feature_analysis --model yield --task pca --n-jobs 4

Extra dependencies (not in requirements.txt):
    pip install shap matplotlib joblib

TASKS
  shap      Train once on every realized error (target <= origin) and report mean
            |SHAP| per feature AND per feature group. Beta models are converted into
            yield space (bps) so both model types are comparable. In-sample: it shows
            what the model uses, not whether the use helps.
  ablation  Backward elimination scored out-of-sample with an expanding-window
            walk-forward test (train on target <= O, predict origin O; no look-ahead).
            Errors are scored in yield space (bps). Each round drops the unit whose
            removal gives the lowest RMSE, down to one unit. With --groups the units
            are feature groups instead of single features.
  pca       Explained variance of the curve block (origin yields or origin betas), then a
            walk-forward comparison of raw curve inputs vs. the first N principal components.
            PCA is always re-fit inside each training window, so there is no leakage.

Skill = 1 - RMSE / RMSE of "no correction" (predict error = 0).

FEATURE GROUPS
  horizon (k) | curve (*_origin columns) | policy (fed funds level/changes)
  macro (inflation, unemployment) | sentiment
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main_model import train_error_models as beta_mod
from main_model import train_yield_error_models as yield_mod
from main_model.nelson_siegel import LAMBDA, MATURITIES, ns_loadings

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
PC_PREFIX = "curve_pc"

# Same fixed settings as the training scripts; only depth / trees / lr vary.
COMMON_PARAMS = {
    "objective": "reg:squarederror", "booster": "gbtree",
    "tree_method": "hist", "device": "cpu", "n_jobs": 1,
    "subsample": 1.0, "colsample_bytree": 1.0,
    "min_child_weight": 1.0, "gamma": 0.0,
    "reg_alpha": 0.0, "reg_lambda": 1.0, "max_bin": 256, "base_score": 0.0,
}
LOADINGS = ns_loadings(MATURITIES, LAMBDA)  # 8 x 3: beta errors -> yield errors


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def model_spec(name):
    """Data path, feature list, target list and a residual -> yield-bps converter."""
    if name == "beta":
        return {
            "path": beta_mod.DEFAULT_DATA_PATH,
            "features": list(beta_mod.FEATURES),
            "targets": list(beta_mod.TARGETS),
            # Nelson-Siegel is linear in the betas, so beta errors map exactly to yield errors.
            "to_bps": lambda r: (r @ LOADINGS.T) * 100,
        }
    return {
        "path": yield_mod.DEFAULT_DATA_PATH,
        "features": list(yield_mod.FEATURES),
        "targets": list(yield_mod.TARGETS),
        "to_bps": lambda r: r * 100,
    }


def load_data(spec):
    data = pd.read_csv(spec["path"], parse_dates=["origin", "target"])
    return data.sort_values(["origin", "k"]).reset_index(drop=True)


def make_params(depth, trees, lr, seed):
    return {**COMMON_PARAMS, "learning_rate": lr, "random_state": seed,
            "max_depth": depth, "n_estimators": trees}


def curve_columns(features):
    """The origin curve block: origin yields (yield model) or origin betas (beta model)."""
    return [f for f in features if f.endswith("_origin")]


def effective_features(spec, pca_n):
    """Feature list, with the curve block replaced by pca_n components if requested."""
    features = spec["features"]
    if not pca_n:
        return list(features)
    curve = set(curve_columns(features))
    if not 1 <= pca_n <= len(curve):
        raise ValueError(f"--pca-curve must be between 1 and {len(curve)} for this model.")
    out, inserted = [], False
    for f in features:
        if f in curve:
            if not inserted:
                out += [f"{PC_PREFIX}{i + 1}" for i in range(pca_n)]
                inserted = True
        else:
            out.append(f)
    return out


def feature_groups(features):
    """Map group name -> features present in `features` (works with or without PCs)."""
    spec = {
        "horizon": lambda f: f == "k",
        "curve": lambda f: f.endswith("_origin") or f.startswith(PC_PREFIX),
        "policy": lambda f: f.startswith("fed_funds"),
        "macro": lambda f: f in ("inflation", "unemployment_rate", "unemployment_chg"),
        "sentiment": lambda f: f == "sentiment_score",
    }
    groups = {g: [f for f in features if rule(f)] for g, rule in spec.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    grouped = {f for cols in groups.values() for f in cols}
    for f in features:  # anything unrecognised stays its own group
        if f not in grouped:
            groups[f] = [f]
    return groups


def add_pcs(train, test, curve, n):
    """Fit PCA on the training window's origin curves; append PC columns to train and test.

    One row per distinct origin is used for the fit, so origins with more realized
    horizons are not over-weighted. Trees do not need scaling; the curve columns share
    units, so the PCA is fit on raw (centered) values as is standard for yield curves.
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n).fit(train.drop_duplicates("origin")[curve].to_numpy(float))
    names = [f"{PC_PREFIX}{i + 1}" for i in range(n)]

    def attach(df):
        if df is None:
            return None
        out = df.copy()
        out[names] = pca.transform(df[curve].to_numpy(float))
        return out

    return attach(train), attach(test)


# --------------------------------------------------------------------------- #
# Task 1: SHAP (features and groups)
# --------------------------------------------------------------------------- #
def run_shap(name, spec, data, params, origin, plots, pca_n, tag):
    import shap  # imported lazily so the other tasks work without it

    origin = pd.Timestamp(origin) if origin else data["origin"].max()
    train = data.loc[data["target"] <= origin]
    features, targets = effective_features(spec, pca_n), spec["targets"]
    if pca_n:
        train, _ = add_pcs(train, None, curve_columns(spec["features"]), pca_n)
    print(f"[{tag}] SHAP: training on {len(train)} realized rows (cutoff {origin.date()})", flush=True)

    shap_by_target = {}
    for target in targets:
        model = XGBRegressor(**params).fit(train[features], train[target])
        shap_by_target[target] = np.asarray(shap.TreeExplainer(model).shap_values(train[features]))

    native = pd.DataFrame(
        {t: np.abs(v).mean(axis=0) for t, v in shap_by_target.items()}, index=features
    )

    # Pooled importance in yield space (bps): rows x features x 8 maturities.
    if name == "beta":
        stacked = np.stack([shap_by_target[t] for t in targets], axis=-1)  # rows x feat x 3
        yield_shap = np.einsum("mb,rfb->rfm", LOADINGS, stacked) * 100
    else:
        yield_shap = np.stack([shap_by_target[t] for t in targets], axis=-1) * 100
    pooled = np.abs(yield_shap).mean(axis=(0, 2))

    summary = native.copy()
    summary["mean_abs_shap_bps"] = pooled
    summary["share_pct"] = 100 * pooled / pooled.sum()
    summary = summary.sort_values("mean_abs_shap_bps", ascending=False)
    summary.index.name = "feature"

    # Group importance: SHAP values are additive, so sum within a group BEFORE taking |.|.
    # This credits a block of correlated features as one unit instead of splitting it.
    group_rows = {}
    for group, cols in feature_groups(features).items():
        idx = [features.index(c) for c in cols]
        group_rows[group] = np.abs(yield_shap[:, idx, :].sum(axis=1)).mean()
    groups = pd.DataFrame({"n_features": {g: len(c) for g, c in feature_groups(features).items()},
                           "mean_abs_shap_bps": group_rows})
    groups["share_pct"] = 100 * groups["mean_abs_shap_bps"] / groups["mean_abs_shap_bps"].sum()
    groups = groups.sort_values("mean_abs_shap_bps", ascending=False)
    groups.index.name = "group"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / f"shap_importance_{tag}.csv", float_format="%.6f")
    groups.to_csv(OUTPUT_DIR / f"shap_groups_{tag}.csv", float_format="%.6f")
    print(f"\n=== SHAP importance by feature ({tag}); mean |SHAP|, pooled yield bps ===")
    print(summary[["mean_abs_shap_bps", "share_pct"]].round(3).to_string())
    print(f"\n=== SHAP importance by group ({tag}) ===")
    print(groups.round(3).to_string())

    if plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plots.")
            return
        for target, values in shap_by_target.items():
            shap.summary_plot(values, train[features], show=False)
            plt.title(f"{tag}: {target}")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f"shap_summary_{tag}_{target}.png", dpi=130)
            plt.close()
        print(f"Saved SHAP summary plots to {OUTPUT_DIR}")


# --------------------------------------------------------------------------- #
# Walk-forward scoring
# --------------------------------------------------------------------------- #
def walk_forward(data, spec, features, params, test_origins, pca_n=None):
    """Per-origin (sse_model, sse_zero, n_values) in bps^2, scored in yield space."""
    targets, to_bps = spec["targets"], spec["to_bps"]
    curve = curve_columns(spec["features"])
    out = []
    for origin in test_origins:
        train = data.loc[data["target"] <= origin]
        test = data.loc[data["origin"] == origin]
        if train.empty or test.empty:
            continue
        if pca_n:  # re-fit inside every window: no information from after the origin
            train, test = add_pcs(train, test, curve, pca_n)
        preds = np.column_stack([
            XGBRegressor(**params).fit(train[features], train[t]).predict(test[features])
            for t in targets
        ])
        actual = test[targets].to_numpy(dtype=float)
        res_model = to_bps(actual - preds)
        res_zero = to_bps(actual)
        out.append((float((res_model ** 2).sum()), float((res_zero ** 2).sum()), res_model.size))
    return np.array(out)


def summarize(scores):
    sse_m, sse_z, n = scores[:, 0].sum(), scores[:, 1].sum(), scores[:, 2].sum()
    rmse = float(np.sqrt(sse_m / n))
    return rmse, 1 - rmse / float(np.sqrt(sse_z / n))


def paired_t(scores_new, scores_old):
    """t-stat of the per-origin MSE change (positive = new is worse)."""
    diff = scores_new[:, 0] / scores_new[:, 2] - scores_old[:, 0] / scores_old[:, 2]
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return float("nan")
    return float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))


def pick_test_origins(data, start, step):
    origins = sorted(data["origin"].unique())
    chosen = [o for o in origins if o >= pd.Timestamp(start)][::step]
    if len(chosen) < 5:
        raise ValueError("Fewer than 5 test origins; use an earlier --start or a smaller --step.")
    return chosen


# --------------------------------------------------------------------------- #
# Task 2: backward elimination (features or groups)
# --------------------------------------------------------------------------- #
def run_ablation(name, spec, data, params, start, step, tolerance, keep, n_jobs,
                 use_groups, pca_n, tag):
    features = effective_features(spec, pca_n)
    units = feature_groups(features) if use_groups else {f: [f] for f in features}
    unknown = set(keep) - set(units)
    if unknown:
        raise SystemExit(f"Unknown --always-keep entries for {tag}: {sorted(unknown)} "
                         f"(valid: {sorted(units)})")
    label = "groups" if use_groups else "features"
    test_origins = pick_test_origins(data, start, step)
    print(f"[{tag}] Ablation over {len(units)} {label}: {len(test_origins)} walk-forward origins "
          f"({test_origins[0].date()} to {test_origins[-1].date()})", flush=True)

    cache = {}

    def key(names):  # stable order so equal sets share a cache entry
        return tuple(u for u in units if u in names)

    def columns(unit_key):
        cols = [c for u in unit_key for c in units[u]]
        return [f for f in features if f in cols]

    def evaluate_many(sets):
        todo = [s for s in sets if s not in cache]
        results = Parallel(n_jobs=n_jobs)(
            delayed(walk_forward)(data, spec, columns(s), params, test_origins, pca_n) for s in todo
        )
        cache.update(zip(todo, results))
        return [cache[s] for s in sets]

    current = list(units)
    started = time.monotonic()
    prev_scores = evaluate_many([key(current)])[0]
    rmse, skill = summarize(prev_scores)
    path = [dict(step=0, removed="(none)", n_units=len(current), rmse_bps=rmse, skill=skill,
                 delta_rmse_bps=0.0, t_stat=np.nan, remaining=",".join(current))]
    print(f"  all {len(current)} {label}: RMSE {rmse:.2f} bps, skill {skill:+.1%}", flush=True)

    first_round, step_no = None, 0
    while True:
        removable = [u for u in current if u not in keep]
        if len(current) <= 1 or not removable:
            break
        candidates = [key([g for g in current if g != u]) for u in removable]
        scores = evaluate_many(candidates)
        stats = [summarize(s) for s in scores]
        if first_round is None:  # round 1 = classic drop-one importance
            first_round = pd.DataFrame({
                label[:-1]: removable,
                "rmse_without_bps": [r for r, _ in stats],
                "delta_rmse_bps": [r - path[0]["rmse_bps"] for r, _ in stats],
                "t_stat": [paired_t(s, prev_scores) for s in scores],
            }).sort_values("delta_rmse_bps", ascending=False)
        best = int(np.argmin([r for r, _ in stats]))
        removed, (rmse_new, skill_new) = removable[best], stats[best]
        step_no += 1
        current = [g for g in current if g != removed]
        path.append(dict(step=step_no, removed=removed, n_units=len(current), rmse_bps=rmse_new,
                         skill=skill_new, delta_rmse_bps=rmse_new - path[-1]["rmse_bps"],
                         t_stat=paired_t(scores[best], prev_scores), remaining=",".join(current)))
        prev_scores = scores[best]
        print(f"  drop {removed:<22} -> {len(current):2d} {label} left, RMSE {rmse_new:.2f} bps, "
              f"skill {skill_new:+.1%}  [{time.monotonic() - started:.0f}s]", flush=True)

    result = pd.DataFrame(path)
    best_rmse = result["rmse_bps"].min()
    within = result[result["rmse_bps"] <= best_rmse * (1 + tolerance)]
    pick = within.sort_values(["n_units", "rmse_bps"]).iloc[0]

    suffix = "_groups" if use_groups else ""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_DIR / f"ablation_path_{tag}{suffix}.csv", index=False, float_format="%.6f")
    first_round.to_csv(OUTPUT_DIR / f"drop_one_{tag}{suffix}.csv", index=False, float_format="%.6f")

    print(f"\n=== Drop-one importance ({tag}, {label}): RMSE change when removed from the full set ===")
    print("(positive delta = it helps; |t| < 2 means within noise, and t is optimistic because "
          "horizons overlap)")
    print(first_round.round(3).to_string(index=False))
    print(f"\nLowest RMSE on the path: {best_rmse:.2f} bps.")
    print(f"Smallest set within {tolerance:.1%} of that: {int(pick.n_units)} {label}, "
          f"RMSE {pick.rmse_bps:.2f} bps ->\n  {pick.remaining}")
    print(f"Saved results to {OUTPUT_DIR}")


# --------------------------------------------------------------------------- #
# Task 3: curve PCA diagnostic + raw vs. PCA walk-forward comparison
# --------------------------------------------------------------------------- #
def run_pca(name, spec, data, params, start, step, n_jobs, max_components):
    from sklearn.decomposition import PCA

    curve = curve_columns(spec["features"])
    # Diagnostic only (full-sample fit); the comparison below re-fits per training window.
    origins = data.drop_duplicates("origin")
    pca = PCA().fit(origins[curve].to_numpy(float))
    explained = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(curve))],
        "explained_pct": 100 * pca.explained_variance_ratio_,
        "cumulative_pct": 100 * np.cumsum(pca.explained_variance_ratio_),
    })
    print(f"\n=== Curve-block PCA ({name}; {len(curve)} columns, {len(origins)} origins; full sample) ===")
    print(explained.round(3).to_string(index=False))

    test_origins = pick_test_origins(data, start, step)
    counts = [None] + list(range(1, min(len(curve) - 1, max_components) + 1))
    print(f"\n[{name}] Walk-forward: raw curve inputs vs. first N components "
          f"({len(test_origins)} origins)", flush=True)
    all_scores = Parallel(n_jobs=n_jobs)(
        delayed(walk_forward)(data, spec, effective_features(spec, n), params, test_origins, n)
        for n in counts
    )
    raw = all_scores[0]
    rows = []
    for n, scores in zip(counts, all_scores):
        rmse, skill = summarize(scores)
        rows.append({"curve_inputs": "raw" if n is None else f"{n} PCs",
                     "n_model_features": len(effective_features(spec, n)),
                     "rmse_bps": rmse, "skill": skill,
                     "delta_vs_raw_bps": rmse - summarize(raw)[0],
                     "t_vs_raw": np.nan if n is None else paired_t(scores, raw)})
    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    explained.to_csv(OUTPUT_DIR / f"pca_explained_{name}.csv", index=False, float_format="%.6f")
    table.to_csv(OUTPUT_DIR / f"pca_comparison_{name}.csv", index=False, float_format="%.6f")
    print(table.round(3).to_string(index=False))
    print("(negative delta = PCs beat raw inputs; if 3 PCs ~ raw, the curve block carries ~3 dimensions)")
    print(f"Saved results to {OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["beta", "yield", "both"], default="both")
    parser.add_argument("--task", choices=["shap", "ablation", "pca", "all"], default="all")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shap-origin", help="Training cutoff for SHAP (default: latest origin).")
    parser.add_argument("--plots", action="store_true", help="Save SHAP beeswarm plots per target.")
    parser.add_argument("--groups", action="store_true",
                        help="Ablation removes whole feature groups instead of single features.")
    parser.add_argument("--pca-curve", type=int, metavar="N",
                        help="Replace the curve block by N principal components (shap and ablation tasks).")
    parser.add_argument("--max-components", type=int, default=5,
                        help="Largest N compared in the pca task.")
    parser.add_argument("--start", default="2008-01-31", help="First walk-forward test origin.")
    parser.add_argument("--step", type=int, default=6, help="Use every Nth origin from --start.")
    parser.add_argument("--tolerance", type=float, default=0.005,
                        help="Pick the smallest set within this fraction of the best RMSE.")
    parser.add_argument("--always-keep", nargs="*", default=[],
                        help="Features (or groups, with --groups) never removed, e.g. k.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel workers for candidate evaluation.")
    args = parser.parse_args()

    params = make_params(args.depth, args.n_estimators, args.learning_rate, args.seed)
    for name in (["beta", "yield"] if args.model == "both" else [args.model]):
        spec = model_spec(name)
        data = load_data(spec)
        tag = name + (f"_pca{args.pca_curve}" if args.pca_curve else "")
        if args.task in ("shap", "all"):
            run_shap(name, spec, data, params, args.shap_origin, args.plots, args.pca_curve, tag)
        if args.task in ("ablation", "all"):
            run_ablation(name, spec, data, params, args.start, args.step, args.tolerance,
                         set(args.always_keep), args.n_jobs, args.groups, args.pca_curve, tag)
        if args.task in ("pca", "all"):
            run_pca(name, spec, data, params, args.start, args.step, args.n_jobs, args.max_components)


if __name__ == "__main__":
    main()
