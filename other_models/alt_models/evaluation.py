"""Metrics and dependence-aware forecast comparison for the alternative models.

All residuals are corrected yield errors in basis points:
    resid = 100 * (actual_yield_error - predicted_yield_error)
          = 100 * (actual_yield - corrected_forecast_yield).

Per-origin losses (mean squared residual over every horizon and maturity of an origin)
are the unit of inference. Adjacent origins share realized target months, so tests use
Newey-West HAC variances and moving-block bootstraps over contiguous origins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .common import KEYS, MATURITIES, YIELD_TARGETS

PRED_COLS = [f"pred_yield_{m}m" for m in MATURITIES]
RESID_COLS = [f"r{m}" for m in MATURITIES]


def residual_frame(preds: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Long frame keyed by (model, origin, k, target) with residuals r3..r120 in bps."""
    actual = panel.set_index(KEYS)[YIELD_TARGETS]
    a = actual.loc[pd.MultiIndex.from_frame(preds[KEYS])].to_numpy()
    out = preds[["model"] + KEYS].copy()
    out[RESID_COLS] = 100 * (a - preds[PRED_COLS].to_numpy())
    return out


def common_rows(resid: pd.DataFrame) -> pd.DataFrame:
    """Keep only (origin, k) rows that every model predicted, so comparisons are like-for-like."""
    n_models = resid["model"].nunique()
    counts = resid.groupby(["origin", "k"])["model"].transform("nunique")
    return resid.loc[counts == n_models].copy()


def curve_shape_errors(r: pd.DataFrame) -> pd.DataFrame:
    """Level, slope and curvature errors of the residual curve (these are linear in yields)."""
    return pd.DataFrame({
        "level": r[RESID_COLS].mean(axis=1),
        "slope": r["r120"] - r["r3"],
        "curvature": 2 * r["r60"] - r["r24"] - r["r120"],
    }, index=r.index)


def summary_table(resid: pd.DataFrame, reference: str | None = None) -> pd.DataFrame:
    rows = []
    ref_loss = origin_losses(resid).get(reference) if reference else None
    for model, r in resid.groupby("model"):
        v = r[RESID_COLS].to_numpy()
        shape = curve_shape_errors(r)
        row = {
            "model": model,
            "rmse_bps": np.sqrt(np.mean(v ** 2)),
            "mae_bps": np.mean(np.abs(v)),
            "bias_bps": np.mean(v),
            "level_rmse_bps": np.sqrt(np.mean(shape["level"] ** 2)),
            "slope_rmse_bps": np.sqrt(np.mean(shape["slope"] ** 2)),
            "curvature_rmse_bps": np.sqrt(np.mean(shape["curvature"] ** 2)),
            "n_origins": r["origin"].nunique(),
        }
        if ref_loss is not None and model != reference:
            loss = origin_losses(r)[model]
            joined = pd.concat([loss, ref_loss], axis=1, join="inner")
            row[f"win_rate_vs_{reference}"] = float((joined.iloc[:, 0] < joined.iloc[:, 1]).mean())
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model").sort_values("rmse_bps")
    zero = [m for m in table.index if m == "no_correction" or m.endswith(":no_correction")]
    if zero:
        table["skill_vs_no_correction_pct"] = 100 * (1 - table["rmse_bps"] / table.loc[zero[0], "rmse_bps"])
    return table


def rmse_by(resid: pd.DataFrame, by: str) -> pd.DataFrame:
    """RMSE (bps) by maturity (by='maturity') or by horizon (by='k')."""
    if by == "maturity":
        return resid.groupby("model")[RESID_COLS].apply(lambda r: np.sqrt((r ** 2).mean())).rename(
            columns=lambda c: f"{c[1:]}m")
    return resid.groupby(["model", by])[RESID_COLS].apply(
        lambda r: float(np.sqrt(np.mean(r.to_numpy() ** 2)))).unstack(by)


def origin_losses(resid: pd.DataFrame) -> pd.DataFrame:
    """Columns = models, index = origin, values = mean squared residual (bps^2) at that origin."""
    sq = resid[RESID_COLS].pow(2).mean(axis=1)
    return sq.groupby([resid["model"], resid["origin"]]).mean().unstack("model")


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def newey_west_var(x: np.ndarray, lag: int) -> float:
    """HAC (Bartlett) long-run variance of the mean of x."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    gamma0 = x @ x / n
    lrv = gamma0
    for j in range(1, min(lag, n - 1) + 1):
        w = 1 - j / (lag + 1)
        lrv += 2 * w * (x[j:] @ x[:-j] / n)
    return max(lrv, 1e-12) / n


def diebold_mariano(loss_a, loss_b, lag: int = 12) -> dict:
    """DM test on per-origin loss differential d = loss_a - loss_b (negative = a better).

    Uses a Newey-West variance with `lag` (>= max horizon - 1 because origins overlap) and
    the Harvey-Leybourne-Newbold small-sample correction with a t(n-1) reference.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    h = lag + 1
    stat = d.mean() / np.sqrt(newey_west_var(d, lag))
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat *= hln
    return {"mean_diff": d.mean(), "dm_stat": stat, "p_two_sided": 2 * stats.t.sf(abs(stat), n - 1),
            "p_a_better": stats.t.cdf(stat, n - 1), "n": n}


def clark_west(resid_small: pd.DataFrame, resid_big: pd.DataFrame, pred_big_minus_small: np.ndarray,
               origins: pd.Series, lag: int = 12) -> dict:
    """Clark-West (2007) test that the larger (nesting) model improves on the nested one.

    f = e_small^2 - (e_big^2 - (yhat_big - yhat_small)^2), averaged per origin; one-sided.
    The nested model is typically no correction (prediction 0), so yhat_small = 0.
    """
    e_s = resid_small[RESID_COLS].to_numpy()
    e_b = resid_big[RESID_COLS].to_numpy()
    adj = (100 * np.asarray(pred_big_minus_small)) ** 2
    f = (e_s ** 2 - (e_b ** 2 - adj)).mean(axis=1)
    per_origin = pd.Series(f).groupby(np.asarray(origins)).mean().to_numpy()
    stat = per_origin.mean() / np.sqrt(newey_west_var(per_origin, lag))
    return {"cw_stat": stat, "p_one_sided": stats.norm.sf(stat), "n": len(per_origin)}


def block_bootstrap_rmse_diff(loss_a, loss_b, block: int = 12, n_boot: int = 2000, seed: int = 42,
                              alpha: float = 0.05) -> dict:
    """Moving-block bootstrap CI for RMSE_a - RMSE_b over contiguous origins."""
    a, b = np.asarray(loss_a, float), np.asarray(loss_b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    diffs = np.sqrt(a[idx].mean(axis=1)) - np.sqrt(b[idx].mean(axis=1))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"rmse_diff": np.sqrt(a.mean()) - np.sqrt(b.mean()), "ci_low": lo, "ci_high": hi,
            "p_a_not_better": float((diffs >= 0).mean())}


def pairwise_tests(losses: pd.DataFrame, reference: str, lag: int = 12, block: int = 12,
                   n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for model in losses.columns:
        if model == reference:
            continue
        dm = diebold_mariano(losses[model], losses[reference], lag)
        bb = block_bootstrap_rmse_diff(losses[model], losses[reference], block, n_boot)
        rows.append({"model": model, "vs": reference, "rmse_diff_bps": bb["rmse_diff"],
                     "ci95_low": bb["ci_low"], "ci95_high": bb["ci_high"],
                     "dm_stat": dm["dm_stat"], "dm_p_two_sided": dm["p_two_sided"],
                     "dm_p_model_better": dm["p_a_better"]})
    out = pd.DataFrame(rows).set_index("model").sort_values("rmse_diff_bps")
    # Holm adjustment across all models compared to the same reference.
    p = out["dm_p_two_sided"].to_numpy()
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    out["dm_p_holm"] = adj
    return out


def model_confidence_set(losses: pd.DataFrame, size: float = 0.10, block: int = 12, reps: int = 2000,
                         seed: int = 42) -> pd.DataFrame:
    """Hansen-Lunde-Nason MCS (arch implementation) on per-origin losses."""
    from arch.bootstrap import MCS

    mcs = MCS(losses.dropna(), size=size, reps=reps, block_size=block, method="R", seed=seed)
    mcs.compute()
    p = mcs.pvalues.rename(columns={"Pvalue": "mcs_pvalue"})
    p["in_mcs"] = p.index.isin(mcs.included)
    return p.sort_values("mcs_pvalue", ascending=False)


# --------------------------------------------------------------------------- #
# Regimes (all defined from information available at the origin)
# --------------------------------------------------------------------------- #
def origin_regimes(panel: pd.DataFrame) -> pd.DataFrame:
    o = panel.drop_duplicates("origin").set_index("origin").sort_index()
    out = pd.DataFrame(index=o.index)
    out["policy"] = np.where(o["fed_funds_chg_6m"] > 0.125, "rising",
                             np.where(o["fed_funds_chg_6m"] < -0.125, "falling", "on_hold"))
    # Expanding median uses only past and current origins: no look-ahead in thresholds.
    infl_med = o["inflation"].expanding(min_periods=24).median()
    out["inflation"] = np.where(o["inflation"] > infl_med, "high", "low")
    out["curve"] = np.where(o["yield_120m_origin"] - o["yield_3m_origin"] < 0, "inverted", "positive")
    vol = o["yield_120m_origin"].diff().rolling(12).std()
    vol_med = vol.expanding(min_periods=24).median()
    out["volatility"] = np.where(vol > vol_med, "high", "low")
    return out


def rmse_by_regime(resid: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for col in regimes.columns:
        lab = resid["origin"].map(regimes[col])
        sq = resid[RESID_COLS].pow(2).mean(axis=1)
        t = np.sqrt(sq.groupby([resid["model"], lab]).mean()).unstack()
        t.columns = pd.MultiIndex.from_product([[col], t.columns])
        frames.append(t)
    return pd.concat(frames, axis=1)


REFERENCE_MODELS = ("yield:no_correction", "beta:xgb_d2_n100", "yield:xgb_d2_n100")


def scoreboard(new_preds, panel: pd.DataFrame, window: str = "screening",
               references=REFERENCE_MODELS, reference: str = "yield:xgb_d2_n100") -> pd.DataFrame:
    """Quick notebook-level comparison of freshly built models against saved references.

    Adds a DM test (HAC lag 12) and a moving-block bootstrap CI against `reference`.
    """
    from .common import PRED_DIR

    frames = []
    for p in new_preds:
        p = p.copy()
        p["model"] = p["kind"] + ":" + p["model"]
        frames.append(p)
    for label in references:
        kind, name = label.split(":", 1)
        path = PRED_DIR / window / f"{kind}__{name}.csv.gz"
        if path.exists() and label not in {f["model"].iloc[0] for f in frames}:
            p = pd.read_csv(path, parse_dates=["origin", "target"])
            p["model"] = label
            frames.append(p)
    resid = common_rows(residual_frame(pd.concat(frames, ignore_index=True), panel))
    have_ref = reference in set(resid["model"])
    table = summary_table(resid, reference if have_ref else None)
    if have_ref:
        tests = pairwise_tests(origin_losses(resid), reference, n_boot=1000)
        table = table.join(tests[["rmse_diff_bps", "ci95_low", "ci95_high", "dm_p_two_sided"]])
    return table
