"""Shared walk-forward infrastructure for the alternative error-correction models.

Every notebook in other_models/alt_models uses this module so that all candidate
models see exactly the same

* data (data/MLdatabase.csv and data/MLyielddatabase.csv, merged on origin/k/target),
* feature sets and feature timing (the lists in main_model/train_*_error_models.py),
* forecast origins (SCREENING or HOLDOUT window, every origin, no sub-sampling),
* training rule (only rows whose target date is <= the forecast origin), and
* scoring space (yield errors in basis points, against actual Treasury yields).

Beta-error models predict the three Nelson-Siegel factor errors; their predictions are
mapped to the eight maturities with the fixed loadings (the baseline yield forecast is
exactly forecast_beta @ loadings), so beta and direct-yield models are scored on the same
actual yields. The NS fitting residual is therefore part of every model's error.

Hyper-parameters are tuned only inside the training window with *purged* time-ordered
folds: a validation fold covers a contiguous block of origins and its fitting rows must
have been realized before the block starts. Models are re-tuned once per block of
RETUNE_MONTHS origins and re-fitted at every origin.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main_model import train_error_models as _beta_mod  # noqa: E402
from main_model import train_yield_error_models as _yield_mod  # noqa: E402
from main_model.nelson_siegel import LAMBDA, MATURITIES, ns_loadings  # noqa: E402

ALT_DIR = Path(__file__).resolve().parent
PRED_DIR = ALT_DIR / "predictions"
RESULTS_DIR = ALT_DIR / "results"

KEYS = ["origin", "k", "target"]
MATURITIES = tuple(int(m) for m in MATURITIES)
LOADINGS = ns_loadings(np.array(MATURITIES), LAMBDA)  # 8 x 3

BETA_FEATURES = list(_beta_mod.FEATURES)
YIELD_FEATURES = list(_yield_mod.FEATURES)
BETA_TARGETS = list(_beta_mod.TARGETS)
YIELD_TARGETS = list(_yield_mod.TARGETS)
MACRO_FEATURES = [f for f in BETA_FEATURES if f != "k" and not f.endswith("_origin")]
CURVE_SHAPE_FEATURES = ["curve_level", "curve_slope", "curve_curvature"]

# Screening origins end 12 months before the holdout so that no screening target date
# falls inside the holdout's target period (max horizon = 12). 2021 origins are purged.
SCREEN_START = pd.Timestamp("2008-01-31")
SCREEN_END = pd.Timestamp("2020-12-31")
HOLDOUT_START = pd.Timestamp("2022-01-31")
RETUNE_MONTHS = 12
SEED = 42


def spec(kind: str) -> dict:
    if kind == "beta":
        return {"features": list(BETA_FEATURES), "targets": list(BETA_TARGETS)}
    if kind == "yield":
        return {"features": list(YIELD_FEATURES), "targets": list(YIELD_TARGETS)}
    raise ValueError("kind must be 'beta' or 'yield'")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_panel() -> pd.DataFrame:
    """One row per (origin, k, target) with beta and yield errors and all origin features."""
    beta = pd.read_csv(ROOT / "data" / "MLdatabase.csv", parse_dates=["origin", "target"])
    yld = pd.read_csv(ROOT / "data" / "MLyielddatabase.csv", parse_dates=["origin", "target"])
    extra = [c for c in yld.columns if c not in beta.columns]
    panel = beta.merge(yld[KEYS + extra], on=KEYS, how="inner", validate="one_to_one")
    if len(panel) != len(beta) or len(panel) != len(yld):
        raise ValueError("MLdatabase and MLyielddatabase do not cover the same forecast rows.")
    y = {m: panel[f"yield_{m}m_origin"] for m in MATURITIES}
    # Deterministic curve-shape transforms of origin yields (no fitting, no leakage).
    panel["curve_level"] = sum(y.values()) / len(MATURITIES)
    panel["curve_slope"] = y[120] - y[3]
    panel["curve_curvature"] = 2 * y[60] - y[24] - y[120]
    panel["month_id"] = panel["origin"].dt.year * 12 + panel["origin"].dt.month
    return panel.sort_values(["origin", "k"]).reset_index(drop=True)


def evaluation_origins(panel: pd.DataFrame, window: str = "screening") -> list[pd.Timestamp]:
    origins = pd.Series(sorted(panel["origin"].unique()))
    if window == "screening":
        chosen = origins[(origins >= SCREEN_START) & (origins <= SCREEN_END)]
    elif window == "holdout":
        chosen = origins[origins >= HOLDOUT_START]
    elif window == "all":
        chosen = origins[origins >= SCREEN_START]
    else:
        raise ValueError("window must be 'screening', 'holdout' or 'all'")
    return [pd.Timestamp(o) for o in chosen]


def add_error_lags(panel: pd.DataFrame, targets, same_k_lags=(0, 1), latest_h1=True) -> tuple[pd.DataFrame, list[str]]:
    """Add realized-error features that were known at each forecast origin.

    For row (origin O, horizon k):
      <t>_samek_lag{j}: error of target t at the same horizon k from origin O-k-j, whose
                        target date O-j is <= O (j >= 0), so it was realized by origin O.
      <t>_h1_latest:   the 1-month-ahead error made at O-1 (target date O): the most recent
                        baseline miss.
    Missing early values stay NaN; models drop or impute them inside training.
    """
    panel = panel.copy()
    lookup = panel.set_index(["month_id", "k"])[list(targets)]
    names = []
    for t in targets:
        for j in same_k_lags:
            idx = pd.MultiIndex.from_arrays([panel["month_id"] - panel["k"] - j, panel["k"]])
            name = f"{t}_samek_lag{j}"
            panel[name] = lookup[t].reindex(idx).to_numpy()
            names.append(name)
        if latest_h1:
            idx = pd.MultiIndex.from_arrays([panel["month_id"] - 1, np.ones(len(panel), dtype=int)])
            name = f"{t}_h1_latest"
            panel[name] = lookup[t].reindex(idx).to_numpy()
            names.append(name)
    return panel, names


# --------------------------------------------------------------------------- #
# Yield-space conversion and scoring
# --------------------------------------------------------------------------- #
def to_yield_space(pred: np.ndarray, kind: str) -> np.ndarray:
    """Predicted errors in native target units -> predicted yield errors (pct points)."""
    pred = np.asarray(pred, dtype=float)
    return pred @ LOADINGS.T if kind == "beta" else pred


def yield_mse_bps(actual: np.ndarray, pred: np.ndarray, kind: str) -> float:
    resid = to_yield_space(np.asarray(actual) - np.asarray(pred), kind) * 100
    return float(np.mean(resid ** 2))


# --------------------------------------------------------------------------- #
# Purged time-series tuning
# --------------------------------------------------------------------------- #
def purged_folds(train: pd.DataFrame, origin, n_folds: int = 3, val_months: int = 24):
    """Yield (fit_mask, val_mask) pairs over the training frame.

    Fold f validates on origins in (O - (f+1)*val_months, O - f*val_months] (only rows that
    were realized by O, which `train` already guarantees) and fits on rows whose target
    date is <= the start of that block, so no fitting row overlaps the validation period.
    """
    o = pd.Timestamp(origin)
    for f in range(n_folds):
        start = o - pd.offsets.MonthEnd((f + 1) * val_months)
        end = o - pd.offsets.MonthEnd(f * val_months)
        fit = (train["target"] <= start).to_numpy()
        val = ((train["origin"] > start) & (train["origin"] <= end)).to_numpy()
        if fit.sum() >= 200 and val.sum() >= 24:
            yield fit, val


@dataclass
class TuneResult:
    params: dict
    score: float
    table: pd.DataFrame = field(default_factory=pd.DataFrame)


def tune(evaluate: Callable[[dict, pd.DataFrame, pd.DataFrame], float], candidates, train, origin,
         n_folds=3, val_months=24) -> TuneResult:
    """Pick the candidate with the lowest mean purged-fold yield MSE (bps^2).

    evaluate(params, fit_frame, val_frame) must return the yield-space MSE on val_frame.
    """
    folds = list(purged_folds(train, origin, n_folds, val_months))
    if not folds:
        raise ValueError("No purged folds available; training window too short.")
    rows = []
    for params in candidates:
        scores = [evaluate(params, train.loc[f], train.loc[v]) for f, v in folds]
        rows.append({**params, "cv_mse_bps2": float(np.mean(scores))})
    table = pd.DataFrame(rows)
    best = int(table["cv_mse_bps2"].idxmin())
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in rows[best].items() if k != "cv_mse_bps2"}
    return TuneResult(params, float(table.loc[best, "cv_mse_bps2"]), table)


def tune_optuna(evaluate, suggest: Callable, train, origin, n_trials=25, seed=SEED,
                n_folds=3, val_months=24) -> TuneResult:
    """Optuna (TPE) version of `tune`; suggest(trial) -> params dict."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = list(purged_folds(train, origin, n_folds, val_months))
    if not folds:
        raise ValueError("No purged folds available; training window too short.")

    def objective(trial):
        params = suggest(trial)
        return float(np.mean([evaluate(params, train.loc[f], train.loc[v]) for f, v in folds]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    table = study.trials_dataframe(attrs=("number", "params", "value"))
    best = suggest(optuna.trial.FixedTrial(study.best_params))
    return TuneResult(best, float(study.best_value), table)


# --------------------------------------------------------------------------- #
# Forecasters and the walk-forward engine
# --------------------------------------------------------------------------- #
class Forecaster:
    """Base class. Subclasses implement fit/predict on DataFrames.

    fit(train, origin, retune) receives only rows realized by `origin`; `retune` is True at
    the first origin of each RETUNE_MONTHS block. predict(test) returns an array of shape
    (len(test), len(targets)) in native target units.
    """

    name = "forecaster"

    def __init__(self, kind: str):
        self.kind = kind
        self.targets = spec(kind)["targets"]
        self.params: dict = {}

    def fit(self, train: pd.DataFrame, origin, retune: bool):  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, test: pd.DataFrame) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class ZeroForecaster(Forecaster):
    """No correction: the Diebold-Li baseline itself."""

    name = "no_correction"

    def fit(self, train, origin, retune):
        return self

    def predict(self, test):
        return np.zeros((len(test), len(self.targets)))


class HorizonMeanForecaster(Forecaster):
    """Intercept-only benchmark: expanding mean of each target error by horizon k."""

    name = "horizon_mean"

    def fit(self, train, origin, retune):
        self.means = train.groupby("k")[self.targets].mean()
        self.overall = train[self.targets].mean()
        return self

    def predict(self, test):
        out = self.means.reindex(test["k"]).to_numpy()
        fill = np.broadcast_to(self.overall.to_numpy(), out.shape)
        return np.where(np.isfinite(out), out, fill)


def _run_block(make_forecaster, panel, origins, verbose):
    forecaster = make_forecaster()
    parts = []
    for i, origin in enumerate(origins):
        train = panel.loc[panel["target"] <= origin]
        test = panel.loc[panel["origin"] == origin]
        if test.empty:
            continue
        forecaster.fit(train, origin, retune=(i == 0))
        pred = np.asarray(forecaster.predict(test), dtype=float)
        if pred.shape != (len(test), len(forecaster.targets)) or not np.isfinite(pred).all():
            raise ValueError(f"{forecaster.name}: bad predictions at {origin.date()}")
        part = test[KEYS].copy()
        part[[f"pred_{t}" for t in forecaster.targets]] = pred
        part[[f"pred_yield_{m}m" for m in MATURITIES]] = to_yield_space(pred, forecaster.kind)
        part["n_train"] = len(train)
        part["params"] = json.dumps(forecaster.params, default=str, sort_keys=True)
        parts.append(part)
    if verbose and origins:
        print(f"  {forecaster.name}: block {origins[0].date()}..{origins[-1].date()} done", flush=True)
    return parts


def walk_forward(make_forecaster: Callable[[], Forecaster], panel: pd.DataFrame, origins,
                 n_jobs: int = 4, block_months: int = RETUNE_MONTHS, verbose: bool = True) -> pd.DataFrame:
    """Expanding-window walk-forward predictions at every origin in `origins`.

    Origins are split into consecutive blocks of `block_months`; each block gets a fresh
    forecaster that re-tunes at the block's first origin and re-fits at every origin. Blocks
    are independent, so they run in parallel without changing the results.
    """
    from joblib import Parallel, delayed

    origins = sorted(pd.Timestamp(o) for o in origins)
    blocks = [origins[i:i + block_months] for i in range(0, len(origins), block_months)]
    started = time.monotonic()
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_block)(make_forecaster, panel, b, verbose) for b in blocks
    )
    parts = [p for block in results for p in block]
    out = pd.concat(parts, ignore_index=True)
    probe = make_forecaster()
    out.insert(3, "model", probe.name)
    out.insert(4, "kind", probe.kind)
    if verbose:
        print(f"{probe.name} ({probe.kind}): {out['origin'].nunique()} origins, {len(out)} rows, "
              f"{time.monotonic() - started:.0f}s", flush=True)
    return out


# --------------------------------------------------------------------------- #
# Saving / loading predictions
# --------------------------------------------------------------------------- #
def save_predictions(pred: pd.DataFrame, window: str = "screening") -> Path:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    name, kind = pred["model"].iloc[0], pred["kind"].iloc[0]
    path = PRED_DIR / window / f"{kind}__{name}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.6g")
    return path


def load_predictions(window: str = "screening") -> pd.DataFrame:
    files = sorted((PRED_DIR / window).glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No saved predictions in {PRED_DIR / window}; run notebooks 01-05 first.")
    frames = [pd.read_csv(f, parse_dates=["origin", "target"]) for f in files]
    out = pd.concat(frames, ignore_index=True)
    out["model"] = out["kind"] + ":" + out["model"]  # unique label across beta / yield models
    return out


def quick_score(pred: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """Overall yield RMSE (bps) and skill vs no correction for one prediction frame."""
    actual = panel.set_index(KEYS).loc[pd.MultiIndex.from_frame(pred[KEYS]), YIELD_TARGETS].to_numpy()
    p = pred[[f"pred_yield_{m}m" for m in MATURITIES]].to_numpy()
    rmse = float(np.sqrt(np.mean(((actual - p) * 100) ** 2)))
    rmse0 = float(np.sqrt(np.mean((actual * 100) ** 2)))
    return {"model": pred["model"].iloc[0], "kind": pred["kind"].iloc[0], "rmse_bps": rmse,
            "rmse_no_correction_bps": rmse0, "skill_pct": 100 * (1 - rmse / rmse0)}


class SklearnForecaster(Forecaster):
    """Wrap any sklearn-style estimator factory.

    make_estimator(params) -> estimator with fit(X, Y) / predict(X) for 2-D Y (wrap
    single-output estimators with sklearn.multioutput.MultiOutputRegressor).
    Exactly one of `grid` (list of param dicts, exhaustive) or `suggest` (Optuna) may be
    given; with neither, `fixed` params are used unchanged.
    """

    def __init__(self, kind, name, make_estimator, features=None, grid=None, suggest=None,
                 n_trials=25, fixed=None, n_folds=3, val_months=24):
        super().__init__(kind)
        self.name = name
        self.make_estimator = make_estimator
        self.features = list(features) if features is not None else spec(kind)["features"]
        self.grid, self.suggest, self.n_trials = grid, suggest, n_trials
        self.params = dict(fixed or {})
        self.n_folds, self.val_months = n_folds, val_months
        self.tune_table = None

    def _xy(self, frame):
        frame = frame.dropna(subset=self.features + self.targets)
        return frame[self.features].to_numpy(float), frame[self.targets].to_numpy(float)

    def _evaluate(self, params, fit_frame, val_frame):
        Xf, Yf = self._xy(fit_frame)
        Xv, Yv = self._xy(val_frame)
        est = self.make_estimator(params).fit(Xf, Yf)
        return yield_mse_bps(Yv, np.asarray(est.predict(Xv)).reshape(Yv.shape), self.kind)

    def fit(self, train, origin, retune):
        if retune and (self.grid or self.suggest):
            if self.suggest is not None:
                res = tune_optuna(self._evaluate, self.suggest, train, origin, self.n_trials,
                                  n_folds=self.n_folds, val_months=self.val_months)
            else:
                res = tune(self._evaluate, self.grid, train, origin, self.n_folds, self.val_months)
            self.params, self.tune_table = res.params, res.table
        X, Y = self._xy(train)
        self.estimator = self.make_estimator(self.params).fit(X, Y)
        return self

    def predict(self, test):
        X = test[self.features].to_numpy(float)
        if np.isnan(X).any():
            # Lag features can be missing very early; impute with training medians is not
            # needed in the evaluation window, so fail loudly instead of silently guessing.
            raise ValueError(f"{self.name}: missing feature values in test rows.")
        return np.asarray(self.estimator.predict(X)).reshape(len(test), len(self.targets))
