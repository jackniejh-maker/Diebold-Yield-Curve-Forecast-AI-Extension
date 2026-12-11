"""Build the extra tables the dashboard needs from results already in the repository.

Nothing is re-estimated. The alternative error-correction models were run walk-forward on
every screening origin (2008-01 to 2020-12) in other_models/alt_models. Five of the seven
backtest windows start from an origin inside that range, so their 12-month forecasts are
already in other_models/alt_models/predictions/screening/. This script takes those rows,
adds them to the Diebold-Li forecast, and scores them exactly like the XGBoost backtests
(backtesting/make_readme_figures.py: RMSE per maturity in bps, then the mean over the 8
maturities).

The 2022 rate-hike window (origin 2021-12) and the 2025 holdout are left out on purpose:
the alternative-model protocol keeps every origin from 2021 on unseen until model and
feature choices are frozen (2021 origins are purged, 2022+ is the holdout).

Outputs (frontend/data/):
    alt_window_rmse.csv          one row per window x model: mean RMSE and RMSE by maturity
    alt_window_forecasts.csv     corrected yield forecasts per window x model x target month
    feature_aug_by_horizon.csv   RMSE by horizon, base vs +feature group (notebook 07 rows)

Run from the repo root:
    python frontend/build_dashboard_data.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from other_models.alt_models import common as C  # noqa: E402
from other_models.alt_models import evaluation as E  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
BT = ROOT / "backtesting" / "results"
MATS = [3, 6, 12, 24, 36, 60, 84, 120]
PRED = [f"pred_yield_{m}m" for m in MATS]
FC = [f"forecast_yield_{m}m" for m in MATS]

WINDOWS = {  # backtest folder -> forecast origin
    "financial_crisis_2008": "2008-08-31",
    "economic_recovery_2014": "2013-12-31",
    "low_volatility_2017": "2016-12-31",
    "normal_policy_adjust_2019": "2018-12-31",
    "covid_2020": "2020-02-29",
}


def wide(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [int(c) for c in df.columns]
    return df[MATS]


def main():
    OUT.mkdir(exist_ok=True)
    panel = C.load_panel()
    preds = C.load_predictions("screening")
    preds = preds[preds["model"].str.split(":").str[1] != "no_correction"]
    family = pd.read_csv(C.RESULTS_DIR / "screening" / "summary.csv", index_col="model")["family"]

    rmse_rows, fc_rows = [], []
    for sc, origin in WINDOWS.items():
        o = pd.Timestamp(origin)
        actual = wide(BT / sc / "baseline_actual_yields.csv")
        base = wide(BT / sc / "baseline_predicted_yields.csv")
        rw = wide(BT / sc / "baseline_benchmark_yields.csv")
        rows = panel[panel["origin"] == o].sort_values("k")
        assert len(rows) == 12, (sc, len(rows))
        dl = rows[FC].to_numpy()
        # the screening panel and the backtest share the same Diebold-Li forecast
        assert np.abs(dl - base.to_numpy()).max() < 1e-6, sc

        def score(model, fam, path):
            per_mat = np.sqrt((((path - actual.to_numpy()) * 100) ** 2).mean(axis=0))
            rmse_rows.append(dict(scenario=sc, origin=origin, model=model, family=fam,
                                  rmse_bps=per_mat.mean(),
                                  **{f"rmse_{m}m": v for m, v in zip(MATS, per_mat)}))
            for t, k, row in zip(actual.index, range(1, 13), path):
                fc_rows.append(dict(scenario=sc, model=model, k=k, target=t.date(),
                                    **{str(m): v for m, v in zip(MATS, row)}))

        score("random_walk", "benchmark", rw.to_numpy())
        score("diebold_li", "benchmark", dl)
        score("actual", "actual", actual.to_numpy())
        sub = preds[preds["origin"] == o]
        for model, g in sub.groupby("model"):
            g = g.sort_values("k")
            if len(g) != 12:
                continue
            score(model, family.get(model, "other"), dl + g[PRED].to_numpy())

        # check: screening XGBoost d2_n100 equals the committed backtest run
        for kind, sub_dir, fname in (("beta", "ml", "corrected_yields.csv"),
                                     ("yield", "ml_yield", "final_yield_curves.csv")):
            cor = pd.read_csv(BT / sc / sub_dir / "corrected" / fname)
            cor = cor[cor.config_id == "d2_n100_lr005"].sort_values("k")[[str(m) for m in MATS]]
            g = sub[sub.model == f"{kind}:xgb_d2_n100"].sort_values("k")
            diff = np.abs(dl + g[PRED].to_numpy() - cor.to_numpy()).max() * 100
            print(f"{sc:28s} {kind:5s} xgb_d2_n100 vs backtest: max |diff| = {diff:.2f} bps")

    rmse = pd.DataFrame(rmse_rows)
    rmse = rmse[rmse.model != "actual"]
    rmse.to_csv(OUT / "alt_window_rmse.csv", index=False, float_format="%.4f")
    pd.DataFrame(fc_rows).to_csv(OUT / "alt_window_forecasts.csv", index=False, float_format="%.5f")

    # ---- feature augmentation: base vs +group, RMSE by horizon on identical rows
    aug_dir = C.PRED_DIR / "screening_feature_aug"
    out = []
    for base_file in sorted(aug_dir.glob("*.csv.gz")):
        if "+" in base_file.name:
            continue
        base = pd.read_csv(base_file, parse_dates=["origin", "target"])
        kind, name = base_file.name.replace(".csv.gz", "").split("__")
        for aug_file in sorted(aug_dir.glob(f"{kind}__{name}+*.csv.gz")):
            fset = "+" + aug_file.name.replace(".csv.gz", "").split("+", 1)[1]
            aug = pd.read_csv(aug_file, parse_dates=["origin", "target"])
            both = pd.concat([base.assign(model="base"), aug.assign(model="aug")])
            resid = E.common_rows(E.residual_frame(both, panel))
            by_k = E.rmse_by(resid, "k")
            for k in by_k.columns:
                out.append(dict(model=f"{kind}:{name}", feature_set=fset, k=int(k),
                                base_rmse=by_k.loc["base", k], aug_rmse=by_k.loc["aug", k]))
    pd.DataFrame(out).to_csv(OUT / "feature_aug_by_horizon.csv", index=False, float_format="%.4f")
    print("wrote", ", ".join(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
