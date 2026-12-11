"""Build the README summary table and figures from the committed backtest results.

Reads only files already written by backtest_baseline.py and the ML correction
pipeline (backtesting/results/<scenario>/...). Nothing is re-estimated here.

Outputs:
    backtesting/figures/*.png
    backtesting/results/readme_summary.csv

Run from the repo root:
    python backtesting/make_readme_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")

MATURITIES = ["3", "6", "12", "24", "36", "60", "84", "120"]
MAT_LABELS = ["3m", "6m", "1y", "2y", "3y", "5y", "7y", "10y"]

# Ordered chronologically; label = what the README calls it
SCENARIOS = {
    "financial_crisis_2008": "2008 financial crisis",
    "economic_recovery_2014": "2014 recovery",
    "low_volatility_2017": "2017 low volatility",
    "normal_policy_adjust_2019": "2019 policy pivot",
    "covid_2020": "2020 COVID shock",
    "rate_hikes_2022": "2022 rate hikes",
    "holdout_2025": "2025 holdout",
}

# Reference categorical palette (first three slots validate all-pairs); random walk is a neutral benchmark
COLORS = {
    "actual": "#191919",
    "random_walk": "#9c9c9c",
    "diebold_li": "#257de0",
    "xgb_beta": "#f47230",
    "xgb_yield": "#00b894",
}
NAMES = {
    "random_walk": "Random walk",
    "diebold_li": "Diebold-Li baseline",
    "xgb_beta": "Diebold-Li + XGBoost (beta-error)",
    "xgb_yield": "Diebold-Li + XGBoost (yield-error)",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _read_wide(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = df.columns.map(str)
    return df[MATURITIES]


def _read_corrected(path):
    df = pd.read_csv(path, parse_dates=["target"])
    df.columns = df.columns.map(str)
    return {cfg: g.set_index("target")[MATURITIES] for cfg, g in df.groupby("config_id")}


def rmse_bps(pred, actual):
    if not pred.index.equals(actual.index):
        raise ValueError("forecast dates do not match actual dates")
    err = (pred - actual) * 100.0
    return np.sqrt((err ** 2).mean(axis=0))  # per maturity


def load_scenario(key):
    folder = os.path.join(RESULTS_DIR, key)
    actual = _read_wide(os.path.join(folder, "baseline_actual_yields.csv"))
    out = {
        "actual": actual,
        "random_walk": _read_wide(os.path.join(folder, "baseline_benchmark_yields.csv")),
        "diebold_li": _read_wide(os.path.join(folder, "baseline_predicted_yields.csv")),
        "xgb_beta": _read_corrected(os.path.join(folder, "ml", "corrected", "corrected_yields.csv")),
        "xgb_yield": _read_corrected(os.path.join(folder, "ml_yield", "corrected", "final_yield_curves.csv")),
    }
    return out


def scenario_metrics(data):
    """Per-maturity RMSE (bps) for each model; XGBoost returns mean/min/max across configs."""
    actual = data["actual"]
    rows = {}
    for m in ("random_walk", "diebold_li"):
        rows[m] = rmse_bps(data[m], actual)
    for m in ("xgb_beta", "xgb_yield"):
        per_cfg = pd.DataFrame({cfg: rmse_bps(p, actual) for cfg, p in data[m].items()})
        rows[m] = per_cfg.mean(axis=1)
        rows[m + "_cfg"] = per_cfg
    return rows


def ensemble_mean(cfg_dict):
    return sum(cfg_dict.values()) / len(cfg_dict)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    data = {k: load_scenario(k) for k in SCENARIOS}
    metrics = {k: scenario_metrics(d) for k, d in data.items()}

    # ---------- summary table ----------
    records = []
    for k, label in SCENARIOS.items():
        m = metrics[k]
        rec = {"scenario": k, "label": label,
               "origin": data[k]["actual"].index[0] - pd.offsets.MonthEnd(1)}
        for model in ("random_walk", "diebold_li", "xgb_beta", "xgb_yield"):
            rec[f"{model}_avg_rmse_bps"] = m[model].mean()
        for model in ("xgb_beta", "xgb_yield"):
            cfg_avg = m[model + "_cfg"].mean(axis=0)
            rec[f"{model}_best_cfg_rmse_bps"] = cfg_avg.min()
            rec[f"{model}_worst_cfg_rmse_bps"] = cfg_avg.max()
            rec[f"{model}_vs_dl_pct"] = 100 * (1 - rec[f"{model}_avg_rmse_bps"] / rec["diebold_li_avg_rmse_bps"])
            rec[f"{model}_maturities_beating_dl"] = int((m[model] < m["diebold_li"]).sum())
        rec["dl_vs_rw_pct"] = 100 * (1 - rec["diebold_li_avg_rmse_bps"] / rec["random_walk_avg_rmse_bps"])
        rec["xgb_beta_vs_rw_pct"] = 100 * (1 - rec["xgb_beta_avg_rmse_bps"] / rec["random_walk_avg_rmse_bps"])
        records.append(rec)
    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(RESULTS_DIR, "readme_summary.csv"), index=False)
    print(summary.round(1).to_string(index=False))

    # Per-maturity table for the README (beta-error, config average)
    per_mat = []
    for k, label in SCENARIOS.items():
        m = metrics[k]
        for model in ("random_walk", "diebold_li", "xgb_beta", "xgb_yield"):
            per_mat.append([label, NAMES[model]] + list(m[model].round(0).astype(int)))
    pd.DataFrame(per_mat, columns=["scenario", "model"] + MAT_LABELS).to_csv(
        os.path.join(RESULTS_DIR, "readme_rmse_by_maturity.csv"), index=False)

    # ---------- Figure 1: average RMSE by scenario ----------
    models = ["random_walk", "diebold_li", "xgb_beta", "xgb_yield"]
    x = np.arange(len(SCENARIOS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, model in enumerate(models):
        vals = summary[f"{model}_avg_rmse_bps"].values
        pos = x + (i - 1.5) * w
        ax.bar(pos, vals, w * 0.9, color=COLORS[model], label=NAMES[model], zorder=2)
        if model.startswith("xgb"):
            lo = vals - summary[f"{model}_best_cfg_rmse_bps"].values
            hi = summary[f"{model}_worst_cfg_rmse_bps"].values - vals
            ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor="#444444", elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIOS[k] for k in SCENARIOS], rotation=0, fontsize=9)
    ax.set_ylabel("RMSE, bps (average over 8 maturities)")
    ax.set_title("12-month-ahead forecast error by backtest window", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    fig.text(0.01, -0.12, "XGBoost bars: mean of the 6 configurations (depth 2/3 x 100/150/200 trees); whiskers: best and worst configuration.",
             fontsize=8, color="#666666")
    fig.savefig(os.path.join(FIG_DIR, "rmse_by_scenario.png"))
    plt.close(fig)

    # ---------- Figure 2: RMSE by maturity, small multiples ----------
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    xm = np.arange(len(MATURITIES))
    for ax, (k, label) in zip(axes.flat, SCENARIOS.items()):
        m = metrics[k]
        cfg = m["xgb_beta_cfg"]
        ax.fill_between(xm, cfg.min(axis=1), cfg.max(axis=1), color=COLORS["xgb_beta"], alpha=0.18, lw=0)
        for model in models:
            ls = "--" if model == "random_walk" else "-"
            ax.plot(xm, m[model].values, ls, color=COLORS[model], lw=2, marker="o", ms=3.5, label=NAMES[model])
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.set_xticks(xm)
        ax.set_xticklabels(MAT_LABELS, fontsize=8)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=9)
    axes.flat[-1].text(0.5, 0.12, "Shaded band: range across the\n6 beta-error XGBoost configurations",
                       ha="center", fontsize=8, color="#666666", transform=axes.flat[-1].transAxes)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE (bps)")
    fig.suptitle("Forecast RMSE by maturity, 12-month horizon", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rmse_by_maturity.png"))
    plt.close(fig)

    # ---------- Figure 3: forecast paths for key windows ----------
    key = ["financial_crisis_2008", "low_volatility_2017", "covid_2020", "rate_hikes_2022"]
    show = [("3", "3-month yield"), ("24", "2-year yield"), ("120", "10-year yield")]
    fig, axes = plt.subplots(len(key), len(show), figsize=(12, 11), sharex="row")
    for r, k in enumerate(key):
        d = data[k]
        beta = ensemble_mean(d["xgb_beta"])
        origin = d["actual"].index[0] - pd.offsets.MonthEnd(1)
        for c, (mat, title) in enumerate(show):
            ax = axes[r, c]
            ax.plot(d["actual"].index, d["actual"][mat], color=COLORS["actual"], lw=2.2, marker="o", ms=3.5, label="Actual")
            ax.plot(d["random_walk"].index, d["random_walk"][mat], "--", color=COLORS["random_walk"], lw=2, label=NAMES["random_walk"])
            ax.plot(d["diebold_li"].index, d["diebold_li"][mat], color=COLORS["diebold_li"], lw=2, label=NAMES["diebold_li"])
            ax.plot(beta.index, beta[mat], color=COLORS["xgb_beta"], lw=2, label=NAMES["xgb_beta"] + ", config mean")
            ax.set_title(f"{SCENARIOS[k]}: {title}", loc="left", fontsize=10, fontweight="bold")
            ax.tick_params(axis="x", labelsize=8, rotation=30)
            if c == 0:
                ax.set_ylabel(f"Yield (%), origin {origin:%b %Y}", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("Forecast paths vs realized yields (12 months from each origin)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(os.path.join(FIG_DIR, "forecast_paths.png"))
    plt.close(fig)

    print(f"\nFigures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
