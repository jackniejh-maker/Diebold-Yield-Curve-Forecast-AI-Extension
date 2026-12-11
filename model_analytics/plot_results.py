"""Build figures from the CSVs written by feature_analysis.py.

Run from the repository root after feature_analysis.py:
    python -B -m model_analytics.plot_results
    python -B -m model_analytics.plot_results --theme light --format pdf

Reads  model_analytics/results/*.csv   Writes  model_analytics/results/figures/
Every figure is built only if its input CSVs exist, so you can run this after any
subset of feature_analysis tasks. Extra dependency: matplotlib.

FIGURES (one set per result tag, e.g. beta, yield, yield_pca3)
  shap_<tag>             mean |SHAP| share by feature (coloured by group) and by group
  shap_targets_<tag>     feature share of |SHAP| within each target (which target uses what)
  ablation_<tag>[_groups]  walk-forward RMSE along the elimination path, plus drop-one deltas
  pca_<model>            curve-block variance by component, and raw vs. N-PC RMSE
  groups_compare         group importance across tags (needs 2+ tags with group results)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"

# Palette follows the Streamlit dashboard.
BLUE, GREEN, PERI, RED, GREY, AMBER = "#60a5fa", "#34d399", "#a89cf7", "#f87171", "#94a3b8", "#fbbf24"
GROUP_COLORS = {"horizon": GREY, "curve": BLUE, "policy": GREEN, "macro": AMBER, "sentiment": PERI}
GROUP_ORDER = list(GROUP_COLORS)
TAG_COLORS = [BLUE, GREEN, PERI, AMBER, RED]
THEMES = {
    "dark": dict(bg="#0b1220", panel="#111a2e", text="#f1f5f9", grid="#22314f", muted="#94a3b8"),
    "light": dict(bg="#ffffff", panel="#f8fafc", text="#0f172a", grid="#e2e8f0", muted="#64748b"),
}
THEME = THEMES["dark"]
OUT_FORMAT = "png"
SAVED = []


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def apply_theme(name):
    global THEME
    THEME = THEMES[name]
    plt.rcParams.update({
        "figure.facecolor": THEME["bg"], "axes.facecolor": THEME["panel"],
        "savefig.facecolor": THEME["bg"], "axes.edgecolor": THEME["grid"],
        "axes.labelcolor": THEME["text"], "text.color": THEME["text"],
        "xtick.color": THEME["muted"], "ytick.color": THEME["muted"],
        "grid.color": THEME["grid"], "axes.grid": True, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.facecolor": THEME["panel"], "legend.edgecolor": THEME["grid"],
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.{OUT_FORMAT}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    SAVED.append(path)
    print(f"  saved {path.relative_to(HERE.parent)}")


def read(path):
    return pd.read_csv(path)


def tags_for(prefix):
    return [p.stem[len(prefix) + 1:] for p in sorted(RESULTS.glob(f"{prefix}_*.csv"))]


def pretty(tag):
    return tag.replace("_", " ")


def group_of(feature):
    """Same grouping rules as feature_analysis.feature_groups."""
    if feature == "k":
        return "horizon"
    if feature.endswith("_origin") or feature.startswith("curve_pc"):
        return "curve"
    if feature.startswith("fed_funds"):
        return "policy"
    if feature in ("inflation", "unemployment_rate", "unemployment_chg"):
        return "macro"
    if feature == "sentiment_score":
        return "sentiment"
    return "other"


def short_target(t):
    return t.replace("error_yield_", "").replace("error_beta", "β")


def label_bars(ax, bars, fmt, pad_frac=0.01):
    """Write each value just past the end of its horizontal bar."""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for bar in bars:
        w = bar.get_width()
        ax.text(w + (pad_frac * span if w >= 0 else -pad_frac * span),
                bar.get_y() + bar.get_height() / 2, fmt.format(w),
                va="center", ha="left" if w >= 0 else "right", fontsize=8, color=THEME["muted"])


# --------------------------------------------------------------------------- #
# SHAP figures
# --------------------------------------------------------------------------- #
def fig_shap(tag):
    feats = read(RESULTS / f"shap_importance_{tag}.csv").sort_values("share_pct")
    groups_path = RESULTS / f"shap_groups_{tag}.csv"
    groups = read(groups_path).sort_values("share_pct") if groups_path.exists() else None

    ncols = 2 if groups is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13 if groups is not None else 8, 0.34 * len(feats) + 2.2),
                             gridspec_kw={"width_ratios": [3, 2]} if groups is not None else None)
    axes = np.atleast_1d(axes)

    colors = [GROUP_COLORS.get(group_of(f), GREY) for f in feats["feature"]]
    bars = axes[0].barh(feats["feature"], feats["share_pct"], color=colors)
    axes[0].set_xlim(0, feats["share_pct"].max() * 1.15)
    label_bars(axes[0], bars, "{:.1f}%")
    axes[0].set_xlabel("Share of total mean |SHAP| (%)")
    axes[0].set_title("By feature")
    axes[0].grid(axis="y", visible=False)
    present = [g for g in GROUP_ORDER if g in {group_of(f) for f in feats["feature"]}]
    axes[0].legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in present],
                   loc="lower right", fontsize=8)

    if groups is not None:
        bars = axes[1].barh(groups["group"], groups["share_pct"],
                            color=[GROUP_COLORS.get(g, GREY) for g in groups["group"]])
        axes[1].set_xlim(0, groups["share_pct"].max() * 1.15)
        label_bars(axes[1], bars, "{:.1f}%")
        axes[1].set_xlabel("Share of total group |SHAP| (%)")
        axes[1].set_title("By group (values summed within group first)")
        axes[1].grid(axis="y", visible=False)

    fig.suptitle(f"SHAP importance · {pretty(tag)}  (in-sample; pooled yield bps)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, f"shap_{tag}")


def fig_shap_targets(tag):
    df = read(RESULTS / f"shap_importance_{tag}.csv").set_index("feature")
    native = [c for c in df.columns if c not in ("mean_abs_shap_bps", "share_pct")]
    if not native:
        return
    share = 100 * df[native] / df[native].sum()
    share = share.loc[df["mean_abs_shap_bps"].sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(native), 0.38 * len(share) + 1.8))
    ax.grid(False)
    image = ax.imshow(share.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(native)), [short_target(c) for c in native])
    ax.set_yticks(range(len(share)), share.index)
    cutoff = 0.6 * share.to_numpy().max()
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="black" if v > cutoff else "white")
    ax.set_xlabel("Target (maturity in months, or beta)")
    ax.set_title(f"Where each target gets its signal · {pretty(tag)}")
    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label("% of that target's |SHAP|")
    cbar.outline.set_edgecolor(THEME["grid"])
    fig.tight_layout()
    save(fig, f"shap_targets_{tag}")


# --------------------------------------------------------------------------- #
# Ablation figure
# --------------------------------------------------------------------------- #
def fig_ablation(stem, tolerance):
    """stem is e.g. 'yield' or 'yield_groups' (the CSV suffix after the prefix)."""
    path = read(RESULTS / f"ablation_path_{stem}.csv")
    drop_file = RESULTS / f"drop_one_{stem}.csv"
    drop = read(drop_file) if drop_file.exists() else None
    unit = "group" if stem.endswith("_groups") else "feature"
    tag = stem[:-7] if stem.endswith("_groups") else stem

    best = path["rmse_bps"].min()
    chosen = path[path["rmse_bps"] <= best * (1 + tolerance)].sort_values(["n_units", "rmse_bps"]).iloc[0]
    full_rmse = path["rmse_bps"].iloc[0]
    zero_rmse = full_rmse / (1 - path["skill"].iloc[0])  # RMSE of "no correction"

    ncols = 2 if drop is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(14.5 if drop is not None else 9, 5.4),
                             gridspec_kw={"width_ratios": [3, 2]} if drop is not None else None)
    axes = np.atleast_1d(axes)

    ax = axes[0]
    x = path["step"].to_numpy()
    ax.axhline(zero_rmse, color=GREY, ls="--", lw=1.2)
    ax.text(x[-1], zero_rmse, " no correction", color=GREY, va="bottom", ha="right", fontsize=8)
    ax.axhline(full_rmse, color=BLUE, ls=":", lw=1.2)
    ax.text(x[-1], full_rmse, " all inputs", color=BLUE, va="bottom", ha="right", fontsize=8)
    ax.plot(x, path["rmse_bps"], "-o", color=GREEN, lw=2, ms=5)
    ax.scatter([chosen["step"]], [chosen["rmse_bps"]], s=260, facecolors="none",
               edgecolors=AMBER, linewidths=2, zorder=5)
    ax.annotate(f"smallest set within {tolerance:.1%}\nof best ({int(chosen['n_units'])} {unit}s)",
                (chosen["step"], chosen["rmse_bps"]), xytext=(12, 22), textcoords="offset points",
                color=AMBER, fontsize=8, arrowprops=dict(arrowstyle="-", color=AMBER))
    ticks = ["all"] + [f"−{r}" for r in path["removed"].iloc[1:]]
    ax.set_xticks(x, ticks, rotation=45, ha="right")
    ax.set_ylabel("Walk-forward RMSE (bps of yield)")
    ax.set_xlabel(f"Cumulative removal (each step drops the {unit} that hurts least)")
    ax.set_title("Elimination path")

    if drop is not None:
        ax = axes[1]
        label_col = drop.columns[0]
        d = drop.sort_values("delta_rmse_bps")
        colors = [GREEN if v > 0 else RED for v in d["delta_rmse_bps"]]
        bars = ax.barh(d[label_col], d["delta_rmse_bps"], color=colors)
        lim = max(abs(d["delta_rmse_bps"]).max(), 1e-9) * 1.35
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=THEME["muted"], lw=1)
        span = 2 * lim
        for bar, t in zip(bars, d["t_stat"]):
            w = bar.get_width()
            txt = f"{w:+.2f}" + (f"  t={t:.1f}" if np.isfinite(t) else "")
            ax.text(w + (0.01 * span if w >= 0 else -0.01 * span), bar.get_y() + bar.get_height() / 2,
                    txt, va="center", ha="left" if w >= 0 else "right", fontsize=8, color=THEME["muted"])
        ax.set_xlabel("RMSE change when removed from the full set (bps)\n"
                      "green = removal hurts (it helps) · red = removal improves")
        ax.set_title("Drop-one importance")
        ax.grid(axis="y", visible=False)

    fig.suptitle(f"Out-of-sample feature value · {pretty(tag)} ({unit}s)  |  |t| < 2 is within noise "
                 "(t is optimistic: horizons overlap)", fontweight="bold", y=1.02, fontsize=11)
    fig.tight_layout()
    save(fig, f"ablation_{stem}")


# --------------------------------------------------------------------------- #
# PCA figure
# --------------------------------------------------------------------------- #
def fig_pca(name):
    explained = read(RESULTS / f"pca_explained_{name}.csv")
    comp_file = RESULTS / f"pca_comparison_{name}.csv"
    comp = read(comp_file) if comp_file.exists() else None

    ncols = 2 if comp is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13 if comp is not None else 7, 4.8))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    pct = explained["explained_pct"].clip(lower=1e-4)
    ax.bar(range(len(pct)), pct, color=BLUE)
    ax.set_yscale("log")
    ax.set_xticks(range(len(pct)), [f"{c}\n{cum:.2f}%" for c, cum in
                                    zip(explained["component"], explained["cumulative_pct"])])
    for i, v in enumerate(pct):
        ax.text(i, v * 1.2, f"{v:.2f}%" if v >= 0.01 else "<0.01%", ha="center", fontsize=8, color=THEME["muted"])
    ax.set_ylabel("Variance explained (%, log scale)")
    ax.set_xlabel("Component (cumulative % below)")
    ax.set_title("Curve block: variance by component")

    if comp is not None:
        ax = axes[1]
        x = np.arange(len(comp))
        ax.plot(x, comp["rmse_bps"], "-o", color=GREEN, lw=2, ms=7)
        raw = comp["rmse_bps"].iloc[0]
        ax.axhline(raw, color=BLUE, ls=":", lw=1.2)
        for xi, r, t in zip(x, comp["rmse_bps"], comp["t_vs_raw"]):
            if np.isfinite(t):
                ax.annotate(f"t={t:.1f}", (xi, r), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8, color=THEME["muted"])
        ax.set_xticks(x, comp["curve_inputs"])
        pad = max(comp["rmse_bps"].max() - comp["rmse_bps"].min(), 0.02 * raw)
        ax.set_ylim(comp["rmse_bps"].min() - 0.5 * pad, comp["rmse_bps"].max() + 0.8 * pad)
        ax.set_ylabel("Walk-forward RMSE (bps)  [axis truncated]")
        ax.set_xlabel("Curve inputs to the model")
        ax.set_title("Raw curve inputs vs. first N PCs")
        ax.text(0.98, 0.04, "dotted = raw inputs · t = paired test vs raw", transform=ax.transAxes,
                ha="right", fontsize=8, color=THEME["muted"])

    fig.suptitle(f"Curve-block PCA · {name} model", fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, f"pca_{name}")


# --------------------------------------------------------------------------- #
# Cross-tag comparison
# --------------------------------------------------------------------------- #
def fig_groups_compare():
    shap = {t: read(RESULTS / f"shap_groups_{t}.csv").set_index("group") for t in tags_for("shap_groups")}
    drop = {}
    for p in sorted(RESULTS.glob("drop_one_*_groups.csv")):
        drop[p.stem[len("drop_one_"):-len("_groups")]] = read(p).set_index("group")
    panels = [(shap, "share_pct", "SHAP share by group (%)", "In-sample use"),
              (drop, "delta_rmse_bps", "RMSE change when group removed (bps)", "Out-of-sample value")]
    panels = [p for p in panels if len(p[0]) >= 1]
    if sum(len(p[0]) for p in panels) < 2:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 4.8))
    axes = np.atleast_1d(axes)
    for ax, (frames, column, ylabel, title) in zip(axes, panels):
        groups = [g for g in GROUP_ORDER if any(g in f.index for f in frames.values())]
        width = 0.8 / len(frames)
        for i, (tag, frame) in enumerate(frames.items()):
            vals = [frame[column].get(g, np.nan) for g in groups]
            ax.bar(np.arange(len(groups)) + i * width - 0.4 + width / 2, vals, width,
                   label=pretty(tag), color=TAG_COLORS[i % len(TAG_COLORS)])
        ax.set_xticks(range(len(groups)), groups)
        ax.axhline(0, color=THEME["muted"], lw=1)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8)
    fig.suptitle("Feature groups across models", fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "groups_compare")


def main():
    global RESULTS, FIGURES, OUT_FORMAT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    parser.add_argument("--theme", choices=list(THEMES), default="dark")
    parser.add_argument("--format", dest="fmt", choices=["png", "pdf", "svg"], default="png")
    parser.add_argument("--tolerance", type=float, default=0.005,
                        help="Must match the --tolerance used in feature_analysis (marks the chosen set).")
    args = parser.parse_args()

    RESULTS, FIGURES, OUT_FORMAT = args.results_dir, args.output_dir, args.fmt
    apply_theme(args.theme)
    if not RESULTS.exists():
        raise SystemExit(f"No results folder at {RESULTS}. Run feature_analysis.py first.")

    print("SHAP figures")
    for tag in tags_for("shap_importance"):
        fig_shap(tag)
        fig_shap_targets(tag)
    print("Ablation figures")
    for stem in tags_for("ablation_path"):
        fig_ablation(stem, args.tolerance)
    print("PCA figures")
    for name in tags_for("pca_explained"):
        fig_pca(name)
    print("Cross-model comparison")
    fig_groups_compare()

    if not SAVED:
        raise SystemExit(f"No result CSVs found in {RESULTS}. Run feature_analysis.py first.")
    print(f"\nSaved {len(SAVED)} figures to {FIGURES}")


if __name__ == "__main__":
    main()
