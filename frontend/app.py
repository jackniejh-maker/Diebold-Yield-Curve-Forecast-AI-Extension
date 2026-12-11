"""Treasury Yield Forecast Lab - Streamlit dashboard.

Run from the repo root:   python -m streamlit run frontend/app.py

Reads the backtest CSVs in backtesting/results/<scenario>/ (baseline + ML versions), the
alternative-model screening tables in other_models/alt_models/results/screening/ and the
per-window tables in frontend/data/ (rebuild those with `python frontend/build_dashboard_data.py`).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# --------------------------------------------------------------------------- #
# Configurations
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
RESULTS = next(
    (p for p in (ROOT / "backtesting" / "results",
                 ROOT.parent / "backtesting" / "results",
                 ROOT / "results") if p.exists()),
    ROOT.parent / "backtesting" / "results",
)
REPO = RESULTS.parent.parent
ALT_RES = REPO / "other_models" / "alt_models" / "results" / "screening"
DASH_DATA = Path(__file__).resolve().parent / "data"

MATS = [3, 6, 12, 24, 36, 60, 84, 120]
MAT_COLS = [str(m) for m in MATS]

# six XGBoost configurations (depth x trees, lr = 0.05)
CONFIGS = [
    "d2_n100_lr005", "d2_n150_lr005", "d2_n200_lr005",
    "d3_n100_lr005", "d3_n150_lr005", "d3_n200_lr005",
]
CFG_LABEL = {c: f"Model {i + 1}" for i, c in enumerate(CONFIGS)}


def cfg_desc(c):
    d, n = c.split("_")[0][1:], c.split("_")[1][1:]
    return f"depth {d} · {n} trees"


# method -> (sub-folder, corrected-yields file name, display name)
METHODS = {
    "beta": ("ml", "corrected_yields.csv", "Beta (β) correction"),
    "yield": ("ml_yield", "final_yield_curves.csv", "Yield correction"),
}
PERI = "#a89cf7"  # periwinkle: yield version
METHOD_COLOR = {"beta": "#34d399", "yield": PERI}
BASE_COLOR = "#60a5fa"
BENCH_COLOR = "#94a3b8"

# the seven backtest windows shown on the dashboard (chronological)
SCEN = {
    "financial_crisis_2008": dict(
        dir="financial_crisis_2008", short="2008", name="Financial Crisis", good=True,
        method="beta", config="d2_n100_lr005",
        story="Rates collapsed. The baseline expected them to stay high and over-predicted badly, "
              "and the ML correction pulled forecasts down, which was the right direction.",
    ),
    "economic_recovery_2014": dict(
        dir="economic_recovery_2014", short="2014", name="Economic Recovery", good=True,
        method="yield", config="d2_n150_lr005",
        story="The 10-year fell while short rates stayed near zero, so the baseline over-predicted. "
              "Correcting each maturity's yield directly handled the different short/long moves.",
    ),
    "low_volatility_2017": dict(
        dir="low_volatility_2017", short="2017", name="Low Volatility", good=False,
        method="both", config="d2_n100_lr005",
        story="The Fed hiked while the baseline was already slightly too low, and the ML pushed "
              "forecasts lower still. Neither version learned from the hikes; compare both vs actual.",
    ),
    "normal_policy_adjust_2019": dict(
        dir="normal_policy_adjust_2019", short="2019", name="Policy Pivot", good=False,
        method="beta", config="d3_n200_lr005",
        story="The Fed stopped hiking and cut three times in 2019. The baseline was the best forecast here; "
              "both corrections erased its advantage at the short end.",
    ),
    "covid_2020": dict(
        dir="covid_2020", short="2020", name="COVID-19", good=True,
        method="beta", config="d2_n100_lr005",
        story="The Fed cut to zero in March 2020 and the baseline over-predicted. "
              "The ML correction moved forecasts down at all 8 maturities, but it pushes the 3-month "
              "yield to about −1%: the models ignore the zero lower bound.",
    ),
    "rate_hikes_2022": dict(
        dir="rate_hikes_2022", short="2022", name="Rate Hikes", good=False,
        method="both", config="d3_n200_lr005",
        story="No model anticipated the 2022 hiking cycle: every forecast misses by 150–300 bps. "
              "The correction cannot learn a hiking pace that has no precedent in its training data.",
    ),
    "holdout_2025": dict(
        dir="holdout_2025", short="2025", name="Holdout", good=False,
        method="beta", config="d3_n200_lr005",
        story="The one untouched test. No model beats the no-change random walk here, and the "
              "XGBoost corrections are slightly worse than the Diebold-Li baseline.",
    ),
}
# windows whose origin is inside the alternative-model screening range (2008-01 to 2020-12);
# 2022 and 2025 are in the alternative models' holdout and are not scored for them
ALT_WINDOWS = ["financial_crisis_2008", "economic_recovery_2014", "low_volatility_2017",
               "normal_policy_adjust_2019", "covid_2020"]

# --------------------------------------------------------------------------- #
# Alternative error-correction models: display names and colours
# --------------------------------------------------------------------------- #
ALT_NAMES = {
    "var_direct": "VAR on error lags (Ridge)", "ar_direct": "AR on error lags",
    "arma11_iterated": "ARMA(1,1) iterated", "var_iterated": "VAR iterated", "varx_direct": "VARX direct",
    "xgb_lags": "XGBoost + error lags", "extra_trees": "Extra Trees", "random_forest": "Random Forest",
    "svr_rbf": "SVR (RBF)", "svr_linear": "SVR (linear)", "mlp": "MLP", "gam": "GAM", "gam_shrunk": "GAM (shrunk)",
    "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "elastic_net": "Elastic Net",
    "multitask_elastic_net": "MultiTask Elastic Net", "ridge_kint": "Ridge × horizon",
    "elastic_net_kint": "Elastic Net × horizon", "horizon_mean": "Horizon-mean intercept",
    "no_correction": "No correction (Diebold-Li)", "bayes_pooled": "Bayesian pooled (PyMC)",
    "reduced_rank_ridge": "Reduced-rank Ridge", "combo_eq_families": "Equal-weight family combo",
    "combo_eq_ridge_xgb": "Combo: Ridge + XGB", "combo_eq_beta_direct_xgb": "Combo: beta + direct XGB",
    "combo_shrunk_yield_xgb": "Combo: shrunk direct XGB", "combo_est_ridge_xgb": "Combo (est.): Ridge + XGB",
    "combo_est_beta_direct_xgb": "Combo (est.): beta + direct XGB",
    "diebold_li": "Diebold-Li baseline", "random_walk": "Random walk",
}


def alt_name(label: str) -> str:
    """'yield:var_direct' -> 'VAR on error lags (Ridge) · yield'."""
    if ":" not in label:
        return ALT_NAMES.get(label, label)
    kind, name = label.split(":", 1)
    if name.startswith("xgb_d"):
        d, n = name.split("_")[1:3]
        nice = f"XGBoost depth {d[1:]} · {n[1:]} trees"
    elif name.startswith("target_pca"):
        nice = f"Target PCA{name[10]} + {'XGBoost' if name.endswith('xgb') else 'Ridge'}"
    else:
        nice = ALT_NAMES.get(name, name.replace("_", " "))
    return nice if kind == "combo" else f"{nice} · {kind}"


FAMILY_COLOR = {"time-series": "#3b82f6", "tree/kernel/nn": "#f59e0b", "combination": "#34d399",
                "cross-sectional": "#f472b6", "xgboost": "#a89cf7", "gam": "#22d3ee", "linear": "#fb7185",
                "benchmark": "#94a3b8", "other": "#94a3b8"}
ALT_REF = "yield:xgb_d2_n100"
# models offered as an overlay on the backtest tab (best of each family + references)
ALT_OVERLAY = ["yield:var_direct", "yield:ar_direct", "beta:xgb_lags", "yield:extra_trees",
               "yield:random_forest", "beta:random_forest", "yield:target_pca1_xgb", "yield:gam_shrunk",
               "yield:arma11_iterated", "yield:ridge", "beta:ridge"]
ALT_COLOR = "#f59e0b"
SCEN_ORDER = list(SCEN)
# short button labels (seven windows share two rows of buttons)
BTN_NAME = {"financial_crisis_2008": "Crisis", "economic_recovery_2014": "Recovery",
            "low_volatility_2017": "Low Vol", "normal_policy_adjust_2019": "Pivot", "covid_2020": "COVID",
            "rate_hikes_2022": "Hikes", "holdout_2025": "Holdout"}

# --------------------------------------------------------------------------- #
# Page + CSS
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="AI-Enhanced Treasury Yield Forecasting Model", layout="wide")

st.markdown(
    """
<style>
.stApp { background: radial-gradient(1200px 600px at 20% -10%, #14213d 0%, #0b1220 55%, #070c17 100%); color:#f1f5f9; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }
h1,h2,h3,h4,p,span,label,div { color:#f1f5f9; }

/* cards */
[class*="st-key-card"] {
  background: rgba(15,26,46,.85); border:1px solid #22314f; border-radius:14px; padding:14px 16px;
}
.sec-title { font-size:1.05rem; font-weight:600; margin:0 0 10px 0; padding-left:10px; border-left:4px solid #3b82f6; }
.sec-title.green { border-left-color:#34d399; } .sec-title.peri { border-left-color:#a89cf7; }
.sec-title small { color:#94a3b8; font-weight:400; }
.app-title { font-size:2.0rem; font-weight:700; line-height:1.1; margin:0; }
.app-sub { color:#94a3b8; margin:2px 0 10px 0; }

/* buttons */
[data-testid="stElementContainer"][class*="st-key-scn_"], [data-testid="stElementContainer"][class*="st-key-cfg_"] { width:100% !important; }
div.stButton { width:100% !important; }
div.stButton > button { width:100% !important; border-radius:10px; padding:.55rem .4rem; font-weight:500; }
button[data-testid="stBaseButton-secondary"] { background:#0f1a2e; border:1px solid #22314f; color:#f1f5f9; }
button[data-testid="stBaseButton-secondary"]:hover { border-color:#3b82f6; color:#fff; }
button[data-testid="stBaseButton-primary"] { background:#1e3a8a; border:1px solid #60a5fa; color:#fff; box-shadow:0 0 0 1px rgba(96,165,250,.25); }
.cfg-cap { text-align:center; color:#94a3b8; font-size:.72rem; margin-top:-6px; }

/* metrics */
.metric { background:#0c1628; border:1px solid #22314f; border-radius:12px; padding:12px 14px; margin-bottom:16px; }
.m-label { color:#94a3b8; font-size:.85rem; } .m-value { font-size:1.9rem; font-weight:700; }
.m-sub { color:#94a3b8; font-size:.78rem; }

/* tables */
table.kv { width:100%; border-collapse:collapse; font-size:.92rem; }
table.kv td, table.kv th { padding:7px 6px; border-bottom:1px solid #22314f; text-align:left; }
table.kv th { color:#94a3b8; font-weight:500; font-size:.8rem; }
table.kv td.v { text-align:right; }
.good { color:#34d399 !important; } .bad { color:#f87171 !important; }
.pill { display:inline-block; padding:2px 10px; border-radius:99px; font-size:.78rem; border:1px solid; }
.pill.good { border-color:#34d399; background:rgba(52,211,153,.12); }
.pill.bad { border-color:#f87171; background:rgba(248,113,113,.12); }

/* plotly toolbar: bottom-right of the curve and bar charts */
.st-key-curve .modebar-container, .st-key-bars .modebar-container { height:100% !important; }
.st-key-curve .modebar, .st-key-bars .modebar { top:auto !important; bottom:4px !important; right:8px !important; }
/* toolbar hover labels open upward so the card edge does not cover them */
.st-key-curve .modebar-btn::after, .st-key-bars .modebar-btn::after { top:auto !important; bottom:calc(100% + 6px) !important; }
.st-key-curve .modebar-btn::before, .st-key-bars .modebar-btn::before {
  top:auto !important; bottom:calc(100% - 6px) !important;
  border-bottom-color:transparent !important; border-top-color:#69738a !important; }

/* tabs */
button[data-baseweb="tab"] { font-size:1rem; }
</style>
""",
    unsafe_allow_html=True,
)

if not RESULTS.exists():
    st.error(f"Could not find backtest results. Expected: {ROOT / 'backtesting' / 'results'}. "
             "Put app.py in the repo root (next to the backtesting/ folder).")
    st.stop()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_scenario(key: str) -> dict:
    d = RESULTS / SCEN[key]["dir"]

    def wide(name):
        df = pd.read_csv(d / name, index_col=0)
        df.columns = [int(c) for c in df.columns]
        df.index = df.index.astype(str)
        return df

    out = {
        "actual": wide("baseline_actual_yields.csv"),
        "baseline": wide("baseline_predicted_yields.csv"),
        "bench": wide("baseline_benchmark_yields.csv"),
    }
    for m, (sub, fname, _) in METHODS.items():
        cor = pd.read_csv(d / sub / "corrected" / fname)
        for c in ("origin", "target"):
            cor[c] = cor[c].astype(str)
        out[m] = {"cor": cor, "params": pd.read_csv(d / sub / "parameters.csv")}
    return out


def forecast(sc: str, method: str, cfg: str) -> pd.DataFrame:
    cor = load_scenario(sc)[method]["cor"]
    x = cor[cor.config_id == cfg].sort_values("k").set_index("target")[MAT_COLS].astype(float)
    x.columns = MATS
    return x.reindex(load_scenario(sc)["actual"].index)


def rmse_bps(pred, act):
    return float(np.sqrt((((pred.values - act.values) * 100) ** 2).mean()))


def rmse_by_mat(pred, act):
    return np.sqrt((((pred - act) * 100) ** 2).mean())


@st.cache_data(show_spinner=False)
def load_csv(path: str, **kw) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() else None


def alt_forecast(sc: str, model: str) -> pd.DataFrame | None:
    """Corrected yield path of an alternative model on a backtest window (frontend/data)."""
    f = load_csv(str(DASH_DATA / "alt_window_forecasts.csv"))
    if f is None:
        return None
    x = f[(f.scenario == sc) & (f.model == model)].sort_values("k")
    if len(x) != 12:
        return None
    x = x.set_index(x["target"].astype(str))[MAT_COLS].astype(float)
    x.columns = MATS
    return x.reindex(load_scenario(sc)["actual"].index)


def config_scores(sc, method):
    d = load_scenario(sc)
    rb = rmse_bps(d["baseline"], d["actual"])
    rows = []
    for cfg in CONFIGS:
        r = rmse_bps(forecast(sc, method, cfg), d["actual"])
        rows.append(dict(config=cfg, rmse=r, base=rb, imp=100 * (1 - r / rb)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def pick_scenario(k):
    st.session_state.scenario = k
    st.session_state.method = SCEN[k]["method"]
    st.session_state.config = SCEN[k]["config"]


def pick_config(c):
    st.session_state.config = c

if "scenario" not in st.session_state:
    pick_scenario(SCEN_ORDER[0])

sc = st.session_state.scenario
cfg = st.session_state.config
info = SCEN[sc]


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
FONT = dict(color="#f1f5f9", family="Inter, system-ui, sans-serif")
GRID = "rgba(255,255,255,0.14)"
# colour of the "actual yields" plane (opaque, sits well beside the Viridis surfaces)
ACTUAL_COLOR = "#cbd5e1"
# toolbar for 2D charts: keep zoom in / zoom out / reset axes / fullscreen
BAR_CFG = {"displaylogo": False,
           "modeBarButtonsToRemove": ["zoom2d", "pan2d", "autoScale2d", "toImage"]}
# toolbar for 3D surfaces: keep turntable rotation, drop orbital rotation, pan, "download as png"
# and "reset camera to last save"
SURF_CFG = {"displaylogo": False, "modeBarButtonsToRemove": [
    "orbitRotation", "pan3d", "toImage", "resetCameraLastSave3d"]}


def surface_fig(df, zmin, zmax, actual=None, fit=1.0):
    dates = list(df.index)
    tick_i = sorted(set([0, 3, 6, 9, len(dates) - 1]))
    x, y = list(range(len(MATS))), list(range(len(dates)))
    fig = go.Figure(go.Surface(
        x=x, y=y, z=df.values, colorscale="Viridis", cmin=zmin, cmax=zmax,
        colorbar=dict(title=dict(text="Yield (%)", font=dict(color="#f1f5f9")), thickness=12, len=0.75,
                      tickfont=dict(color="#f1f5f9")),
        hovertemplate="Maturity idx %{x}<br>Date idx %{y}<br>Yield %{z:.2f}%<extra></extra>",
        lighting=dict(ambient=0.7, diffuse=0.6),
    ))
    if actual is not None:  # actual yields as a solid plane
        fig.add_trace(go.Surface(
            x=x, y=y, z=actual.values, colorscale=[[0, ACTUAL_COLOR], [1, ACTUAL_COLOR]], showscale=False,
            opacity=1.0, hoverinfo="skip", name="Actual",
            lighting=dict(ambient=0.75, diffuse=0.55, specular=0.05)))
    ax = dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)", color="#f1f5f9", showbackground=False,
              zerolinecolor=GRID)
    fig.update_layout(
        height=430, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", font=FONT,
        scene=dict(
            xaxis=dict(ax, title="Maturity (months)", tickvals=x, ticktext=[str(m) for m in MATS]),
            yaxis=dict(ax, title="Date", tickvals=tick_i, ticktext=[dates[i][:7] for i in tick_i]),
            zaxis=dict(ax, title="Yield (%)", range=[zmin, zmax]),
            camera=dict(eye=dict(x=1.95 * fit, y=-1.85 * fit, z=1.05 * fit)),
            aspectmode="manual", aspectratio=dict(x=1.2, y=1.1, z=0.85),
        ),
    )
    return fig


def base_layout(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=FONT,
        margin=dict(l=10, r=10, t=10, b=10), dragmode=False,
        legend=dict(bgcolor="rgba(15,26,46,.8)", bordercolor="#22314f", borderwidth=1),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color="#f1f5f9")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color="#f1f5f9")
    return fig


def metric_card(label, value, sub="", cls=""):
    return (f'<div class="metric"><div class="m-label">{label}</div>'
            f'<div class="m-value {cls}">{value}</div><div class="m-sub">{sub}</div></div>')


def imp_html(imp):
    cls = "good" if imp >= 0 else "bad"
    arrow = "▼" if imp >= 0 else "▲"
    return cls, f"{arrow} {abs(imp):.1f}%"


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown('<p class="app-title">AI-Enhanced Treasury Yield Forecasting Model</p>'
            '<p class="app-sub">Diebold–Li + AI sentiment · Backtesting &amp; model comparison</p>',
            unsafe_allow_html=True)

tab_about, tab_sum, tab_bt, tab_cmp, tab_alt, tab_feat = st.tabs(
    ["About", "Backtest Summary", "Backtesting Results", "Model Comparison", "Alternative Models",
     "Feature Tests"])

# =========================================================================== #
# TAB 1 - Backtesting results
# =========================================================================== #
with tab_bt:
    left, right = st.columns([4, 5], gap="medium")

    # ---- 1. scenario buttons
    with left:
        with st.container(key="card_scn"):
            st.markdown('<div class="sec-title">1. Select Historical Scenario '
                        '<small>(Backtesting)</small></div>', unsafe_allow_html=True)
            grid = st.columns(4) + st.columns(4)
            for col, k in zip(grid, SCEN_ORDER):
                s = SCEN[k]
                col.button(f"{'🟢' if s['good'] else '🔴'} {s['short']}: {BTN_NAME.get(k, s['name'])}", key=f"scn_{k}",
                           type="primary" if k == sc else "secondary", on_click=pick_scenario, args=(k,))
            st.caption("🟢 where the model worked well · 🔴 where it struggled · "
                       "2025 is the untouched holdout")

    # ---- 2. model variant buttons
    with right:
        with st.container(key="card_mdl"):
            st.markdown('<div class="sec-title">2. Select Model Variant '
                        '<small>(Compare with Baseline)</small></div>', unsafe_allow_html=True)
            cols = st.columns(len(CONFIGS))
            for col, c in zip(cols, CONFIGS):
                col.button(CFG_LABEL[c], key=f"cfg_{c}", type="primary" if c == cfg else "secondary",
                           on_click=pick_config, args=(c,))
                col.markdown(f'<div class="cfg-cap">{cfg_desc(c).replace(" · ", "<br>")}</div>',
                             unsafe_allow_html=True)
            st.radio("Correction method", ["beta", "yield", "both"], key="method", horizontal=True,
                     format_func={"beta": "Beta (β) version", "yield": "Yield version",
                                  "both": "Compare both"}.get)
            alt_ok = sc in ALT_WINDOWS and (DASH_DATA / "alt_window_forecasts.csv").exists()
            st.selectbox("Add an alternative error-correction model", [None] + ALT_OVERLAY, key="alt_model",
                         format_func=lambda m: "None" if m is None else alt_name(m), disabled=not alt_ok,
                         help="Walk-forward models from other_models/alt_models, scored on this window's "
                              "origin. Not available for 2022 and 2025, which the alternative models keep "
                              "as an unseen holdout.")

    method = st.session_state.method
    shown = ["beta", "yield"] if method == "both" else [method]
    d = load_scenario(sc)
    actual, baseline, bench = d["actual"], d["baseline"], d["bench"]
    fc = {m: forecast(sc, m, cfg) for m in shown}
    alt = st.session_state.get("alt_model") if alt_ok else None
    fc_alt = alt_forecast(sc, alt) if alt else None
    if fc_alt is None:
        alt = None

    all_vals = np.concatenate([actual.values.ravel(), baseline.values.ravel()] +
                              [f.values.ravel() for f in fc.values()])
    zmin, zmax = float(np.nanmin(all_vals)) - 0.1, float(np.nanmax(all_vals)) + 0.1

    # ---- surfaces
    overlay = st.toggle("Overlay actual yields (grey plane) on the surfaces", value=False)

    fit = 1.0 if len(shown) == 1 else 1.6  # pull the camera back when three surfaces share the row
    surf_cols = st.columns(1 + len(shown), gap="medium")
    with surf_cols[0]:
        with st.container(key="card_surf_base"):
            st.markdown('<div class="sec-title">Baseline Model: Nelson–Siegel + AR(1) '
                        '<small>(No AI Sentiment)</small></div>', unsafe_allow_html=True)
            st.plotly_chart(surface_fig(baseline, zmin, zmax, actual if overlay else None, fit),
                            width="stretch", key="surf_base", config=SURF_CFG)
    for col, m in zip(surf_cols[1:], shown):
        with col:
            with st.container(key=f"card_surf_{m}"):
                st.markdown(f'<div class="sec-title {"green" if m == "beta" else "peri"}">'
                            f'Selected: {CFG_LABEL[cfg]} <small>({"Beta" if m == "beta" else "Yield"} · AI sentiment)'
                            f'</small></div>', unsafe_allow_html=True)
                st.plotly_chart(surface_fig(fc[m], zmin, zmax, actual if overlay else None, fit),
                                width="stretch", key=f"surf_{m}", config=SURF_CFG)

    # ---- metric cards + parameter configuration
    rb = rmse_bps(baseline, actual)
    mcol, pcol = st.columns([3, 2], gap="medium")
    with mcol:
        with st.container(key="card_metrics"):
            cards = [metric_card("Baseline RMSE", f"{rb:.1f}", "bps · all 8 maturities × 12 months")]
            for m in shown:
                r = rmse_bps(fc[m], actual)
                cls, txt = imp_html(100 * (1 - r / rb))
                if method == "both":
                    cards.append(metric_card(f"{CFG_LABEL[cfg]} RMSE ({m})", f"{r:.1f}",
                                             f'<span class="{cls}">{txt} vs baseline</span>'))
                else:
                    cards.append(metric_card(f"{CFG_LABEL[cfg]} RMSE", f"{r:.1f}", "bps"))
                    cards.append(metric_card("Forecast Improvement", txt,
                                             "lower RMSE than baseline" if cls == "good"
                                             else "higher RMSE than baseline", cls))
            for col, html in zip(st.columns(len(cards)), cards):
                col.markdown(html, unsafe_allow_html=True)
    with pcol:
        with st.container(key="card_params"):
            st.markdown(f'<div class="sec-title">{CFG_LABEL[cfg]}: Parameter Configuration</div>',
                        unsafe_allow_html=True)
            rows = ""
            for m in shown:
                p = d[m]["params"]
                p = p[p.config_id == cfg].iloc[0]
                lam = d[m]["cor"]["lambda"].iloc[0]
                rows += (f"<tr><td>{METHODS[m][2]}</td><td>{int(p.max_depth)}</td><td>{int(p.n_estimators)}</td>"
                         f"<td>{p.learning_rate:g}</td><td>{lam:g}</td><td>{p.training_cutoff}</td>"
                         f"<td>{int(p.n_training_rows):,}</td></tr>")
            st.markdown(
                "<table class='kv'><tr><th>Method</th><th>Depth</th><th>Trees</th><th>Learn rate</th>"
                f"<th>λ</th><th>Trained to</th><th>Rows</th></tr>{rows}</table>", unsafe_allow_html=True)

    # ---- yield curve comparison + summary
    ccol, scol = st.columns([3, 2], gap="medium")
    with ccol:
        with st.container(key="card_curve"):
            h1, h2 = st.columns([3, 1])
            h1.markdown('<div class="sec-title">Yield Curve Comparison <small>(Selected Date)</small></div>',
                        unsafe_allow_html=True)
            dates = list(actual.index)
            date = h2.selectbox("Date", dates, index=len(dates) - 1, key=f"date_{sc}",
                                label_visibility="collapsed")
            fig = go.Figure()
            xs = [str(m) for m in MATS]
            fig.add_trace(go.Scatter(x=xs, y=actual.loc[date], name="Actual (Observed)", mode="lines+markers",
                                     line=dict(color="#ffffff", width=3)))
            fig.add_trace(go.Scatter(x=xs, y=baseline.loc[date], name="Baseline (AR)", mode="lines+markers",
                                     line=dict(color=BASE_COLOR, width=2.5)))
            for m in shown:
                fig.add_trace(go.Scatter(x=xs, y=fc[m].loc[date], name=f"{CFG_LABEL[cfg]} ({m})",
                                         mode="lines+markers", line=dict(color=METHOD_COLOR[m], width=2.5)))
            if alt:
                fig.add_trace(go.Scatter(x=xs, y=fc_alt.loc[date], name=alt_name(alt), mode="lines+markers",
                                         line=dict(color=ALT_COLOR, width=2.5, dash="dot")))
            base_layout(fig, 340)
            fig.update_xaxes(type="category", title="Maturity (months)")
            fig.update_yaxes(title="Yield (%)")
            st.plotly_chart(fig, width="stretch", key="curve", config=BAR_CFG)

    with scol:
        with st.container(key="card_summary"):
            st.markdown(f'<div class="sec-title">Backtesting Summary: {info["short"]} {info["name"]}</div>',
                        unsafe_allow_html=True)
            origin = d["beta"]["cor"]["origin"].iloc[0]
            rows = [("Backtesting period", f"{dates[0][:7]} – {dates[-1][:7]}"),
                    ("Forecast origin", origin),
                    ("Forecast horizon", "12 months"),
                    ("# of predictions", f"12 × 8 maturities")]
            for m in shown:
                cs = config_scores(sc, m)
                best = cs.loc[cs.rmse.idxmin()]
                cls = "good" if best.imp >= 0 else "bad"
                rows.append((f"Best model ({m})",
                             f'<span class="{cls}">{CFG_LABEL[best.config]} (RMSE {best.rmse:.1f} bps, '
                             f'{best.imp:+.1f}%)</span>'))
            if alt:
                ra = rmse_bps(fc_alt, actual)
                ia = 100 * (1 - ra / rb)
                rows.append((alt_name(alt), f'<span class="{"good" if ia >= 0 else "bad"}">RMSE {ra:.1f} bps, '
                                            f'{ia:+.1f}%</span>'))
            rows.append(("Outcome", f'<span class="pill {"good" if info["good"] else "bad"}">'
                                    f'{"Worked well" if info["good"] else "Went wrong"}</span>'))
            st.markdown("<table class='kv'>" + "".join(
                f"<tr><td>{a}</td><td class='v'>{b}</td></tr>" for a, b in rows) + "</table>",
                unsafe_allow_html=True)
            st.caption(info["story"])

    # ---- RMSE by maturity
    with st.container(key="card_bar"):
        st.markdown('<div class="sec-title">Forecast Error by Maturity <small>(RMSE, bps · lower is better)'
                    '</small></div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=xs, y=rmse_by_mat(bench, actual).values, name="No-change benchmark",
                             marker_color=BENCH_COLOR))
        fig.add_trace(go.Bar(x=xs, y=rmse_by_mat(baseline, actual).values, name="Baseline (AR)",
                             marker_color=BASE_COLOR))
        for m in shown:
            fig.add_trace(go.Bar(x=xs, y=rmse_by_mat(fc[m], actual).values, name=f"{CFG_LABEL[cfg]} ({m})",
                                 marker_color=METHOD_COLOR[m]))
        if alt:
            fig.add_trace(go.Bar(x=xs, y=rmse_by_mat(fc_alt, actual).values, name=alt_name(alt),
                                 marker_color=ALT_COLOR))
        base_layout(fig, 320)
        fig.update_layout(barmode="group")
        fig.update_xaxes(type="category", title="Maturity (months)")
        fig.update_yaxes(title="RMSE (bps)")
        st.plotly_chart(fig, width="stretch", key="bars", config=BAR_CFG)

# =========================================================================== #
# TAB 2 - Model comparison
# =========================================================================== #
with tab_cmp:
    st.caption("All six XGBoost configurations (learning rate 0.05) vs. the baseline. "
               "Improvement = 1 − model RMSE / baseline RMSE, pooled over 8 maturities × 12 months.")

    with st.container(key="card_cmp_mat"):
        st.markdown(f'<div class="sec-title">RMSE improvement by maturity · {info["short"]} {info["name"]} '
                    '<small>(green = better than baseline)</small></div>', unsafe_allow_html=True)
        hc = st.columns(2, gap="medium")
        for col, m in zip(hc, ["beta", "yield"]):
            d = load_scenario(sc)
            rb_m = rmse_by_mat(d["baseline"], d["actual"])
            z = [[100 * (1 - rmse_by_mat(forecast(sc, m, c), d["actual"])[mm] / rb_m[mm]) for mm in MATS]
                 for c in CONFIGS]
            fig = go.Figure(go.Heatmap(
                z=z, x=[str(mm) for mm in MATS], y=[CFG_LABEL[c] for c in CONFIGS], zmid=0,
                colorscale="RdYlGn", text=[[f"{v:.0f}%" for v in r] for r in z], texttemplate="%{text}",
                colorbar=dict(title="%", tickfont=dict(color="#f1f5f9")),
            ))
            base_layout(fig, 330)
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(type="category", title="Maturity (months)")
            col.markdown(f"**{METHODS[m][2]}**")
            col.plotly_chart(fig, width="stretch", key=f"hm_{m}", config=BAR_CFG)

    with st.container(key="card_cmp_scn"):
        st.markdown('<div class="sec-title green">Which model wins in which scenario?</div>',
                    unsafe_allow_html=True)
        hc = st.columns(2, gap="medium")
        for col, m in zip(hc, ["beta", "yield"]):
            z = [[config_scores(k, m).set_index("config").loc[c, "imp"] for c in CONFIGS] for k in SCEN_ORDER]
            fig = go.Figure(go.Heatmap(
                z=z, x=[CFG_LABEL[c] for c in CONFIGS], y=[f"{SCEN[k]['short']} {SCEN[k]['name']}" for k in SCEN_ORDER],
                zmid=0, colorscale="RdYlGn", text=[[f"{v:.0f}%" for v in r] for r in z], texttemplate="%{text}",
                colorbar=dict(title="%", tickfont=dict(color="#f1f5f9")),
            ))
            base_layout(fig, 300)
            fig.update_yaxes(autorange="reversed")
            col.markdown(f"**{METHODS[m][2]}**")
            col.plotly_chart(fig, width="stretch", key=f"hm2_{m}", config=BAR_CFG)

# =========================================================================== #
# Shared helpers for the summary / alternative-model / feature tabs
# =========================================================================== #
def kv_table(header, rows, right_from=1):
    def th(i, h):
        return f"<th style='text-align:right'>{h}</th>" if i >= right_from else f"<th>{h}</th>"

    def td(i, c):
        return f"<td class='v'>{c}</td>" if i >= right_from else f"<td>{c}</td>"

    head = "".join(th(i, h) for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(td(i, c) for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table class='kv'><tr>{head}</tr>{body}</table>"


def missing(what, how):
    st.info(f"{what} not found. {how}")


SUM_MODELS = {  # readme_summary.csv prefix -> (label, colour)
    "random_walk": ("Random walk", BENCH_COLOR),
    "diebold_li": ("Diebold-Li baseline", BASE_COLOR),
    "xgb_beta": ("+ XGBoost beta-error", METHOD_COLOR["beta"]),
    "xgb_yield": ("+ XGBoost yield-error", PERI),
}

# =========================================================================== #
# TAB - Backtest summary (all seven windows, as in the README)
# =========================================================================== #
with tab_sum:
    summ = load_csv(str(RESULTS / "readme_summary.csv"))
    bymat = load_csv(str(RESULTS / "readme_rmse_by_maturity.csv"))
    if summ is None or bymat is None:
        missing("backtesting/results/readme_summary.csv", "Run `python backtesting/make_readme_figures.py`.")
    else:
        st.caption("One 12-month-ahead forecast of the curve (3m–10y) from each window's origin, scored "
                   "against realized yields. RMSE in bps, averaged over the 8 maturities; XGBoost numbers are "
                   "the mean of the six configurations, with the best and worst configuration in brackets. (The "
                   "Backtesting Results tab pools all 96 errors into one RMSE, so its numbers run slightly higher.)")
        n_beat = int((summ.xgb_beta_vs_dl_pct > 0).sum())
        n_rw = int((summ[["xgb_beta_avg_rmse_bps", "xgb_yield_avg_rmse_bps"]].min(axis=1)
                    < summ.random_walk_avg_rmse_bps).sum())
        best_win = summ.loc[summ.xgb_beta_vs_dl_pct.idxmax()]
        hold = summ[summ.scenario == "holdout_2025"].iloc[0]
        with st.container(key="card_sum_kpi"):
            cards = [
                metric_card("Windows where beta-error beats Diebold-Li", f"{n_beat} / {len(summ)}",
                            "2008, 2014 and 2020 (easing shocks and recoveries)"),
                metric_card("Largest gain", f"{best_win.xgb_beta_vs_dl_pct:.0f}%",
                            f"{best_win.label}: {best_win.diebold_li_avg_rmse_bps:.0f} → "
                            f"{best_win.xgb_beta_avg_rmse_bps:.0f} bps", "good"),
                metric_card("Windows where an XGBoost version beats the random walk", f"{n_rw} / {len(summ)}",
                            "the no-change forecast is hard to beat"),
                metric_card("2025 holdout, beta-error vs Diebold-Li", f"{hold.xgb_beta_vs_dl_pct:+.0f}%",
                            f"{hold.xgb_beta_avg_rmse_bps:.0f} vs {hold.diebold_li_avg_rmse_bps:.0f} bps; "
                            f"random walk {hold.random_walk_avg_rmse_bps:.0f}", "bad"),
            ]
            for col, html in zip(st.columns(len(cards)), cards):
                col.markdown(html, unsafe_allow_html=True)

        tcol, ncol = st.columns([3, 2], gap="medium")
        with tcol:
            with st.container(key="card_sum_tbl"):
                st.markdown('<div class="sec-title">Summary by backtest window <small>(RMSE, bps · lower is '
                            'better · bold = best in the window)</small></div>', unsafe_allow_html=True)
                rows = []
                for _, r in summ.iterrows():
                    vals = {m: r[f"{m}_avg_rmse_bps"] for m in SUM_MODELS}
                    best = min(vals, key=vals.get)

                    def cell(m):
                        v = f"{vals[m]:.0f}"
                        if m.startswith("xgb"):
                            v += (f" <span style='color:#94a3b8'>({r[f'{m}_best_cfg_rmse_bps']:.0f}–"
                                  f"{r[f'{m}_worst_cfg_rmse_bps']:.0f})</span>")
                        return f"<b>{v}</b>" if m == best else v

                    pct = r.xgb_beta_vs_dl_pct
                    rows.append([r.label, pd.Timestamp(r.origin).strftime("%b %Y")] + [cell(m) for m in SUM_MODELS] +
                                [f'<span class="{"good" if pct >= 0 else "bad"}">{abs(pct):.0f}% '
                                 f'{"better" if pct >= 0 else "worse"}, {int(r.xgb_beta_maturities_beating_dl)}/8</span>'])
                st.markdown(kv_table(["Window", "Origin", "Random walk", "Diebold-Li", "+ XGB beta",
                                      "+ XGB yield", "Beta vs Diebold-Li"], rows, right_from=2),
                            unsafe_allow_html=True)
        with ncol:
            with st.container(key="card_sum_notes"):
                st.markdown('<div class="sec-title green">What the backtests show</div>', unsafe_allow_html=True)
                st.markdown(
                    "- **2008 is the strongest case.** The baseline kept forecasting rising short rates while the "
                    "Fed cut to zero; the beta-error correction roughly halves the error at every maturity and "
                    "also beats the random walk.\n"
                    "- **2020 is a qualified win.** Better than Diebold-Li at all 8 maturities, but it pulls the "
                    "3-month yield to about −1%. The models are not bound at zero.\n"
                    "- **In calm years the correction hurts.** 2017 doubles the baseline's error; 2019 erases its "
                    "short-end advantage. The yield-error model was best of all in 2014.\n"
                    "- **No model anticipated the 2022 hikes** (150–300 bps misses).\n"
                    "- **2025 holdout: nothing beats the random walk.**\n\n"
                    "With one origin per window these are case studies, not a statistical test. The "
                    "**Alternative Models** tab has the 156-origin walk-forward comparison.")

        with st.container(key="card_sum_bar"):
            st.markdown('<div class="sec-title">12-month-ahead forecast error by window <small>(whiskers: best '
                        'and worst XGBoost configuration)</small></div>', unsafe_allow_html=True)
            fig = go.Figure()
            for m, (lab, colr) in SUM_MODELS.items():
                v = summ[f"{m}_avg_rmse_bps"]
                err = None
                if m.startswith("xgb"):
                    err = dict(type="data", symmetric=False, color="#cbd5e1", thickness=1.2, width=3,
                               array=summ[f"{m}_worst_cfg_rmse_bps"] - v,
                               arrayminus=v - summ[f"{m}_best_cfg_rmse_bps"])
                fig.add_trace(go.Bar(x=summ.label, y=v, name=lab, marker_color=colr, error_y=err,
                                     hovertemplate="%{x}<br>" + lab + ": %{y:.1f} bps<extra></extra>"))
            base_layout(fig, 360)
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.1))
            fig.update_xaxes(type="category")
            fig.update_yaxes(title="RMSE (bps)")
            st.plotly_chart(fig, width="stretch", key="sum_bar", config=BAR_CFG)

        with st.container(key="card_sum_mat"):
            st.markdown('<div class="sec-title">Forecast RMSE by maturity <small>(bps)</small></div>',
                        unsafe_allow_html=True)
            labels = list(summ.label)
            fig = make_subplots(rows=2, cols=4, subplot_titles=labels, shared_xaxes=True,
                                horizontal_spacing=0.05, vertical_spacing=0.14)
            mat_cols = [c for c in bymat.columns if c not in ("scenario", "model")]
            names = dict(zip(["Random walk", "Diebold-Li baseline", "Diebold-Li + XGBoost (beta-error)",
                              "Diebold-Li + XGBoost (yield-error)"], SUM_MODELS.values()))
            for i, lab in enumerate(labels):
                rr, cc = i // 4 + 1, i % 4 + 1
                for mname, (short, colr) in names.items():
                    row = bymat[(bymat.scenario == lab) & (bymat.model == mname)]
                    if row.empty:
                        continue
                    fig.add_trace(go.Scatter(x=mat_cols, y=row[mat_cols].iloc[0].values, name=short,
                                             mode="lines+markers", line=dict(color=colr, width=2,
                                                                             dash="dash" if short == "Random walk" else None),
                                             marker=dict(size=4), legendgroup=short, showlegend=i == 0),
                                  row=rr, col=cc)
            base_layout(fig, 520)
            fig.update_layout(legend=dict(orientation="h", y=-0.08), margin=dict(l=10, r=10, t=30, b=10))
            fig.update_annotations(font=dict(color="#f1f5f9", size=12))
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch", key="sum_mat", config=BAR_CFG)
            st.caption("The beta-error correction moves the whole curve together, so its gains and losses are "
                       "similar across maturities; the yield-error model can help one end and hurt the other.")

# =========================================================================== #
# TAB - Alternative error-correction models
# =========================================================================== #
with tab_alt:
    a_sum = load_csv(str(ALT_RES / "summary.csv"), index_col="model")
    a_tst = load_csv(str(ALT_RES / "tests_vs_yield_xgb_d2_n100.csv"), index_col="model")
    a_h = load_csv(str(ALT_RES / "rmse_by_horizon.csv"), index_col="model")
    a_m = load_csv(str(ALT_RES / "rmse_by_maturity.csv"), index_col="model")
    a_mcs = load_csv(str(ALT_RES / "model_confidence_set.csv"))
    a_reg = load_csv(str(ALT_RES / "rmse_by_regime.csv"), header=[0, 1], index_col=0)
    a_win = load_csv(str(DASH_DATA / "alt_window_rmse.csv"))
    if a_sum is None or a_tst is None:
        missing("other_models/alt_models/results/screening/", "Run notebooks 00–06 in other_models/alt_models.")
    else:
        st.caption("Every alternative correction is run walk-forward on the **screening window**: each month from "
                   "2008-01 to 2020-12 (156 origins) it is trained only on errors realized by that origin and "
                   "forecasts all 12 horizons. RMSE in bps over every horizon and maturity, against actual yields. "
                   "The 2022+ holdout has not been looked at.")
        ref_rmse, none_rmse = a_sum.loc[ALT_REF, "rmse_bps"], a_sum.loc["yield:no_correction", "rmse_bps"]
        top = a_sum.index[0]
        better = a_tst[a_tst.rmse_diff_bps < 0]
        n_mcs = int(a_mcs.in_mcs.sum()) if a_mcs is not None else None
        with st.container(key="card_alt_kpi"):
            cards = [
                metric_card("Best model", f"{a_sum.loc[top, 'rmse_bps']:.1f}",
                            f"bps · {alt_name(top)}", "good"),
                metric_card("Direct XGBoost (production)", f"{ref_rmse:.1f}", "bps · depth 2 · 100 trees"),
                metric_card("Beta XGBoost (production)", f"{a_sum.loc['beta:xgb_d2_n100', 'rmse_bps']:.1f}", "bps"),
                metric_card("No correction (Diebold-Li)", f"{none_rmse:.1f}", "bps"),
                metric_card("Smallest Holm-adjusted p", f"{better.dm_p_holm.min():.2f}",
                            f"vs direct XGBoost, {len(a_tst)} comparisons", "bad"),
            ]
            if n_mcs is not None:
                cards.append(metric_card("Kept by the 10% Model Confidence Set", f"{n_mcs} / {len(a_mcs)}",
                                         "incl. no correction"))
            for col, html in zip(st.columns(len(cards)), cards):
                col.markdown(html, unsafe_allow_html=True)

        ccol, ncol = st.columns([3, 2], gap="medium")
        with ccol:
            with st.container(key="card_alt_ci"):
                st.markdown('<div class="sec-title">Every model against direct XGBoost <small>(RMSE difference, '
                            'bps · 95% block-bootstrap interval · left of 0 = better)</small></div>',
                            unsafe_allow_html=True)
                n_show = st.slider("Models shown", 10, len(a_tst), 25, key="alt_n_show")
                keep = list(a_sum.index[:n_show])
                for m in ("beta:xgb_d2_n100", "yield:no_correction"):
                    if m not in keep:
                        keep.append(m)
                t = a_tst.reindex(keep).dropna(subset=["rmse_diff_bps"]).sort_values("rmse_diff_bps",
                                                                                    ascending=False)
                fig = go.Figure()
                for fam in dict.fromkeys(a_sum.loc[t.index, "family"]):
                    tt = t[a_sum.loc[t.index, "family"] == fam]
                    fig.add_trace(go.Scatter(
                        x=tt.rmse_diff_bps, y=[alt_name(m) for m in tt.index], mode="markers", name=fam,
                        marker=dict(size=9, color=FAMILY_COLOR.get(fam, "#94a3b8"),
                                    line=dict(color="#0b1220", width=1)),
                        error_x=dict(type="data", symmetric=False, array=tt.ci95_high - tt.rmse_diff_bps,
                                     arrayminus=tt.rmse_diff_bps - tt.ci95_low, thickness=2, width=0,
                                     color=FAMILY_COLOR.get(fam, "#94a3b8")),
                        customdata=np.c_[a_sum.loc[tt.index, "rmse_bps"], tt.dm_p_two_sided, tt.dm_p_holm],
                        hovertemplate="%{y}<br>RMSE %{customdata[0]:.1f} bps · diff %{x:+.1f}<br>"
                                      "DM p %{customdata[1]:.2f} · Holm p %{customdata[2]:.2f}<extra></extra>"))
                fig.add_vline(x=0, line=dict(color="#cbd5e1", width=1))
                base_layout(fig, max(420, 22 * len(t)))
                fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0))
                fig.update_yaxes(categoryorder="array", categoryarray=[alt_name(m) for m in t.index])
                fig.update_xaxes(title=f"RMSE difference vs direct XGBoost ({ref_rmse:.1f} bps)")
                st.plotly_chart(fig, width="stretch", key="alt_ci", config=BAR_CFG)
        with ncol:
            with st.container(key="card_alt_notes"):
                st.markdown('<div class="sec-title green">What the screening suggests</div>', unsafe_allow_html=True)
                st.markdown(
                    f"- **Temporal structure is the biggest untapped source.** A Ridge on lagged realized errors of "
                    f"all 8 maturities (*VAR on error lags*) is best at **{a_sum.loc[top, 'rmse_bps']:.1f} bps**, vs "
                    f"{ref_rmse:.1f} for direct XGBoost and {none_rmse:.1f} with no correction. Adding error lags "
                    "to XGBoost also helps.\n"
                    "- **Corrections only help from 4 months out.** At 1–3 months no correction is best; at "
                    "*k* = 1 production XGBoost is worse than no correction.\n"
                    "- **Nonlinear trees generally, not boosting, beat linear models.** Random Forest and Extra "
                    "Trees beat XGBoost; Ridge and shrunk GAMs land between no correction and XGBoost.\n"
                    "- **The error curve is low-dimensional:** one principal component explains 92% of it.\n"
                    f"- **No gain survives a multiple-testing correction** (smallest Holm p = "
                    f"{better.dm_p_holm.min():.2f}). Treat these as hypotheses for the holdout.\n"
                    "- **Unshrunk models overfit:** OLS, the plain GAM and the PyMC pooled model are worse than "
                    "no correction.")

        line_default = ["yield:var_direct", "yield:extra_trees", "combo:combo_eq_families", "beta:xgb_d2_n100",
                        ALT_REF, "yield:no_correction"]
        pick = st.multiselect("Models in the horizon and maturity charts", list(a_sum.index), line_default,
                              format_func=alt_name, key="alt_lines")
        palette = ["#3b82f6", "#f59e0b", "#34d399", "#f472b6", "#a89cf7", "#22d3ee", "#fb7185", "#facc15"]

        def line_chart(tab, xs, key, xtitle):
            fig = go.Figure()
            for i, m in enumerate(pick):
                if m not in tab.index:
                    continue
                none = m == "yield:no_correction"
                fig.add_trace(go.Scatter(x=xs, y=tab.loc[m].values, name=alt_name(m), mode="lines+markers",
                                         line=dict(color="#94a3b8" if none else palette[i % len(palette)],
                                                   width=2.5, dash="dash" if none else None)))
            base_layout(fig, 360)
            fig.update_layout(legend=dict(orientation="h", y=-0.25))
            fig.update_xaxes(title=xtitle, type="category")
            fig.update_yaxes(title="RMSE (bps)")
            st.plotly_chart(fig, width="stretch", key=key, config=BAR_CFG)

        hcol, mcol = st.columns(2, gap="medium")
        with hcol:
            with st.container(key="card_alt_h"):
                st.markdown('<div class="sec-title">RMSE by forecast horizon</div>', unsafe_allow_html=True)
                if a_h is not None:
                    line_chart(a_h, [str(c) for c in a_h.columns], "alt_h", "Horizon (months ahead)")
        with mcol:
            with st.container(key="card_alt_m"):
                st.markdown('<div class="sec-title">RMSE by maturity</div>', unsafe_allow_html=True)
                if a_m is not None:
                    line_chart(a_m, list(a_m.columns), "alt_m", "Maturity")

        if a_reg is not None:
            with st.container(key="card_alt_reg"):
                st.markdown('<div class="sec-title">By regime <small>(RMSE difference vs direct XGBoost, bps · '
                            'green = better · regime thresholds use only data up to each origin)</small></div>',
                            unsafe_allow_html=True)
                reg = a_reg.drop(index=[i for i in a_reg.index if i == "model"], errors="ignore").astype(float)
                rmods = [m for m in ["yield:var_direct", "combo:combo_eq_families", "yield:extra_trees",
                                     "yield:ar_direct", "beta:xgb_lags", "yield:target_pca1_xgb",
                                     "yield:random_forest", "beta:xgb_d2_n100", "yield:ridge",
                                     "yield:no_correction"] if m in reg.index]
                diff = reg.loc[rmods] - reg.loc[ALT_REF]
                lim = float(np.nanmax(np.abs(diff.values)))
                fig = go.Figure(go.Heatmap(
                    z=diff.values, x=[f"{a} · {b.replace('_', ' ')}" for a, b in diff.columns],
                    y=[alt_name(m) for m in rmods], zmid=0, zmin=-lim, zmax=lim, colorscale="RdYlGn",
                    reversescale=True, text=[[f"{v:+.1f}" for v in r] for r in diff.values], texttemplate="%{text}",
                    colorbar=dict(title="bps", tickfont=dict(color="#f1f5f9"))))
                base_layout(fig, 400)
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, width="stretch", key="alt_reg", config=BAR_CFG)
                st.caption("Gains come in easing cycles, high volatility and inverted curves; rising-rate "
                           "periods erase them.")

        with st.container(key="card_alt_win"):
            st.markdown('<div class="sec-title peri">On the backtest windows <small>(one 12-month forecast from '
                        'each origin, RMSE in bps · colour = % better than Diebold-Li)</small></div>',
                        unsafe_allow_html=True)
            if a_win is None:
                missing("frontend/data/alt_window_rmse.csv", "Run `python frontend/build_dashboard_data.py`.")
            else:
                refs = ["random_walk", "diebold_li", "beta:xgb_d2_n100", ALT_REF]
                avail = sorted(set(a_win.model) - set(refs), key=lambda m: a_sum["rmse_bps"].get(m, 999))
                wmods = st.multiselect("Alternative models", avail,
                                       [m for m in ALT_OVERLAY if m in avail], format_func=alt_name,
                                       key="alt_win_models")
                rows_m = refs + wmods
                piv = a_win.pivot(index="model", columns="scenario", values="rmse_bps")[ALT_WINDOWS]
                piv["mean"] = piv.mean(axis=1)
                piv = piv.reindex(rows_m)
                dl = piv.loc["diebold_li"]
                imp = 100 * (1 - piv / dl)
                xlab = [f"{SCEN[k]['short']} {SCEN[k]['name']}" for k in ALT_WINDOWS] + ["Mean of 5"]
                fig = go.Figure(go.Heatmap(
                    z=imp.clip(-100, 100).values, x=xlab, y=[alt_name(m) for m in rows_m], zmid=0,
                    colorscale="RdYlGn", text=[[f"{v:.0f}" for v in r] for r in piv.values],
                    texttemplate="%{text}", customdata=imp.values,
                    hovertemplate="%{y}<br>%{x}: %{text} bps (%{customdata:+.0f}% vs Diebold-Li)<extra></extra>",
                    colorbar=dict(title="% vs DL", tickfont=dict(color="#f1f5f9"))))
                base_layout(fig, max(320, 26 * len(rows_m)))
                fig.update_yaxes(autorange="reversed")
                fig.add_hline(y=len(refs) - 0.5, line=dict(color="#0b1220", width=4))
                st.plotly_chart(fig, width="stretch", key="alt_win", config=BAR_CFG)
                vd = piv.loc["yield:var_direct"] if "yield:var_direct" in piv.index else None
                best_mean = piv.drop(index=refs)["mean"].idxmin() if wmods else None
                note = ("The 2022 rate-hike window (origin Dec 2021) and the 2025 holdout are not scored: the "
                        "alternative-model protocol keeps every origin from 2021 on unseen until model and feature "
                        "choices are frozen. ")
                if vd is not None:
                    note += (f"The screening winner is not the best on these single origins: VAR on error lags "
                             f"averages {vd['mean']:.0f} bps here (2008: {vd['financial_crisis_2008']:.0f}). ")
                if best_mean:
                    note += f"Lowest mean among the selected models: {alt_name(best_mean)} ({piv.loc[best_mean, 'mean']:.0f} bps). "
                note += ("Five origins out of 156 are case studies; the screening comparison above is the "
                         "statistical test. Use the model picker on **Backtesting Results** to see these paths.")
                st.caption(note)

        with st.expander("Full screening table (all models)"):
            full = a_sum.join(a_tst[["rmse_diff_bps", "ci95_low", "ci95_high", "dm_p_two_sided", "dm_p_holm"]])
            if a_mcs is not None:
                full = full.join(a_mcs.set_index("Model name")[["mcs_pvalue", "in_mcs"]])
            full.insert(0, "name", [alt_name(m) for m in full.index])
            st.dataframe(full.round(3), width="stretch", height=420)

# =========================================================================== #
# TAB - Feature augmentation (notebook 07)
# =========================================================================== #
with tab_feat:
    aug = load_csv(str(ALT_RES / "feature_augmentation.csv"))
    aug_h = load_csv(str(DASH_DATA / "feature_aug_by_horizon.csv"))
    if aug is None:
        missing("other_models/alt_models/results/screening/feature_augmentation.csv",
                "Run notebook 07 in other_models/alt_models.")
    else:
        st.caption(f"Each candidate-feature group from `model_analytics` (plus a pure-noise placebo) is added to "
                   f"six models and scored against the same model without it, on the same 156 screening origins "
                   f"({len(aug)} comparisons). Change in RMSE in bps: negative = the features help.")
        MODEL_ORDER = [m for m in ["yield:ridge", ALT_REF, "beta:ridge", "beta:xgb_d2_n100", "yield:extra_trees",
                                   "yield:var_direct"] if m in set(aug.model)]
        pri = aug[aug.feature_set == "+priority"].set_index("model")
        with st.container(key="card_feat_kpi"):
            cards = []
            for m in ["yield:ridge", ALT_REF, "beta:xgb_d2_n100", "yield:var_direct"]:
                if m in pri.index:
                    r = pri.loc[m]
                    cards.append(metric_card(f"+priority on {alt_name(m)}", f"{r.change_bps:+.1f}",
                                             f"bps · {r.base_rmse:.1f} → {r.rmse:.1f}",
                                             "good" if r.change_bps < 0 else "bad"))
            cards.append(metric_card("Smallest Holm-adjusted p", f"{aug.dm_p_holm.min():.2f}",
                                     "no feature group survives", "bad"))
            for col, html in zip(st.columns(len(cards)), cards):
                col.markdown(html, unsafe_allow_html=True)

        hcol, ncol = st.columns([3, 2], gap="medium")
        with hcol:
            with st.container(key="card_feat_hm"):
                st.markdown('<div class="sec-title">Change in RMSE when a feature group is added <small>(bps · '
                            'green = helps · * raw DM p &lt; 0.05)</small></div>', unsafe_allow_html=True)
                order = aug.groupby("feature_set")["change_bps"].mean().sort_values().index.tolist()
                order = [s for s in order if s != "+noise"] + ["+noise"]
                piv = aug.pivot(index="feature_set", columns="model", values="change_bps").loc[order, MODEL_ORDER]
                pv = aug.pivot(index="feature_set", columns="model", values="dm_p").loc[order, MODEL_ORDER]
                txt = [[f"{v:+.1f}{'*' if p < 0.05 else ''}" for v, p in zip(rv, rp)]
                       for rv, rp in zip(piv.values, pv.values)]
                fig = go.Figure(go.Heatmap(
                    z=piv.clip(-10, 10).values, x=[alt_name(m).replace(" · ", "<br>") for m in MODEL_ORDER],
                    y=[s.lstrip("+").replace("_", " ") for s in order], zmid=0, zmin=-10, zmax=10,
                    colorscale="RdYlGn", reversescale=True, text=txt, texttemplate="%{text}",
                    colorbar=dict(title="bps", tickfont=dict(color="#f1f5f9"))))
                base_layout(fig, 520)
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(side="top")
                st.plotly_chart(fig, width="stretch", key="feat_hm", config=BAR_CFG)
                st.caption("Colour is capped at ±10 bps; the numbers are exact.")
        with ncol:
            with st.container(key="card_feat_notes"):
                st.markdown('<div class="sec-title green">What the test shows</div>', unsafe_allow_html=True)
                st.markdown(
                    "- **Only the `priority` group helps**, and it holds the realized-error features "
                    "(`ar_move_*`). It lifts the feature-based models, mostly at short horizons, and adds nothing "
                    "to *VAR on error lags*, which already has those lags. This is the same temporal signal as "
                    "the alternative models, not new macro information.\n"
                    "- **Macro, market and external groups do not help any model.** Real activity and global "
                    "supply hurt badly; all 81 features at once are no better than the base.\n"
                    "- **The noise placebo moves RMSE by under 1 bp**, a yardstick for the other cells.\n"
                    f"- **No comparison survives Holm** (smallest adjusted p = {aug.dm_p_holm.min():.2f}). The best "
                    "single model is still the base *VAR on error lags*.\n"
                    "- `cleveland_infl10y*` has no values on the evaluation origins, so it enters as a constant.")

        pcol, kcol = st.columns(2, gap="medium")
        with pcol:
            with st.container(key="card_feat_ci"):
                fset = st.selectbox("Feature group", [s for s in order], index=order.index("+priority")
                                    if "+priority" in order else 0, key="feat_set",
                                    format_func=lambda s: s.lstrip("+").replace("_", " "))
                st.markdown(f'<div class="sec-title">Effect of <i>{fset.lstrip("+").replace("_", " ")}</i> '
                            '<small>(95% block-bootstrap interval)</small></div>', unsafe_allow_html=True)
                g = aug[aug.feature_set == fset].set_index("model").reindex(MODEL_ORDER[::-1]).dropna(
                    subset=["change_bps"])
                colors = ["#34d399" if v < 0 else "#f87171" for v in g.change_bps]
                fig = go.Figure(go.Scatter(
                    x=g.change_bps, y=[alt_name(m) for m in g.index], mode="markers+text",
                    marker=dict(size=11, color=colors, line=dict(color="#0b1220", width=1)),
                    error_x=dict(type="data", symmetric=False, array=g.ci95_high - g.change_bps,
                                 arrayminus=g.change_bps - g.ci95_low, color="#cbd5e1", thickness=2, width=0),
                    text=[f"{a:.1f} → {b:.1f}" for a, b in zip(g.base_rmse, g.rmse)], textposition="top center",
                    textfont=dict(color="#94a3b8", size=11),
                    customdata=np.c_[g.dm_p, g.dm_p_holm, g.win_rate, g.n_added],
                    hovertemplate="%{y}<br>change %{x:+.2f} bps<br>DM p %{customdata[0]:.2f} · Holm p "
                                  "%{customdata[1]:.2f}<br>win rate %{customdata[2]:.2f} · "
                                  "%{customdata[3]} features added<extra></extra>"))
                fig.add_vline(x=0, line=dict(color="#cbd5e1", width=1))
                base_layout(fig, 360)
                fig.update_xaxes(title="Change in RMSE (bps)")
                st.plotly_chart(fig, width="stretch", key="feat_ci", config=BAR_CFG)
        with kcol:
            with st.container(key="card_feat_k"):
                st.markdown(f'<div class="sec-title">By horizon <small>(change in RMSE, bps · '
                            f'{fset.lstrip("+").replace("_", " ")})</small></div>', unsafe_allow_html=True)
                if aug_h is None:
                    missing("frontend/data/feature_aug_by_horizon.csv",
                            "Run `python frontend/build_dashboard_data.py`.")
                else:
                    hm = [m for m in MODEL_ORDER if m in set(aug_h.model)]
                    fig = make_subplots(rows=2, cols=3, shared_xaxes=True, shared_yaxes="all",
                                        subplot_titles=[alt_name(m) for m in hm],
                                        horizontal_spacing=0.04, vertical_spacing=0.16)
                    for i, m in enumerate(hm):
                        g = aug_h[(aug_h.model == m) & (aug_h.feature_set == fset)].sort_values("k")
                        dv = g.aug_rmse - g.base_rmse
                        fig.add_trace(go.Bar(x=g.k, y=dv, marker_color=["#34d399" if v < 0 else "#f87171"
                                                                         for v in dv], showlegend=False,
                                             hovertemplate="k = %{x}: %{y:+.1f} bps<extra></extra>"),
                                      row=i // 3 + 1, col=i % 3 + 1)
                    base_layout(fig, 400)
                    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
                    fig.update_annotations(font=dict(color="#f1f5f9", size=11))
                    fig.update_xaxes(tickvals=[1, 3, 6, 9, 12])
                    st.plotly_chart(fig, width="stretch", key="feat_k", config=BAR_CFG)

        with st.expander("All feature-augmentation comparisons"):
            t = aug.copy()
            t.insert(1, "name", [alt_name(m) for m in t.model])
            st.dataframe(t.round(3), width="stretch", height=420)

# =========================================================================== #
# TAB 3 - About
# =========================================================================== #
with tab_about:
    with st.container(key="card_about"):
        st.markdown("""
### How the model works
1. **Yield data.** US Treasury yields (FRED), month-end, at 3, 6, 12, 24, 36, 60, 84 and 120 months.
2. **Nelson–Siegel betas.** Each month's curve is summarised by three betas (level, slope, curvature) using OLS with λ = 0.0609.
3. **AR(1) forecast.** Past betas forecast the betas 1–12 months ahead, giving the **baseline** yield curve.
4. **AI sentiment.** An LLM (Gemini) scores each FOMC statement from −1 (dovish) to +1 (hawkish); scores are carried forward monthly.
5. **Gradient boosting on the errors.** XGBoost learns the baseline's past errors from sentiment, macro features and current betas, then the predicted error is added to the baseline forecast.
   - **Beta version:** corrects the three betas, then rebuilds the curve.
   - **Yield version:** corrects each maturity's yield directly.

### Scenarios
Each scenario trains only on data up to its forecast origin, then forecasts the next 12 months, so there is no look-ahead.
Worked well: 2008 (beta, Model 1), 2014 (yield, Model 2), 2020 (beta, Model 1). Went wrong: 2017 (both versions),
2019 and 2022. 2025 is the one untouched holdout, and no model beats the random walk there.

### Tabs
- **Backtest Summary:** all seven windows side by side (random walk, Diebold-Li, both XGBoost versions), as in the README.
- **Backtesting Results / Model Comparison:** one window at a time, every XGBoost configuration. On the 2008–2020
  windows you can overlay an alternative error-correction model.
- **Alternative Models:** about 60 other corrections (linear, trees, SVR, MLP, GAM, time-series models on lagged
  errors, PCA of the error curve, combinations), run walk-forward on every month from 2008 to 2020 (156 origins)
  and tested against the production XGBoost.
- **Feature Tests:** whether the candidate features from `model_analytics` improve six of those models.

### Holdout
The alternative models were chosen on origins up to Dec 2020. Origins from 2021 on (which includes the 2022 and
2025 windows) are kept unseen for them until the model and feature choices are frozen.
""")