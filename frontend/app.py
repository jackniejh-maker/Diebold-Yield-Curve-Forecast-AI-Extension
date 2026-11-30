"""Treasury Yield Forecast Lab - Streamlit dashboard.

Run from the repo root:   python -m streamlit run app.py   (or frontend/app.py if you moved it)

Reads the backtest CSVs in backtesting/results/<scenario>/ (baseline + ML versions).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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

# the four scenarios shown on the dashboard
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
    "covid_2020": dict(
        dir="covid_2020", short="2020", name="COVID-19", good=True,
        method="beta", config="d2_n100_lr005",
        story="The Fed cut to zero in March 2020 and the baseline over-predicted. "
              "The ML correction moved forecasts down and left them close to unbiased.",
    ),
    "low_volatility_2017": dict(
        dir="low_volatility_2017", short="2017", name="Low Volatility", good=False,
        method="both", config="d2_n100_lr005",
        story="The Fed hiked while the baseline was already slightly too low, and the ML pushed "
              "forecasts lower still. Neither version learned from the hikes; compare both vs actual.",
    ),
}
SCEN_ORDER = list(SCEN)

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

tab_about, tab_bt, tab_cmp = st.tabs(["About", "Backtesting Results", "Model Comparison"])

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
            grid = st.columns(2) + st.columns(2)
            for col, k in zip(grid, SCEN_ORDER):
                s = SCEN[k]
                col.button(f"{'🟢' if s['good'] else '🔴'} {s['short']}: {s['name']}", key=f"scn_{k}",
                           type="primary" if k == sc else "secondary", on_click=pick_scenario, args=(k,))
            st.caption("🟢 where the model worked well · 🔴 where it struggled")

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

    method = st.session_state.method
    shown = ["beta", "yield"] if method == "both" else [method]
    d = load_scenario(sc)
    actual, baseline, bench = d["actual"], d["baseline"], d["bench"]
    fc = {m: forecast(sc, m, cfg) for m in shown}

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
Worked well: 2008 (beta, Model 1), 2014 (yield, Model 2), 2020 (beta, Model 1). Went wrong: 2017 (both versions, Model 1).
""")