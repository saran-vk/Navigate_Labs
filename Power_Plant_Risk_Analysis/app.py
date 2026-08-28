import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import core
from core import config
from core.evaluator import (
    compare_feature_sets,
    full_report,
    latency_bench,
    roc_auc_ovr,
    run_supervised_comparison,
    run_unsupervised_comparison,
)
from core.predict import predict_bulk, predict_one

st.set_page_config(page_title='Power Grid Risk Dashboard', page_icon='\u26a1', layout='wide')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 13,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12.5,
    'axes.labelcolor': '#94a3b8',
    'xtick.labelsize': 11.5,
    'ytick.labelsize': 11.5,
    'xtick.color': '#c7d4ea',
    'ytick.color': '#c7d4ea',
    'figure.facecolor': '#111a2e',
    'axes.facecolor': '#111a2e',
    'axes.edgecolor': '#2b3a5c',
    'axes.linewidth': 0.8,
    'grid.color': '#22304e',
    'grid.linewidth': 0.7,
    'grid.alpha': 0.55,
    'legend.fontsize': 12,
    'legend.facecolor': '#111a2e',
    'legend.edgecolor': '#2b3a5c',
    'savefig.facecolor': '#111a2e',
})

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0b1120;
    --card: #111a2e;
    --card-2: #0f172a;
    --line: rgba(163, 190, 255, 0.12);
    --accent: #4f8cff;
    --high: #ff4d4f;
    --medium: #faad14;
    --low: #52c41a;
    --txt: #e6edf3;
    --txt-dim: #94a3b8;
}

html, body, [data-testid="stAppViewContainer"], [class*="css"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: var(--txt);
    font-size: 1.02rem;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1200px 400px at 15% -5%, rgba(79,140,255,0.10), transparent 60%),
        radial-gradient(900px 500px at 90% 10%, rgba(82,196,26,0.07), transparent 55%),
        var(--bg);
}

[data-testid="stHeader"] { background: transparent; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1626 0%, #0b1120 100%);
    border-right: 1px solid var(--line);
}

.block-container { padding-top: 1.75rem; padding-bottom: 3rem; max-width: 1250px; }

h1, h2, h3, h4 { color: #f0f4ff; letter-spacing: -0.01em; }

/* ---- app logo ---- */
.pp-logo { display:flex; align-items:center; gap:.7rem; padding:.25rem 0 .1rem; }
.pp-logo-icon {
    width:2.35rem; height:2.35rem; border-radius:.8rem; display:grid; place-items:center;
    background:linear-gradient(135deg,#4f8cff,#8b5cf6); font-size:1.25rem; color:#fff;
    box-shadow:0 4px 14px rgba(79,140,255,.35);
}
.pp-logo-name { font-weight:800; font-size:1.15rem; color:#f0f4ff; line-height:1.1; }
.pp-logo-tag { font-size:.72rem; color:var(--txt-dim); letter-spacing:.02em; }

/* ---- page hero ---- */
.pp-hero { padding:.25rem 0 .25rem; }
.pp-hero h1 {
    font-size:2.5rem; font-weight:800; margin:0 0 .2rem;
    background:linear-gradient(90deg,#f0f4ff,#8ab4ff);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text;
}
.pp-hero .pp-sub { color:var(--txt-dim); font-size:1.02rem; margin:0; }

/* ---- metric cards ---- */
.pp-metric {
    background:linear-gradient(160deg, var(--card) 0%, var(--card-2) 100%);
    border:1px solid var(--line); border-radius:16px; padding:.9rem 1.1rem;
    box-shadow:0 8px 24px rgba(0,0,0,.25);
    border-top:3px solid var(--a, var(--accent));
    height:100%;
    display:flex; flex-direction:column; justify-content:center;
}
.pp-metric .pp-mlabel { font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.07em; color:var(--txt-dim); }
.pp-metric .pp-mvalue { font-size:2.05rem; font-weight:800; color:#fff; margin-top:.15rem; line-height:1.15; }
.pp-metric .pp-msub { font-size:.86rem; color:var(--txt-dim); margin-top:.35rem; }

[data-testid="column"] { display:flex; flex-direction:column; }
[data-testid="column"] > div { height:100%; }

/* ---- risk badges ---- */
.pp-badge {
    display:inline-flex; align-items:center; gap:.35rem;
    padding:.32rem .95rem; border-radius:999px; font-weight:700; font-size:.92rem;
    letter-spacing:.04em;
}
.pp-badge::before { content:""; width:.55rem; height:.55rem; border-radius:50%; background:currentColor; }
.pp-badge.high   { color:#ffb199; background:rgba(255,77,79,.12); border:1px solid rgba(255,77,79,.35); }
.pp-badge.medium { color:#ffe4a0; background:rgba(250,173,20,.12); border:1px solid rgba(250,173,20,.35); }
.pp-badge.low    { color:#a7f3c0; background:rgba(82,196,26,.12); border:1px solid rgba(82,196,26,.35); }

/* ---- section headers ---- */
.pp-section { display:flex; align-items:center; gap:.6rem; margin:1.5rem 0 .7rem; }
.pp-section .bar { width:5px; height:1.3rem; border-radius:3px; background:linear-gradient(180deg,#4f8cff,#8b5cf6); }
.pp-section h3 { margin:0; font-size:1.18rem; font-weight:700; }
.pp-section .hint { color:var(--txt-dim); font-size:.86rem; }

/* ---- callouts ---- */
.pp-callout {
    border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; margin:.35rem 0;
}
.pp-callout.success { background:rgba(82,196,26,.07); border-color:rgba(82,196,26,.25); }
.pp-callout.warn    { background:rgba(250,173,20,.07); border-color:rgba(250,173,20,.25); }
.pp-callout.danger  { background:rgba(255,77,79,.07); border-color:rgba(255,77,79,.28); }
.pp-callout .t { font-weight:700; color:#fff; font-size:1.02rem; }
.pp-callout .d { color:var(--txt-dim); font-size:.92rem; margin-top:.15rem; line-height:1.5; }

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button {
    border-radius:12px !important; font-weight:600 !important;
    border:none !important;
}
.stButton > button[kind="primary"] {
    background:linear-gradient(135deg,#4f8cff,#7c5cff) !important;
    box-shadow:0 6px 18px rgba(79,140,255,.3);
}
.stButton > button:hover { transform:translateY(-1px); }

/* ---- dataframes ---- */
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }

/* ---- sidebar navigation ---- */
.pp-nav-label {
    font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.14em;
    color:var(--txt-dim); margin:.1rem 0 .35rem .25rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] { display:flex; flex-direction:column; gap:.15rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    position:relative; display:flex; align-items:center; min-height:2.7rem;
    padding:.3rem .8rem .3rem 1.05rem; margin:0; border-radius:11px;
    border:1px solid transparent; cursor:pointer;
    transition:background .15s ease, border-color .15s ease, transform .12s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background:rgba(79,140,255,.07); transform:translateX(3px); }
[data-testid="stSidebar"] div[role="radiogroup"] > label [data-baseweb="radio-fake"],
[data-testid="stSidebar"] div[role="radiogroup"] > label [data-baseweb="radio-mark"],
[data-testid="stSidebar"] div[role="radiogroup"] > label svg { display:none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label > div { flex:1; display:flex; align-items:center; }
[data-testid="stSidebar"] div[role="radiogroup"] > label span { color:var(--txt); font-size:1rem; font-weight:500; }

[data-testid="stSidebar"] div[role="radiogroup"] > label::after {
    content:""; position:absolute; left:.18rem; top:26%; bottom:26%; width:3px; border-radius:3px;
    background:transparent; transition:background .15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(1)::after { --acc:#4f8cff; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2)::after { --acc:#8b5cf6; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(3)::after { --acc:#06b6d4; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(4)::after { --acc:#faad14; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(5)::after { --acc:#52c41a; }

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background:linear-gradient(90deg, rgba(79,140,255,.18), rgba(139,92,246,.06));
    border-color:rgba(79,140,255,.32);
    box-shadow:inset 0 0 0 1px rgba(79,140,255,.12);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) span { color:#fff; font-weight:700; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::after {
    background:var(--acc,#4f8cff); box-shadow:0 0 8px var(--acc,#4f8cff);
}

/* ---- sidebar info card ---- */
[data-testid="stSidebar"] .pp-sinfo { font-size:.82rem; color:var(--txt-dim); line-height:1.6; }
.pp-sinfo b { color:#cfe0ff; }

/* ---- footer ---- */
.pp-footer { margin-top:2.5rem; padding-top:1rem; border-top:1px solid var(--line); color:var(--txt-dim); font-size:.85rem; display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; }

[data-baseweb="input"], [data-baseweb="select"] > div { border-color:var(--line) !important; }

div[data-testid="stFileUploader"] section { background:var(--card) !important; border:1px dashed rgba(79,140,255,.4) !important; border-radius:14px; }
</style>
"""

NAV = ['\u26a1 Dashboard', '\U0001f3af Predict Risk', '\U0001f4ca Bulk Analysis', '\U0001f9ea Model Metrics', '\u2696\ufe0f Model Comparison']


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def metric_card(label: str, value: str, accent: str = '#4f8cff', sub: str | None = None) -> str:
    sub_html = f'<div class="pp-msub">{sub}</div>' if sub else ''
    return (
        f'<div class="pp-metric" style="--a:{accent}">'
        f'<div class="pp-mlabel">{label}</div>'
        f'<div class="pp-mvalue">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def risk_badge(label: str) -> str:
    css = {'High': 'high', 'Medium': 'medium', 'Low': 'low'}.get(label, 'medium')
    return f'<span class="pp-badge {css}">{label}</span>'


def render_metrics(cards: list[dict]) -> None:
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            st.markdown(metric_card(**card), unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="pp-hero"><h1>{title}</h1><p class="pp-sub">{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str, hint: str | None = None) -> None:
    hint_html = f'<span class="hint">{hint}</span>' if hint else ''
    st.markdown(f'<div class="pp-section"><span class="bar"></span><h3>{title}</h3>{hint_html}</div>', unsafe_allow_html=True)


def callout(kind: str, title: str, detail: str) -> None:
    st.markdown(
        f'<div class="pp-callout {kind}"><div class="t">{title}</div><div class="d">{detail}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_bundle():
    return core.get_bundle()


bundle = get_bundle()
model = bundle.model
kmeans, scaler_geo, le_fuel, le_risk = bundle.kmeans, bundle.scaler_geo, bundle.le_fuel, bundle.le_risk
feature_cols, train_median, df_full = bundle.feature_cols, bundle.train_median, bundle.df
X_train, X_test, y_train, y_test = bundle.X_train, bundle.X_test, bundle.y_train, bundle.y_test
risk_color_map = config.RISK_COLORS
meta = bundle.metadata.get('metrics', {})


def save_predictions(rows: pd.DataFrame) -> None:
    config.RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if config.RESULTS_FILE.exists():
        existing = pd.read_csv(config.RESULTS_FILE)
        rows = pd.concat([existing, rows], ignore_index=True)
    rows.to_csv(config.RESULTS_FILE, index=False)


inject_css()

with st.sidebar:
    st.markdown(
        '<div class="pp-logo">'
        '<div class="pp-logo-icon">\u26a1</div>'
        '<div><div class="pp-logo-name">GridRisk</div>'
        '<div class="pp-logo-tag">POWER SUPPLY INTELLIGENCE</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:.5rem"></div>', unsafe_allow_html=True)
    st.markdown('<div class="pp-nav-label">Navigation</div>', unsafe_allow_html=True)
    page = st.radio('Navigate', NAV, label_visibility='collapsed')

    st.divider()
    with st.container(border=True):
        acc = meta.get('accuracy')
        st.markdown(
            '<div class="pp-sinfo">'
            f'<b>Random Forest</b> &middot; tuned<br>'
            f'{len(feature_cols)} features &middot; 3 risk classes<br>'
            + (f'Test accuracy <b>{acc * 100:.2f}%</b>' if acc else f'Retrained on load ({len(df_full):,} plants)')
            + '</div>',
            unsafe_allow_html=True,
        )
    st.caption('Regional power grid supply risk model \u2014 capstone build')


page_title = page.split(' ', 1)[-1]

if page == NAV[0]:
    hero('Power Grid Supply Risk Dashboard', 'Regional supply-risk intelligence for Indian power plants')
    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    risk_counts = df_full['risk_label'].value_counts()
    fuel_counts = df_full['fuel1'].value_counts()
    total = len(df_full)

    render_metrics([
        {'label': 'Total Plants', 'value': f'{total:,}', 'accent': '#4f8cff', 'sub': 'India \u00b7 cleaned & ready'},
        {'label': 'High Risk', 'value': f'{risk_counts.get("High", 0):,}', 'accent': '#ff4d4f', 'sub': f'{risk_counts.get("High", 0) / total:.1%} of fleet'},
        {'label': 'Medium Risk', 'value': f'{risk_counts.get("Medium", 0):,}', 'accent': '#faad14', 'sub': f'{risk_counts.get("Medium", 0) / total:.1%} of fleet'},
        {'label': 'Low Risk', 'value': f'{risk_counts.get("Low", 0):,}', 'accent': '#52c41a', 'sub': f'{risk_counts.get("Low", 0) / total:.1%} of fleet'},
    ])

    section('Fleet Overview', 'risk and fuel mix across the grid')
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            sizes = [risk_counts.get(label, 0) for label in ['High', 'Medium', 'Low']]
            fig1, ax1 = plt.subplots(figsize=(6, 4.4))
            fig1.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.16)
            wedges, _, autotexts = ax1.pie(
                sizes,
                colors=[risk_color_map[l] for l in ['High', 'Medium', 'Low']],
                startangle=90, counterclock=False,
                wedgeprops=dict(width=0.45, edgecolor='#111a2e', linewidth=2.5),
                autopct=lambda p: f'{p:.1f}%' if p > 0 else '',
                pctdistance=0.78,
            )
            for t in autotexts:
                t.set_color('#0b1120')
                t.set_fontsize(11.5)
                t.set_fontweight('bold')
            ax1.text(0, 0, f'{total:,}\nplants', ha='center', va='center', fontsize=15, fontweight='bold', color='#f0f4ff')
            ax1.legend(wedges, ['High', 'Medium', 'Low'], loc='lower center', bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False)
            ax1.set_aspect('equal')
            st.pyplot(fig1, clear_figure=True)

    with col_right:
        with st.container(border=True):
            top_fuels = fuel_counts.head(8)
            fig2, ax2 = plt.subplots(figsize=(6, 4.4))
            bars2 = ax2.barh(top_fuels.index, top_fuels.values, color='#4f8cff', edgecolor='#111a2e', linewidth=1)
            ax2.grid(axis='x', alpha=0.6)
            ax2.set_axisbelow(True)
            ax2.set_xlabel('Number of Plants')
            ax2.tick_params(axis='y', labelsize=12)
            ax2.invert_yaxis()
            ax2.spines[['top', 'right']].set_visible(False)
            for rect, v in zip(bars2, top_fuels.values):
                ax2.text(rect.get_width() + 5, rect.get_y() + rect.get_height() / 2, f'{v:,}', va='center', fontsize=12, fontweight='bold', color='#f0f4ff')
            st.pyplot(fig2, clear_figure=True)

    section('Geographic View', 'plants on the grid, colored by risk')
    col_map, col_stats = st.columns([3, 2])

    with col_map:
        with st.container(border=True):
            df_map = df_full.copy()
            fig_map = px.scatter_map(
                df_map,
                lat='latitude', lon='longitude',
                color='risk_label',
                color_discrete_map=risk_color_map,
                category_orders={'risk_label': config.RISK_ORDER},
                size='capacity_mw', size_max=14,
                hover_name='fuel1',
                hover_data={
                    'capacity_mw': ':.1f', 'plant_age': ':.0f', 'avg_generation': ':.1f',
                    'risk_label': True, 'latitude': ':.3f', 'longitude': ':.3f',
                },
                zoom=4, center={'lat': 22.5, 'lon': 78.5},
                map_style='carto-positron', opacity=0.78,
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(
                    orientation='h', yanchor='bottom', y=0.01, xanchor='right', x=1,
                    font=dict(size=13, color='#111a2e'), bgcolor='rgba(255,255,255,0.9)',
                    bordercolor='rgba(17,26,46,0.1)', borderwidth=1,
                ),
                height=570, font=dict(family='Inter, sans-serif', color='#334155'),
                paper_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig_map, width='stretch')

    with col_stats:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:.7rem 1.2rem;font-size:1rem;">
                {''.join(
                    f'<div><div style="color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em">{lbl}</div>'
                    f'<div style="font-weight:700;font-size:1.05rem">{val}</div></div>'
                    for lbl, val in [
                        ('Avg Capacity', f'{df_full["capacity_mw"].mean():.1f} MW'),
                        ('Avg Plant Age', f'{df_full["plant_age"].mean():.1f} yrs'),
                        ('Geo Clusters', str(config.N_GEO_CLUSTERS)),
                        ('Fuel Types', f'{df_full["fuel1"].nunique()}'),
                    ]
                )}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)
            st.markdown('<p style="font-size:.95rem;font-weight:700;color:#f0f4ff;margin:0">High-Risk Rate by Fuel</p>', unsafe_allow_html=True)
            risk_fuel = df_full.groupby('fuel1')['risk_label'].apply(lambda x: (x == 'High').mean() * 100).sort_values(ascending=False).head(6)
            fig4, ax4 = plt.subplots(figsize=(6, 3.2))
            bars4 = ax4.bar(risk_fuel.index, risk_fuel.values, color='#ff4d4f', edgecolor='#111a2e', linewidth=1)
            ax4.set_ylabel('% High Risk')
            ax4.tick_params(axis='x', rotation=38, labelsize=11)
            ax4.grid(axis='y', alpha=0.6)
            ax4.set_axisbelow(True)
            ax4.spines[['top', 'right']].set_visible(False)
            for rect, v in zip(bars4, risk_fuel.values):
                ax4.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold', color='#f0f4ff')
            plt.tight_layout()
            st.pyplot(fig4, clear_figure=True)

    if config.RESULTS_FILE.exists():
        section('Recent Predictions', 'latest activity')
        hist = pd.read_csv(config.RESULTS_FILE)
        if 'risk_label' in hist.columns:
            hist['risk_label'] = hist['risk_label'].replace({'High': 'H', 'Medium': 'M', 'Low': 'L'})
        st.dataframe(hist.tail(10).style.format({'latency_ms': '{:.1f}'}), width='stretch', hide_index=True)

elif page == NAV[1]:
    hero('Predict Plant Risk', 'Score an individual plant against the risk model in real time')
    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            fuel_type = st.selectbox('Fuel Type', sorted(le_fuel.classes_))
            capacity_mw = st.number_input('Capacity (MW)', min_value=0.1, max_value=10000.0, value=100.0, step=10.0)
            commissioning_year = st.number_input('Commissioning Year', min_value=1900, max_value=config.CURRENT_YEAR, value=2005, step=1)
    with col2:
        with st.container(border=True):
            latitude = st.number_input('Latitude', min_value=0.0, max_value=40.0, value=22.0, step=0.1)
            longitude = st.number_input('Longitude', min_value=60.0, max_value=100.0, value=78.0, step=0.1)
            avg_generation = st.number_input('Avg Generation (GWh)', min_value=0.0, max_value=50000.0, value=500.0, step=50.0)

    with st.container(border=True):
        generation_volatility = st.slider('Generation Volatility', min_value=0.0, max_value=5.0, value=0.5, step=0.05)
        use_default = st.checkbox('Use default generation statistics (recommended)', value=True)
        if use_default:
            generation_std = generation_trend = None
        else:
            gen_col = st.columns(2)
            with gen_col[0]:
                generation_std = st.number_input('Generation Std (GWh)', min_value=0.0, value=50.0, step=5.0)
            with gen_col[1]:
                generation_trend = st.number_input('Generation Trend (GWh/yr)', min_value=-5000.0, max_value=5000.0, value=0.0, step=5.0)

    if st.button('Predict Risk Level', type='primary', width='stretch'):
        risk_label, plant_age, cluster, latency = predict_one(
            model, kmeans, scaler_geo, le_fuel, le_risk, train_median, feature_cols,
            fuel_type, capacity_mw, commissioning_year, latitude, longitude,
            avg_generation, generation_volatility,
            current_year=config.CURRENT_YEAR, generation_std=generation_std, generation_trend=generation_trend,
        )

        st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)
        section('Prediction Result')

        c_main, c_info = st.columns([2, 3])
        with c_main:
            st.markdown(f'<div style="font-size:2rem;padding:.6rem 0">{risk_badge(risk_label)}</div>', unsafe_allow_html=True)
        with c_info:
            render_metrics([
                {'label': 'Plant Age', 'value': f'{plant_age} yrs', 'accent': '#4f8cff'},
                {'label': 'Geo Cluster', 'value': str(cluster), 'accent': '#8b5cf6'},
                {'label': 'Latency', 'value': f'{latency:.2f} ms', 'accent': '#52c41a'},
            ])

        if risk_label == 'High':
            callout('danger', 'High Risk \u2014 immediate attention', 'Schedule maintenance and set up continuous monitoring for this plant.')
        elif risk_label == 'Medium':
            callout('warn', 'Medium Risk \u2014 monitor regularly', 'Plan preventive maintenance and review generation stability.')
        else:
            callout('success', 'Low Risk \u2014 operating safely', 'This plant is within safe operating parameters.')

        result = pd.DataFrame([{
            'fuel_type': fuel_type, 'capacity_mw': capacity_mw, 'latitude': latitude, 'longitude': longitude,
            'plant_age': plant_age, 'avg_generation': avg_generation, 'generation_volatility': generation_volatility,
            'cluster': cluster, 'risk_label': risk_label, 'latency_ms': round(latency, 2),
            'timestamp': pd.Timestamp.now().isoformat(),
        }])
        save_predictions(result)

elif page == NAV[2]:
    hero('Bulk Risk Analysis', 'Score a whole fleet from a CSV in one pass')
    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    col_up, col_req = st.columns([3, 2])
    with col_up:
        with st.container(border=True):
            uploaded = st.file_uploader('Upload CSV', type=['csv'])
            st.caption('Sample reference: paste your own plant register\n(required columns listed on the right).')
    with col_req:
        with st.container(border=True):
            st.markdown("**Required columns**")
            st.markdown(
                '`fuel1` &middot; `capacity_mw` &middot; `latitude` &middot; `longitude`<br>'
                '`commissioning_year` &middot; `avg_generation` &middot; `generation_volatility`',
                unsafe_allow_html=True,
            )

    if uploaded:
        bulk = pd.read_csv(uploaded)
        required = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'commissioning_year', 'avg_generation', 'generation_volatility']
        missing = [c for c in required if c not in bulk.columns]

        if missing:
            callout('danger', 'Missing columns', f'{missing}&nbsp;\u00b7&nbsp;add them and re-upload.')
        else:
            if 'generation_std' not in bulk.columns:
                bulk['generation_std'] = np.nan
            if 'generation_trend' not in bulk.columns:
                bulk['generation_trend'] = np.nan

            bulk = predict_bulk(model, kmeans, scaler_geo, le_fuel, le_risk, train_median, feature_cols, bulk)
            high = (bulk['risk_label'] == 'High').sum()
            low = (bulk['risk_label'] == 'Low').sum()
            med = (bulk['risk_label'] == 'Medium').sum()
            n = len(bulk)

            render_metrics([
                {'label': 'Total Plants', 'value': f'{n:,}', 'accent': '#4f8cff', 'sub': 'scored in one batch'},
                {'label': 'High Risk', 'value': f'{high:,}', 'accent': '#ff4d4f', 'sub': f'{high / n:.1%} of file'},
                {'label': 'Medium Risk', 'value': f'{med:,}', 'accent': '#faad14', 'sub': f'{med / n:.1%} of file'},
                {'label': 'Avg Latency', 'value': f'{bulk["latency_ms"].mean():.2f} ms', 'accent': '#52c41a', 'sub': 'per plant batch'},
            ])

            section('Risk Distribution', 'from the uploaded file')
            with st.container(border=True):
                risk_dist = bulk['risk_label'].value_counts().reindex(['High', 'Medium', 'Low'], fill_value=0)
                fig, ax = plt.subplots(figsize=(8, 2.8))
                bars = ax.bar(risk_dist.index, risk_dist.values, color=[risk_color_map[x] for x in risk_dist.index], edgecolor='#111a2e', linewidth=1)
                ax.set_ylabel('Count')
                ax.grid(axis='y', alpha=0.6)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
                ax.tick_params(axis='x', labelsize=12)
                for i, (rect, v) in enumerate(zip(bars, risk_dist.values)):
                    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f'{v:,}', ha='center', fontsize=12, fontweight='bold', color='#fff')
                st.pyplot(fig, clear_figure=True)

            section('Predicted Plants')
            st.dataframe(bulk[['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'risk_label']], width='stretch', hide_index=True)

            save_cols = ['fuel1', 'capacity_mw', 'latitude', 'longitude', 'plant_age', 'avg_generation', 'generation_volatility', 'cluster', 'risk_label', 'latency_ms', 'timestamp']
            bulk['timestamp'] = pd.Timestamp.now().isoformat()
            save_predictions(bulk[save_cols])
            callout('success', 'Saved', f'{n} predictions appended to the local history log.')

elif page == NAV[3]:
    hero('Model Performance Metrics', 'How the production Random Forest is doing')
    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    auc = roc_auc_ovr(model, X_test, y_test, le_risk.classes_)

    render_metrics([
        {'label': 'Accuracy', 'value': f'{acc:.4f}', 'accent': '#4f8cff'},
        {'label': 'Precision', 'value': f'{prec:.4f}', 'accent': '#8b5cf6'},
        {'label': 'Recall', 'value': f'{rec:.4f}', 'accent': '#06b6d4'},
        {'label': 'F1-Score', 'value': f'{f1:.4f}', 'accent': '#52c41a'},
        {'label': 'ROC-AUC (OvR)', 'value': f'{auc:.4f}' if np.isfinite(auc) else 'n/a', 'accent': '#faad14'},
    ])

    section('Error Analysis', 'where the model gets confused')
    col_cm, col_fi = st.columns(2)

    with col_cm:
        with st.container(border=True):
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
            plt.colorbar(im, ax=ax, fraction=0.046)
            ticks = np.arange(len(le_risk.classes_))
            ax.set_xticks(ticks); ax.set_xticklabels(le_risk.classes_, rotation=45)
            ax.set_yticks(ticks); ax.set_yticklabels(le_risk.classes_)
            ax.set_ylabel('True'); ax.set_xlabel('Predicted')
            ax.spines[['top', 'right', 'bottom', 'left']].set_visible(True)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13, fontweight='bold', color='white' if cm[i, j] > cm.max() / 2 else '#0b1120')
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

    with col_fi:
        with st.container(border=True):
            fi = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
            fig2, ax2 = plt.subplots(figsize=(6, 5))
            bars2 = ax2.barh(fi['feature'], fi['importance'], color='#4f8cff', edgecolor='#111a2e', linewidth=1)
            ax2.set_xlabel('Importance')
            ax2.invert_yaxis()
            ax2.grid(axis='x', alpha=0.6)
            ax2.set_axisbelow(True)
            ax2.spines[['top', 'right']].set_visible(False)
            ax2.tick_params(axis='y', labelsize=12)
            for rect, v in zip(bars2, fi['importance']):
                ax2.text(rect.get_width() + 0.005, rect.get_y() + rect.get_height() / 2, f'{v:.3f}', va='center', fontsize=11, fontweight='bold', color='#f0f4ff')
            st.pyplot(fig2, clear_figure=True)

    section('Classification Report', 'per-class performance')
    with st.container(border=True):
        report, _ = full_report(model, X_test, y_test, le_risk.classes_)
        st.dataframe(report.style.format('{:.4f}'), width='stretch')

    section('Prediction Latency', 'benchmark over the held-out set')
    avg_lat, p95_lat, throughput = latency_bench(model, X_test, n_runs=100)
    render_metrics([
        {'label': 'Avg Latency', 'value': f'{avg_lat:.2f} ms', 'accent': '#4f8cff'},
        {'label': 'P95 Latency', 'value': f'{p95_lat:.2f} ms', 'accent': '#faad14'},
        {'label': 'Throughput', 'value': f'{throughput:.0f} pred/s', 'accent': '#52c41a'},
    ])

    section('Feature-Set Comparison', 'baseline 6 vs enriched 9 features')
    with st.container(border=True):
        st.caption('Enriched adds generation std, generation trend, and utilization ratio.')
        if st.button('Run head-to-head comparison', type='primary'):
            comparison = compare_feature_sets(
                df_full,
                {'Baseline (6 features)': config.BASE_FEATURE_COLS, 'Enriched (9 features)': config.ENRICHED_FEATURE_COLS},
            )
            st.dataframe(comparison.style.format('{:.4f}').highlight_max(subset=['Accuracy', 'F1-Score', 'CV F1 (mean)'], axis=0), width='stretch')

    section('Historical Predictions', 'logged inference trail')
    if config.RESULTS_FILE.exists():
        hist = pd.read_csv(config.RESULTS_FILE)
        st.dataframe(hist, width='stretch', hide_index=True)
        st.caption(f'Total saved predictions: {len(hist)}')
    else:
        st.info('No predictions saved yet. Make some predictions first!')

elif page == NAV[4]:
    hero('Model Comparison', 'Supervised vs unsupervised \u2014 side by side')
    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    section('Supervised Models', 'trained on the same stratified split')
    progress = st.progress(0, text='Training supervised models...')
    sup_results, sup_df = run_supervised_comparison(X_train, y_train, X_test, y_test, progress_cb=lambda p, t: progress.progress(p, text=t))
    progress.empty()

    with st.container(border=True):
        styled = sup_df.style.format('{:.4f}').highlight_max(subset=['Accuracy', 'F1-Score', 'CV F1 (mean)'], axis=0)
        st.dataframe(styled, width='stretch')

    best_sup = max(sup_results, key=lambda k: sup_results[k]['F1-Score'])
    callout('success', f'Best supervised model: {best_sup}', f'F1={sup_results[best_sup]["F1-Score"]:.4f} &middot; Accuracy={sup_results[best_sup]["Accuracy"]:.4f}')

    section('Unsupervised Models', 'clustering on geographic coordinates')
    progress2 = st.progress(0, text='Training unsupervised models...')
    unsup_results, unsup_df = run_unsupervised_comparison(df_full, progress_cb=lambda p, t: progress2.progress(p, text=t))
    progress2.empty()

    with st.container(border=True):
        st.dataframe(unsup_df.style.format('{:.4f}').highlight_max(subset=['Silhouette'], axis=0), width='stretch')

    best_unsup = max(unsup_results, key=lambda k: unsup_results[k]['Silhouette'])
    callout('success', f'Best unsupervised model: {best_unsup}', f'Silhouette={unsup_results[best_unsup]["Silhouette"]:.4f}')

    section('Confusion Matrices', 'every supervised model')
    cols = st.columns(len(sup_results))
    for col, (name, res) in zip(cols, sup_results.items()):
        with col:
            cm = confusion_matrix(y_test, res['y_pred'])
            fig, ax = plt.subplots(figsize=(4.4, 3.3))
            im = ax.imshow(cm, cmap='Blues')
            ticks = np.arange(len(le_risk.classes_))
            ax.set_xticks(ticks); ax.set_xticklabels(le_risk.classes_, rotation=40, fontsize=9)
            ax.set_yticks(ticks); ax.set_yticklabels(le_risk.classes_, fontsize=9)
            ax.spines[['top', 'right', 'bottom', 'left']].set_visible(True)
            for i2 in range(cm.shape[0]):
                for j2 in range(cm.shape[1]):
                    ax.text(j2, i2, f'{cm[i2, j2]:,}', ha='center', va='center', fontsize=10, fontweight='bold', color='white' if cm[i2, j2] > cm.max() / 2 else '#0b1120')
            st.markdown(f'<p style="text-align:center;font-weight:700;color:#f0f4ff;margin:.2rem 0">{name}</p>', unsafe_allow_html=True)
            st.pyplot(fig, clear_figure=True)

st.markdown(
    '<div class="pp-footer">'
    '<span>GridRisk \u00b7 Regional Power Grid Supply Risk Analysis</span>'
    '<span>India fleet \u00b7 {:,} plants</span>'
    '</div>'.format(len(df_full)),
    unsafe_allow_html=True,
)