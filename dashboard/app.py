"""
Analysis of Hotel Booking Cancellation Pattern: interactive decision-support dashboard
(CCS3133 Information Visualisation, Objective 6)

Run from this folder:
    python -m streamlit run app.py

Reads ../clean/hotels_clean.csv and ../clean/cleaning_log.csv (written by notebook 02_data_preprocessing.ipynb).

Pages map to the objectives:
    Overview (KPIs) . Demand & seasons (Obj 2) . Pricing / ADR (Obj 3)
    Cancellations & revenue lost (Obj 4) . Guest markets (Obj 5) . Data quality (Obj 1)

Look and feel follows the open-source Loopo design system by Ingot UI (MIT licence, github.com/jubayer910/Loopo).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency

HERE = Path(__file__).parent
DATA = HERE.parent / "clean" / "hotels_clean.csv"
LOG = HERE.parent / "clean" / "cleaning_log.csv"
RAW_CSV = HERE.parent / "data" / "hotels.csv"

st.set_page_config(page_title="Hotel Booking Cancellation Pattern", page_icon=str(HERE / "logo_mark.svg"), layout="wide")

# ----------------------------------------------------------------------------- Loopo tokens (tokens/loopo.css)
T = dict(
    page="#f5f5f5", surface="#ffffff", sunken="#fafafa", hover="#f4f4f5", line="#ececec", line_strong="#e1e1e1",
    ink="#202020", body="#2d2d2d", muted="#747474", faint="#a6a6a6",
    accent="#fd4b23", accent_soft="#fff1ed", accent_text="#c2361a",
    s2="#4d98fe", s3="#ff72ab", s4="#f3c83d",
    pos="#18b170", pos_soft="#ebf8f2", pos_text="#0f7d4f",
    neg="#e5484d", neg_soft="#fdeeee", neg_text="#c4282e",
    selected="#ececed", track="#f4f4f5", track_soft="#f6f6f4", grid="#ececee", grid_base="#e2e2e5", axis="#8b8b91",
    tip_line="#e4e4e6", tint1="#ffe3d9", tint2="#dce9ff", tint3="#ffe1ee", tint4="#fdf1c9",
)
SERIES = [T["accent"], T["s2"], T["s3"], T["s4"]]
HOTEL_COLORS = {"City Hotel": T["accent"], "Resort Hotel": T["s2"]}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MON3 = [m[:3] for m in MONTHS]


def mix(hex_, amount, to="#ffffff"):
    """chart-kit.tsx mix(): blend a colour toward white (or another colour)."""
    a = [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(to[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(v + (w - v) * amount):02x}" for v, w in zip(a, b))


def rgba(hex_, a):
    r, g, b = (int(hex_[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600&family=Geist+Mono:wght@400;500&display=swap');
html, body, .stApp, .stMarkdown, p, h1, h2, h3, label, input, button, textarea, [data-baseweb] {{
  font-family: 'Geist', 'Inter', 'Segoe UI', system-ui, sans-serif !important; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ background: {T['page']}; color: {T['body']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1480px; }}

/* sidebar-nav.tsx (bolder for readability) */
[data-testid="stSidebar"] {{ background: {T['surface']}; border-right: 1px solid {T['line_strong']}; }}
[data-testid="stSidebarNav"] li a {{ border-radius: 10px; border: 1px solid transparent; height: 40px; padding: 0 12px; margin: 2px 0; }}
[data-testid="stSidebarNav"] li a span {{ color: {T['ink']}; font-size: 15px; font-weight: 600; }}
[data-testid="stSidebarNav"] li a [data-testid="stIconMaterial"] {{ color: {T['body']}; font-size: 20px; }}
[data-testid="stSidebarNav"] li a:hover {{ background: {T['hover']}; }}
[data-testid="stSidebarNav"] li a[aria-current="page"] {{ background: {T['accent_soft']}; border-color: {rgba(T['accent'], .35)};
  box-shadow: inset 3px 0 0 {T['accent']}; }}
[data-testid="stSidebarNav"] li a[aria-current="page"] span, [data-testid="stSidebarNav"] li a[aria-current="page"] [data-testid="stIconMaterial"] {{ color: {T['accent_text']}; font-weight: 700; }}
[data-testid="stNavSectionHeader"] {{ text-transform: uppercase; letter-spacing: .06em; font-size: 12px !important;
  color: {T['muted']} !important; font-weight: 700 !important; margin-top: 6px; }}

/* cards: rounded-fu-lg border-fu-line bg-fu-surface shadow-fu-card */
div[data-testid="stVerticalBlockBorderWrapper"], div[class*="st-key-card_"] {{ background: {T['surface']}; border: 1px solid {T['line']} !important;
  border-radius: 14px !important; box-shadow: 0 1px 4px rgb(0 0 0 / .05); }}

/* select / multiselect -> pill inputs; tags -> accent badge */
[data-baseweb="select"] > div {{ border-radius: 999px !important; background: {T['surface']}; border-color: {T['line_strong']} !important; min-height: 36px; }}
[data-baseweb="tag"] {{ background: {T['accent_soft']} !important; border: 1px solid {rgba(T['accent'], .18)} !important; border-radius: 999px !important; }}
[data-baseweb="tag"] span {{ color: {T['accent_text']} !important; font-size: 12px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 12px; color: {T['muted']}; font-weight: 500; }}

/* segmented-control.tsx: grey track, raised white selected segment */
[data-testid="stButtonGroup"] > div {{ background: {T['hover']}; border-radius: 8px; padding: 2px; gap: 0 !important; }}
[data-testid="stButtonGroup"] button {{ border: 1px solid transparent !important; background: transparent !important;
  border-radius: 6px !important; color: {T['muted']} !important; font-size: 13px; font-weight: 500; min-height: 32px; }}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stBaseButton-segmented_controlActive"] {{
  background: {T['surface']} !important; border-color: {T['line']} !important; color: {T['ink']} !important;
  box-shadow: 0 1px 4px rgb(0 0 0 / .05); }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color: {T['ink']} !important; }}
[data-testid="stButtonGroup"] button p {{ font-size: 13px; }}
/* filter bar: white card, bold labels, clear segmented controls (matches sidebar nav) */
div[class*="st-key-filterbar"] {{ background:{T['surface']}; border:1px solid {T['line_strong']} !important; border-radius:14px !important;
  box-shadow:0 1px 4px rgb(0 0 0/.06); }}
.filter-head {{ display:flex; align-items:center; gap:8px; font-size:13px; font-weight:700; color:{T['ink']};
  text-transform:uppercase; letter-spacing:.05em; }}
div[class*="st-key-filterbar"] [data-testid="stWidgetLabel"] p {{ font-size:13.5px !important; font-weight:700 !important; color:{T['ink']} !important; }}
[data-testid="stButtonGroup"] [role="radiogroup"] {{ background:{T['hover']} !important; border:1px solid {T['line_strong']};
  border-radius:10px; padding:3px; gap:3px !important; }}
[data-testid="stButtonGroup"] button[role="radio"] {{ border:1px solid transparent !important; background:transparent !important;
  border-radius:8px !important; min-height:34px; padding:0 10px; white-space:nowrap; }}
[data-testid="stButtonGroup"] button[role="radio"] p {{ color:{T['body']} !important; font-size:14px !important; font-weight:600 !important; }}
[data-testid="stButtonGroup"] button[role="radio"]:hover {{ background:{T['surface']} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ background:{T['accent_soft']} !important; border-color:{rgba(T['accent'], .45)} !important;
  box-shadow:0 1px 3px rgb(0 0 0/.08); }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color:{T['accent_text']} !important; font-weight:700 !important; }}
div[class*="st-key-filterbar"] [data-baseweb="select"] > div {{ border-color:{T['line_strong']} !important; border-width:1px; }}
div[class*="st-key-filterbar"] [data-baseweb="select"] [class*="placeholder"], div[class*="st-key-filterbar"] [data-baseweb="select"] input::placeholder {{ color:{T['body']} !important; font-weight:500; }}
div[class*="st-key-filterbar"] [data-testid="stSliderThumbValue"], div[class*="st-key-filterbar"] [data-testid="stSlider"] div[data-testid] {{ font-weight:600; }}
.crumb {{ color:{T['muted']} !important; }}

/* button.tsx secondary */
.stDownloadButton button, .stButton button {{ border-radius: 999px; border: 1px solid {T['line_strong']}; background: {T['surface']};
  color: {T['ink']}; font-weight: 500; font-size: 13px; }}
[data-testid="stSlider"] [role="slider"] {{ background: {T['accent']}; box-shadow: 0 0 0 4px {rgba(T['accent'], .15)}; }}

/* header */
.crumb {{ color: {T['faint']}; font-size: 13.5px; display:flex; align-items:center; gap:7px; }}
.crumb b {{ color: {T['body']}; font-weight: 500; }}
.page-title {{ font-size: 22px; font-weight: 500; color: {T['ink']}; margin: 14px 0 2px 0; letter-spacing: -.02em; }}
.page-sub {{ color: {T['muted']}; font-size: 14px; margin: 0 0 12px 0; }}

/* kpi-card.tsx */
.kpi {{ background:{T['surface']}; border:1px solid {T['line']}; border-radius:14px; padding:12px; box-shadow:0 1px 4px rgb(0 0 0/.05); }}
.kpi-head {{ display:flex; align-items:center; gap:8px; padding:0 4px; font-size:13px; font-weight:500; color:{T['body']}; }}
.kpi-ic {{ display:flex; width:24px; height:24px; align-items:center; justify-content:center; border-radius:6px; background:{T['hover']}; color:{T['muted']}; }}
.kpi-well {{ display:flex; align-items:flex-end; justify-content:space-between; gap:8px; overflow:hidden; margin-top:12px; border-radius:8px;
  background: rgb(255 255 255/.9); padding:12px; box-shadow: 0 0 1px rgb(0 0 0/.25); }}
.kpi-val {{ font-size:22px; font-weight:500; letter-spacing:-.02em; color:{T['ink']}; font-variant-numeric: tabular-nums; }}
.kpi-cap {{ display:flex; align-items:center; gap:6px; white-space:nowrap; font-size:11.5px; color:{T['muted']}; margin-top:6px; }}
/* delta-chip.tsx */
.chip {{ display:inline-flex; height:20px; align-items:center; gap:4px; border-radius:999px; padding:0 6px; font-size:11px; font-weight:500; font-variant-numeric: tabular-nums; }}
.chip.up {{ background:{T['pos_soft']}; color:{T['pos_text']}; }} .chip.down {{ background:{T['neg_soft']}; color:{T['neg_text']}; }}
.chip.neutral {{ background:{T['hover']}; color:{T['body']}; }}

/* card header */
.stMarkdown p.card-title {{ font-weight:500; font-size:15px !important; color:{T['ink']}; margin:0; letter-spacing:-.01em; }}
.stMarkdown p.card-sub {{ color:{T['muted']}; font-size:12.5px !important; margin:2px 0 0 0; }}
.legend {{ display:flex; gap:14px; font-size:12px; color:{T['muted']}; margin:8px 0 0 0; flex-wrap:wrap; }}
.legend i {{ display:inline-block; width:8px; height:8px; border-radius:3px; margin-right:6px; }}
.big {{ font-size:28px; font-weight:500; color:{T['ink']}; letter-spacing:-.02em; margin:6px 0 10px 0; font-variant-numeric: tabular-nums; }}

/* hatch-track-list.tsx */
.htl {{ list-style:none; padding:0 0 18px 0 !important; margin:0 0 6px 0 !important; display:flex; flex-direction:column; gap:16px; overflow:visible; }}
.htl li {{ margin:0 !important; padding:0 !important; }}
.htl-top {{ display:flex; justify-content:space-between; align-items:baseline; font-size:13px; margin-bottom:6px; }}
.htl-top span {{ color:{T['body']}; }} .htl-top em {{ font-style:normal; color:{T['muted']}; font-variant-numeric: tabular-nums; }}
.htl-top b {{ color:{T['ink']}; font-weight:500; margin-right:8px; }}
.htl-track {{ height:8px; border-radius:999px; }}
.htl-fill {{ height:100%; border-radius:999px; }}

/* ranked-list.tsx */
.rl-head {{ display:flex; justify-content:space-between; padding:0 4px; font-size:11px; font-weight:500; text-transform:uppercase;
  letter-spacing:.04em; color:{T['faint']}; margin-bottom:8px; }}
.rl {{ list-style:none; padding:0; margin:0; display:flex; flex-direction:column; gap:4px; }}
.rl li {{ position:relative; display:flex; align-items:center; height:34px; padding:0 10px; border-radius:8px; overflow:hidden; font-size:13px; }}
.rl .bg {{ position:absolute; top:0; bottom:0; left:0; border-radius:8px; }}
.rl .code {{ position:relative; width:34px; font-family:'Geist Mono', monospace; font-size:11px; color:{T['muted']}; }}
.rl .lab {{ position:relative; flex:1; color:{T['body']}; }}
.rl .val {{ position:relative; font-weight:500; color:{T['ink']}; font-variant-numeric: tabular-nums; }}

/* donut.tsx legend */
.dn {{ display:flex; align-items:center; gap:22px; flex-wrap:wrap; }}
.dn ul {{ list-style:none; padding:0; margin:0; flex:1; min-width:180px; display:flex; flex-direction:column; gap:10px; }}
.dn li {{ display:flex; align-items:center; gap:10px; font-size:13px; }}
.dn li i {{ width:10px; height:10px; border-radius:3px; }}
.dn li span {{ flex:1; color:{T['body']}; }} .dn li em {{ font-style:normal; color:{T['muted']}; }}
.dn li b {{ width:62px; text-align:right; font-weight:500; color:{T['ink']}; font-variant-numeric: tabular-nums; }}

/* badge.tsx (accent) used for notes */
.note {{ background:{T['accent_soft']}; border:1px solid {rgba(T['accent'], .18)}; color:{T['accent_text']}; border-radius:10px; padding:10px 14px; font-size:13px; }}
.side-foot {{ color:{T['muted']}; font-size:12.5px; line-height:1.5; margin-top:12px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- Ingot icons (components/icons.tsx, 1.5px stroke)
ICONS = {
    "home": '<path d="M3.75 10.25 L12 3.75 L20.25 10.25 V18.25 Q20.25 20.25 18.25 20.25 H5.75 Q3.75 20.25 3.75 18.25 Z"/><path d="M9.75 20.25 V15.75 Q9.75 13.75 12 13.75 Q14.25 13.75 14.25 15.75 V20.25"/>',
    "chart-capsule": '<rect x="4.75" y="13.25" width="3.5" height="7" rx="1.75"/><rect x="10.25" y="8.75" width="3.5" height="11.5" rx="1.75"/><rect x="15.75" y="3.75" width="3.5" height="16.5" rx="1.75"/>',
    "calendar": '<rect x="3.75" y="4.75" width="16.5" height="15.5" rx="2"/><path d="M3.75 9.75 H20.25"/><path d="M8 2.75 V6.25"/><path d="M16 2.75 V6.25"/>',
    "wallet": '<rect x="3.75" y="5.75" width="16.5" height="13.5" rx="2"/><path d="M14.5 10.75 H20.25 V14.25 H14.5 Q12.75 14.25 12.75 12.5 Q12.75 10.75 14.5 10.75 Z"/>',
    "user": '<circle cx="12" cy="8" r="3.75"/><path d="M4.75 20.25 Q4.75 14.25 12 14.25 Q19.25 14.25 19.25 20.25 Z"/>',
    "layers": '<path d="M12 3.75 L20.25 8 L12 12.25 L3.75 8 Z"/><path d="M3.75 12 L12 16.25 L20.25 12"/><path d="M3.75 16 L12 20.25 L20.25 16"/>',
    "x": '<path d="M7 7 L17 17"/><path d="M17 7 L7 17"/>',
    "invoice": '<rect x="4.75" y="2.75" width="14.5" height="18.5" rx="2"/><path d="M8.5 7.75 H15.5"/><path d="M8.5 11.75 H15.5"/><path d="M8.5 15.75 H12.5"/>',
    "sparkle": '<path d="M11 4.75 C11.6 9.6 13.4 11.4 18.25 12 C13.4 12.6 11.6 14.4 11 19.25 C10.4 14.4 8.6 12.6 3.75 12 C8.6 11.4 10.4 9.6 11 4.75 Z"/><path d="M18.5 3.75 V7.25"/><path d="M16.75 5.5 H20.25"/>',
    "folder": '<path d="M2.75 7 Q2.75 4.75 5 4.75 H9.25 L11.25 6.75 H19 Q21.25 6.75 21.25 9 V17 Q21.25 19.25 19 19.25 H5 Q2.75 19.25 2.75 17 Z"/><path d="M2.75 10.25 H21.25"/>',
    "chevron-right": '<path d="M10 7 L15 12 L10 17"/>',
    "sliders": '<circle cx="8" cy="7" r="2.25"/><circle cx="16" cy="17" r="2.25"/><path d="M3.75 7 H5.75"/><path d="M10.25 7 H20.25"/><path d="M3.75 17 H13.75"/><path d="M18.25 17 H20.25"/>',
}


def icon(name, size=16, color="currentColor", sw=1.5):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')



# ----------------------------------------------------------------------------- data
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BANDS = ["0-7 days", "8-30", "31-90", "91-180", "181-365", "365+"]
MEALS = ["No meal", "Bed & Breakfast", "Half board", "Full board"]


@st.cache_data(show_spinner="Loading bookings…")
def load():
    cols = ["hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_month_num", "arrival_date", "arrival_weekday",
            "country", "market_segment", "distribution_channel", "deposit_type", "customer_type", "reserved_room_type",
            "meal_package", "adr", "total_nights", "total_guests", "party_type", "guest_group", "repeat_guest",
            "previous_cancellations", "prev_cancel_band", "booking_value", "revenue", "revenue_lost", "lead_time_band", "season"]
    df = pd.read_csv(DATA, usecols=cols, parse_dates=["arrival_date"], low_memory=False)
    df["lead_time_band"] = pd.Categorical(df["lead_time_band"], BANDS, ordered=True)
    df["prev_cancel_band"] = pd.Categorical(df["prev_cancel_band"].astype(str), ["0", "1", "2+"], ordered=True)
    df["ym"] = df["arrival_date"].dt.to_period("M").dt.to_timestamp()
    return df


if not DATA.exists():
    st.error(f"Clean data not found at `{DATA}`. Run notebook 02_data_preprocessing.ipynb first.")
    st.stop()
RAW = load()

COUNTRY_NAMES = {"PRT": "Portugal", "GBR": "United Kingdom", "FRA": "France", "ESP": "Spain", "DEU": "Germany",
                 "IRL": "Ireland", "ITA": "Italy", "BEL": "Belgium", "NLD": "Netherlands", "USA": "United States",
                 "BRA": "Brazil", "CHE": "Switzerland", "AUT": "Austria", "CHN": "China", "SWE": "Sweden",
                 "POL": "Poland", "ISR": "Israel", "RUS": "Russia", "NOR": "Norway", "AGO": "Angola", "ROU": "Romania",
                 "DNK": "Denmark", "FIN": "Finland", "LUX": "Luxembourg", "AUS": "Australia", "MAR": "Morocco",
                 "TUR": "Turkey", "ARG": "Argentina", "HUN": "Hungary", "JPN": "Japan", "CZE": "Czechia", "IND": "India",
                 "KOR": "South Korea", "GRC": "Greece", "Unknown": "Unknown"}
DRIVERS = {"Lead time": "lead_time_band", "Deposit type": "deposit_type", "Market segment": "market_segment",
           "Distribution channel": "distribution_channel", "Customer type": "customer_type",
           "Repeat guest": "repeat_guest", "Previous cancellations": "prev_cancel_band"}


def eur(v):
    return f"€{v/1e6:,.2f}m" if abs(v) >= 1e6 else f"€{v/1e3:,.0f}k" if abs(v) >= 1e3 else f"€{v:,.0f}"

# ----------------------------------------------------------------------------- components
def style(fig, height=300, legend=False):
    """Plotly figure in the Loopo chart style: dashed grid, solid base line, Geist, white tooltip."""
    fig.update_layout(
        height=height, margin=dict(l=4, r=8, t=6, b=4), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Geist, Inter, Segoe UI, sans-serif", size=11.5, color=T["axis"]),
        showlegend=legend, legend=dict(orientation="h", y=1.1, x=0, title=None, font=dict(size=12, color=T["muted"])),
        hoverlabel=dict(bgcolor="white", bordercolor=T["tip_line"], font=dict(color=T["ink"], size=12, family="Geist, Inter, sans-serif")),
        bargap=.35,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=T["grid_base"], ticks="",
                     title_font=dict(size=11.5, color=T["muted"]))
    fig.update_yaxes(showgrid=True, gridcolor=T["grid"], griddash="dash", zeroline=False, showline=False,
                     title_font=dict(size=11.5, color=T["muted"]))
    return fig


def show(fig, height=300, legend=False):
    st.plotly_chart(style(fig, height, legend), use_container_width=True, config={"displayModeBar": False})


def card_head(title, sub=None, legend=None):
    h = f'<p class="card-title">{title}</p>'
    if sub:
        h += f'<p class="card-sub">{sub}</p>'
    if legend:
        h += '<div class="legend">' + "".join(f'<span><i style="background:linear-gradient({mix(c, .13)},{c})"></i>{n}</span>' for n, c in legend) + "</div>"
    st.markdown(h, unsafe_allow_html=True)


def chip(value, suffix="%", good_up=True, decimals=1):
    """delta-chip.tsx: soft pill with a filled triangle; colour shows good (green) or bad (red)."""
    if value is None or pd.isna(value):
        return '<span class="chip neutral">–</span>'
    up = value >= 0
    good = up == good_up
    tri = '<svg width="8" height="8" viewBox="0 0 8 8"' + ('' if up else ' style="transform:rotate(180deg)"') + \
          '><path d="M4 1.2 L7.2 6.4 H0.8 Z" fill="currentColor"/></svg>'
    return f'<span class="chip {"up" if good else "down"}">{tri}{abs(value):.{decimals}f}{suffix}</span>'


def sparkline(series, color, w=120, h=36):
    """kpi-card.tsx sparkline: line + fading area."""
    s = np.asarray(series, dtype=float)
    if len(s) < 2:
        s = np.array([0, 0], dtype=float)
    lo, hi = s.min(), s.max()
    pts = [(i / (len(s) - 1) * w, h - ((v - lo) / ((hi - lo) or 1)) * (h - 4) - 2) for i, v in enumerate(s)]
    line = " ".join(("L" if i else "M") + f"{x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
    gid = "k" + color[1:]
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" height="36" style="flex:0 1 112px;min-width:56px;width:112px"><defs><linearGradient id="{gid}" x1="0" x2="0" y1="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity="0.22"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<path d="{line} L{w} {h} L0 {h} Z" fill="url(#{gid})"/>'
            f'<path d="{line}" fill="none" stroke="{color}" stroke-width="1.5" stroke-linejoin="round"/></svg>')


def kpi(col, ic, label, value, delta_html, caption, series, color):
    col.markdown(f"""<div class="kpi"><div class="kpi-head"><span class="kpi-ic">{icon(ic, 15)}</span>{label}</div>
      <div class="kpi-well"><div><div class="kpi-val">{value}</div><div class="kpi-cap">{delta_html}{caption}</div></div>
      {sparkline(series, color)}</div></div>""", unsafe_allow_html=True)


def hatch_track_list(rows, color=T["accent"], money=True):
    """hatch-track-list.tsx: label, value and share; gradient fill on a hatched pale track."""
    total = sum(v for _, v in rows) or 1
    hatch = f"repeating-linear-gradient(135deg, {mix(color, .86)} 0 1.3px, {mix(color, .94)} 1.3px 5px)"
    out = '<ul class="htl">'
    for name, v in rows:
        pct = v / total * 100
        meta = f"€{v/1e6:,.2f}m" if money else f"{v:,.0f}"
        out += (f'<li><div class="htl-top"><span>{name}</span><em><b>{meta}</b>{pct:.0f}%</em></div>'
                f'<div class="htl-track" style="background:{hatch}"><div class="htl-fill" style="width:{pct:.1f}%;'
                f'background:linear-gradient(90deg,{mix(color, .13)},{color});box-shadow:inset 0 0 0 1px {mix(color, .22, "#000000")}40"></div></div></li>')
    return out + "</ul>"


def ranked_list(rows, title, unit, color=T["accent"]):
    """ranked-list.tsx: the row itself is the bar."""
    mx = max(v for _, _, v in rows) or 1
    out = f'<div class="rl-head"><span>{title}</span><span>{unit}</span></div><ul class="rl">'
    for i, (code, name, v) in enumerate(rows):
        bg = mix(color, .86 if i == 0 else .93)
        out += (f'<li><span class="bg" style="width:{v/mx*100:.1f}%;background:{bg};box-shadow:inset 0 0 0 1px {mix(color, .8)}"></span>'
                f'<span class="code">{code}</span><span class="lab">{name}</span><span class="val">{v:,.0f}</span></li>')
    return out + "</ul>"


def donut(slices, caption):
    """donut.tsx: thick ring, rounded ends, 6° gaps, centre total, legend with share and value."""
    total = sum(v for _, v, _ in slices) or 1
    R, W, gap = 70, 18, 6
    start, arcs = -90.0, ""
    for name, v, c in slices:
        sweep = v / total * 360 - gap
        if sweep > 0:
            a0, a1 = np.radians(start + gap / 2), np.radians(start + gap / 2 + sweep)
            p = lambda a: f"{90 + R*np.cos(a):.2f} {90 + R*np.sin(a):.2f}"
            arcs += (f'<path d="M{p(a0)} A{R} {R} 0 {1 if sweep > 180 else 0} 1 {p(a1)}" fill="none" stroke="{c}" '
                     f'stroke-width="{W}" stroke-linecap="round"><title>{name}: {v:,}</title></path>')
        start += v / total * 360
    svg = (f'<svg viewBox="0 0 180 180" width="170" style="flex-shrink:0"><circle cx="90" cy="90" r="{R}" fill="none" stroke="{T["track"]}" stroke-width="{W}"/>'
           f'{arcs}<text x="90" y="88" text-anchor="middle" font-size="22" font-weight="500" fill="{T["ink"]}">{total:,}</text>'
           f'<text x="90" y="107" text-anchor="middle" font-size="11" fill="{T["muted"]}">{caption}</text></svg>')
    legend = "".join(f'<li><i style="background:linear-gradient({mix(c, .13)},{c})"></i><span>{n}</span>'
                     f'<em>{v/total*100:.0f}%</em><b>{v:,}</b></li>' for n, v, c in slices)
    return f'<div class="dn">{svg}<ul>{legend}</ul></div>'


def capsule_bars(values, labels, color=T["accent"], focus=None, height=260, fmt="{:,.0f}"):
    """capsule-bars.tsx: capsules in full-height pale tracks; focused bar saturated, the rest tinted."""
    values = np.asarray(values, dtype=float)
    focus = int(np.nanargmax(values)) if focus is None else focus
    mx = np.nanmax(values) * 1.08 if len(values) else 1
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[mx] * len(values), marker=dict(color=T["track_soft"], cornerradius=50),
                         hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Bar(x=labels, y=values, showlegend=False,
                         marker=dict(color=[color if i == focus else mix(color, .62) for i in range(len(values))],
                                     line=dict(color=[mix(color, .22, "#000000") if i == focus else mix(color, .7) for i in range(len(values))], width=1),
                                     pattern=dict(shape=["" if i == focus else "/" for i in range(len(values))],
                                                  fgcolor="white", fgopacity=.4, size=6, solidity=.2),
                                     cornerradius=50),
                         text=[fmt.format(v) if i == focus else "" for i, v in enumerate(values)], textposition="outside",
                         hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=.38)
    fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, mx * 1.08])
    fig.update_xaxes(showline=False)
    show(fig, height)



# ----------------------------------------------------------------------------- filters (shared)
_CARD = [0]


def card_key():
    """Unique key per bordered card so CSS can paint every card white (class st-key-card_N)."""
    _CARD[0] += 1
    return f"card_{_CARD[0]}"


def filter_bar():
    years = sorted(RAW.arrival_date_year.unique())
    segs = sorted(RAW.market_segment.unique())
    box = st.container(border=True, key="filterbar")
    box.markdown(f'<div class="filter-head">{icon("sliders", 16, T["accent"], 1.8)} Filters '
                 f'<span style="font-weight:500;text-transform:none;letter-spacing:0;color:{T["muted"]}">· apply to every analysis page</span></div>',
                 unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = box.columns([1.75, 1.0, 1.4, 1.6, 1.85], vertical_alignment="bottom")
    hotel = c1.segmented_control("Hotel", ["All", "City", "Resort"], default="All", key="f_hotel")
    year = c2.multiselect("Arrival year", years, default=[], placeholder="All years", key="f_year")
    m = c3.select_slider("Arrival months", options=MON3, value=("Jan", "Dec"), key="f_month")
    seg = c4.multiselect("Market segment", segs, default=[], placeholder="All segments", key="f_seg")
    party = c5.segmented_control("Party", ["All", "Adults", "Family"], default="All", key="f_party")
    lo, hi = MON3.index(m[0]) + 1, MON3.index(m[1]) + 1
    d = RAW[RAW.arrival_date_year.isin(year or years) & RAW.market_segment.isin(seg or segs) & RAW.arrival_month_num.between(lo, hi)]
    if hotel and hotel != "All":
        d = d[d.hotel == f"{hotel} Hotel"]
    if party and party != "All":
        d = d[d.party_type == ("Family" if party == "Family" else "Adults only")]
    return d


def monthly(d, fn):
    g = d.groupby("ym")
    return fn(g).reindex(pd.date_range(d.ym.min(), d.ym.max(), freq="MS")).fillna(0).values if len(d) else [0, 0]


def empty(d):
    if d.empty:
        st.markdown('<div class="note">No bookings match these filters. Widen the filters above.</div>', unsafe_allow_html=True)
        return True
    return False


@st.cache_data(show_spinner=False)
def raw_missing():
    if not RAW_CSV.exists():
        return pd.Series(dtype=float)
    m = pd.read_csv(RAW_CSV, low_memory=False).isna().mean() * 100
    return m[m > 0].sort_values()


def hotels_in(d):
    return [h for h in HOTEL_COLORS if h in d.hotel.unique()]


def paid_stays(d):
    return d[(d.is_canceled == 0) & (d.adr > 0)]


def hbar(series, fmt="{:.0f}%", color=None, height=260, xtitle="", xmax=None, hover="%{y}: %{x:.1f}"):
    """Horizontal bar, highest value in full accent, others tinted."""
    color = color or T["accent"]
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h",
                           marker=dict(color=[color if v == s.max() else mix(color, .65) for v in s.values],
                                       line=dict(color=mix(color, .22, "#000000"), width=.6), cornerradius=6),
                           text=[fmt.format(v) for v in s.values], textposition="outside", textfont=dict(color=T["ink"]),
                           hovertemplate=hover + "<extra></extra>", cliponaxis=False))
    fig.update_xaxes(title=xtitle, showgrid=True, gridcolor=T["grid"], griddash="dash",
                     range=[0, xmax if xmax else s.max() * 1.22])
    fig.update_yaxes(showgrid=False, type="category")
    show(fig, height)


# ----------------------------------------------------------------------------- pages
def page_overview():
    d = F
    if empty(d):
        return
    base = RAW
    c = st.columns(4)
    kpi(c[0], "calendar", "Booking volume", f"{len(d):,}",
        f'<span class="chip neutral">{len(d)/len(base)*100:.0f}%</span>', "of all bookings",
        monthly(d, lambda g: g.size()), T["accent"])
    cr, crb = d.is_canceled.mean() * 100, base.is_canceled.mean() * 100
    kpi(c[1], "x", "Cancellation rate", f"{cr:.1f}%", chip(cr - crb, " pts", good_up=False), "vs. all bookings",
        monthly(d, lambda g: g.is_canceled.mean() * 100), T["neg"])
    lost = d.revenue_lost.sum()
    kpi(c[2], "invoice", "Revenue lost (est.)", eur(lost),
        f'<span class="chip down">{lost / max(d.booking_value.sum(), 1) * 100:.0f}%</span>', "of booked value",
        monthly(d, lambda g: g.revenue_lost.sum()), T["s3"])
    p, pb = paid_stays(d).adr.mean(), paid_stays(base).adr.mean()
    kpi(c[3], "wallet", "Average daily rate", f"€{p:,.2f}" if pd.notna(p) else "–", chip((p / pb - 1) * 100), "vs. all stays",
        monthly(paid_stays(d), lambda g: g.adr.mean()), T["s2"])

    st.write("")
    left, right = st.columns([2.05, 1])
    with left.container(border=True, key=card_key()):
        card_head("Bookings by arrival month", "Stays that went ahead vs. cancelled bookings",
                  [("Stayed", T["accent"]), ("Cancelled", T["s2"])])
        m = d.groupby(["ym", "is_canceled"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m.index, y=m[0], name="Stayed", mode="lines", line=dict(color=T["accent"], width=1.8),
                                 fill="tozeroy", fillcolor=rgba(T["accent"], .10)))
        fig.add_trace(go.Scatter(x=m.index, y=m[1], name="Cancelled", mode="lines", line=dict(color=T["s2"], width=1.6, dash="dash")))
        pk = m[0].idxmax()
        fig.add_annotation(x=pk, y=m[0].max(), text=f"Peak {pk:%b %Y} · {m[0].max():,}", showarrow=False, yshift=16,
                           bgcolor=T["ink"], font=dict(color="white", size=11), borderpad=5)
        fig.update_layout(hovermode="x unified", yaxis_title="Bookings")
        show(fig, 300)
    with right.container(border=True, key=card_key()):
        card_head("Where the booked value went", "ADR × nights of every booking")
        real, lostv = d.revenue.sum(), d.revenue_lost.sum()
        st.markdown(f'<div class="big">{eur(real + lostv)}</div>' +
                    hatch_track_list([("Realised (guest stayed)", real), ("Lost to cancellations", lostv)], color=T["accent"]),
                    unsafe_allow_html=True)
        st.markdown(f'<p class="card-sub" style="margin-top:14px">Lost value is an estimate: it ignores re-sold rooms and kept '
                    f'Non Refund deposits. Excluding Non Refund bookings it is {eur(d.loc[d.deposit_type != "Non Refund", "revenue_lost"].sum())}.</p>',
                    unsafe_allow_html=True)

    a, b = st.columns([1, 1.6])
    with a.container(border=True, key=card_key()):
        card_head("Booking status", "Share of bookings by outcome")
        v = d.is_canceled.value_counts()
        st.markdown(donut([("Stayed", int(v.get(0, 0)), T["accent"]), ("Cancelled", int(v.get(1, 0)), T["s2"])], "bookings"),
                    unsafe_allow_html=True)
    with b.container(border=True, key=card_key()):
        card_head("Cancellation rate by month and hotel", "Darker cells mean more cancellations")
        h = (d.groupby(["hotel", "arrival_month_num"]).is_canceled.mean().unstack() * 100).reindex(columns=range(1, 13))
        fig = go.Figure(go.Heatmap(z=h.values, x=MON3, y=h.index, text=h.values, texttemplate="%{text:.0f}%",
                                   colorscale=[[0, mix(T["accent"], .93)], [.5, mix(T["accent"], .55)], [1, T["accent"]]],
                                   showscale=False, xgap=4, ygap=4, textfont=dict(size=11),
                                   hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>"))
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(showline=False)
        show(fig, 200)


def page_demand():
    d = F
    if empty(d):
        return
    stay = d[d.is_canceled == 0]
    if empty(stay):
        return
    hs = hotels_in(stay)
    yrs = RAW.groupby("arrival_month_num").arrival_date_year.nunique()
    if F.arrival_date_year.nunique() < RAW.arrival_date_year.nunique():
        yrs = d.groupby("arrival_month_num").arrival_date_year.nunique()
    rn = (stay.groupby(["arrival_month_num", "hotel"]).total_nights.sum().unstack().reindex(range(1, 13)).div(yrs, axis=0))
    arr = (stay.groupby(["arrival_month_num", "hotel"]).size().unstack().reindex(range(1, 13)).div(yrs, axis=0))

    c = st.columns(4)
    busiest = rn.sum(axis=1)
    kpi(c[0], "calendar", "Busiest month", MONTHS[int(busiest.idxmax()) - 1],
        f'<span class="chip neutral">{busiest.max():,.0f}</span>', "room-nights / yr", busiest.fillna(0).values, T["accent"])
    kpi(c[1], "calendar", "Quietest month", MONTHS[int(busiest.idxmin()) - 1],
        f'<span class="chip down">{(busiest.min() / busiest.max() - 1) * 100:.0f}%</span>', "vs. busiest", busiest.fillna(0).values, T["s2"])
    kpi(c[2], "layers", "Room-nights sold", f"{stay.total_nights.sum():,}",
        f'<span class="chip neutral">{len(stay):,}</span>', "stays", monthly(stay, lambda g: g.total_nights.sum()), T["pos"])
    kpi(c[3], "user", "Average stay", f"{stay.total_nights.mean():.1f} nights",
        f'<span class="chip neutral">{stay.total_guests.mean():.1f}</span>', "guests per stay",
        monthly(stay, lambda g: g.total_nights.mean()), T["s4"])
    st.write("")

    with st.container(border=True, key=card_key()):
        card_head("Average monthly demand", "Arrivals that went ahead, averaged per year (July and August appear in 3 years, other months in 2)",
                  [(h, HOTEL_COLORS[h]) for h in hs])
        fig = go.Figure()
        for h in hs:
            fig.add_trace(go.Bar(x=MON3, y=arr[h], name=h, marker=dict(color=HOTEL_COLORS[h], cornerradius=5,
                                 line=dict(color=mix(HOTEL_COLORS[h], .22, "#000000"), width=.6)),
                                 hovertemplate=h + " · %{x}: %{y:,.0f} arrivals<extra></extra>"))
            fig.add_hline(y=arr[h].mean(), line=dict(color=HOTEL_COLORS[h], dash="dot", width=1))
        fig.update_layout(barmode="group", yaxis_title="Average arrivals per month", bargap=.25)
        show(fig, 290)

    a, b = st.columns([1.5, 1])
    with a.container(border=True, key=card_key()):
        card_head("Peak, shoulder and off-peak months", "Months ranked by average room-nights in each hotel. Peak = top 4, Mid = shoulder, Off = bottom 4 (off-peak)")
        lab = rn.apply(lambda s: pd.Series(np.select([s.rank(ascending=False) <= 4, s.rank(ascending=False) >= 9],
                                                     ["Peak", "Off-peak"], "Shoulder"), index=s.index))
        z = lab.replace({"Peak": 2, "Shoulder": 1, "Off-peak": 0}).T.astype(float)
        fig = go.Figure(go.Heatmap(z=z.values, x=MON3, y=z.index, text=lab.T.replace({"Shoulder": "Mid", "Off-peak": "Off"}).values, customdata=rn.T.round(0).values,
                                   texttemplate="%{text}", textfont=dict(size=10.5),
                                   colorscale=[[0, mix(T["s2"], .8)], [.5, mix(T["accent"], .85)], [1, T["accent"]]],
                                   showscale=False, xgap=4, ygap=4,
                                   hovertemplate="%{y} · %{x}: %{text}<br>%{customdata:,.0f} room-nights per year<extra></extra>"))
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(showline=False)
        show(fig, 200)
    with b.container(border=True, key=card_key()):
        card_head("Arrivals by season", "Stays that went ahead")
        v = stay.groupby("season").size().reindex(SEASONS).fillna(0)
        capsule_bars(v.values, SEASONS, height=200)

    a, b = st.columns(2)
    with a.container(border=True, key=card_key()):
        card_head("Arrival day of the week", "Share of each hotel's arrivals", [(h, HOTEL_COLORS[h]) for h in hs])
        t = stay.groupby(["arrival_weekday", "hotel"]).size().unstack().reindex(WEEKDAYS)
        t = t / t.sum() * 100
        fig = go.Figure()
        for h in hs:
            fig.add_trace(go.Bar(x=[w[:3] for w in WEEKDAYS], y=t[h], name=h, marker=dict(color=HOTEL_COLORS[h], cornerradius=5),
                                 hovertemplate=h + " · %{x}: %{y:.1f}%<extra></extra>"))
        fig.update_layout(barmode="group", yaxis_title="% of arrivals", bargap=.3)
        show(fig, 270)
    with b.container(border=True, key=card_key()):
        card_head("Length of stay", "Histogram of nights per stay (15 = 15 or more)", [(h, HOTEL_COLORS[h]) for h in hs])
        fig = go.Figure()
        for h in hs:
            fig.add_trace(go.Histogram(x=stay.loc[stay.hotel == h, "total_nights"].clip(upper=15), name=h, histnorm="percent",
                                       xbins=dict(start=.5, end=15.5, size=1), marker=dict(color=rgba(HOTEL_COLORS[h], .75)),
                                       hovertemplate=h + ": %{y:.1f}% stay %{x} nights<extra></extra>"))
        fig.update_layout(barmode="group", xaxis=dict(title="Nights", dtick=1), yaxis_title="% of stays", bargap=.2)
        show(fig, 270)


def page_pricing():
    d = F
    paid = paid_stays(d)
    if empty(paid):
        return
    hs = hotels_in(paid)
    c = st.columns(4)
    s_adr = paid.groupby("season").adr.mean().reindex(SEASONS)
    kpi(c[0], "wallet", "ADR (paid stays)", f"€{paid.adr.mean():,.2f}",
        f'<span class="chip neutral">€{paid.adr.median():,.0f}</span>', "median", monthly(paid, lambda g: g.adr.mean()), T["accent"])
    kpi(c[1], "sparkle", "Highest-priced season", f"{s_adr.idxmax()}",
        chip((s_adr.max() / paid.adr.mean() - 1) * 100), "vs. average", s_adr.fillna(0).values, T["s3"])
    kpi(c[2], "calendar", "Lowest-priced season", f"{s_adr.idxmin()}",
        chip((s_adr.min() / paid.adr.mean() - 1) * 100), "vs. average", s_adr.fillna(0).values, T["s2"])
    rev = d.revenue.sum()
    kpi(c[3], "chart-capsule", "Realised revenue", eur(rev),
        f'<span class="chip neutral">€{rev / max(d[d.is_canceled == 0].total_nights.sum(), 1):,.0f}</span>', "per room-night",
        monthly(d, lambda g: g.revenue.sum()), T["pos"])
    st.write("")

    a, b = st.columns([1.6, 1])
    with a.container(border=True, key=card_key()):
        card_head("ADR by arrival month", "Average daily rate of paid stays (EUR per night)", [(h, HOTEL_COLORS[h]) for h in hs])
        r = paid.groupby(["arrival_month_num", "hotel"]).adr.mean().unstack().reindex(range(1, 13))
        fig = go.Figure()
        for h in hs:
            fig.add_trace(go.Scatter(x=MON3, y=r[h], name=h, mode="lines+markers",
                                     line=dict(color=HOTEL_COLORS[h], width=2, shape="spline", dash=None if h == hs[0] else "dash"),
                                     marker=dict(size=6, color="white", line=dict(color=HOTEL_COLORS[h], width=2)),
                                     fill="tozeroy" if h == hs[0] else None, fillcolor=rgba(HOTEL_COLORS[h], .08),
                                     hovertemplate=h + ": €%{y:.0f}<extra></extra>"))
        fig.update_layout(yaxis_title="EUR per night", hovermode="x unified")
        show(fig, 300)
    with b.container(border=True, key=card_key()):
        card_head("ADR spread by season", "Box plot: whiskers at 1.5 × IQR, outliers hidden", [(h, HOTEL_COLORS[h]) for h in hs])
        fig = go.Figure()
        for h in hs:
            q = paid[paid.hotel == h].groupby("season").adr.quantile([.25, .5, .75]).unstack().reindex(SEASONS).dropna()
            iqr = q[.75] - q[.25]
            mins = paid[paid.hotel == h].groupby("season").adr.min().reindex(q.index)
            maxs = paid[paid.hotel == h].groupby("season").adr.max().reindex(q.index)
            fig.add_trace(go.Box(x=list(q.index), q1=q[.25], median=q[.5], q3=q[.75],
                                 lowerfence=np.maximum(q[.25] - 1.5 * iqr, mins), upperfence=np.minimum(q[.75] + 1.5 * iqr, maxs),
                                 name=h, marker_color=HOTEL_COLORS[h], fillcolor=rgba(HOTEL_COLORS[h], .15), line=dict(width=1.4)))
        fig.update_layout(boxmode="group", xaxis=dict(categoryorder="array", categoryarray=SEASONS), yaxis_title="EUR per night")
        show(fig, 300)

    a, b = st.columns(2)
    with a.container(border=True, key=card_key()):
        card_head("ADR by reserved room type", "Bars show ADR; hover for the number of stays", [(h, HOTEL_COLORS[h]) for h in hs])
        t = paid.groupby(["reserved_room_type", "hotel"]).adr.agg(["mean", "size"]).reset_index()
        fig = go.Figure()
        for h in hs:
            q = t[(t.hotel == h) & (t["size"] >= 30)]
            fig.add_trace(go.Bar(x=q.reserved_room_type, y=q["mean"], name=h, customdata=q["size"],
                                 marker=dict(color=HOTEL_COLORS[h], cornerradius=5),
                                 hovertemplate=h + " · room %{x}: €%{y:.0f} (%{customdata:,} stays)<extra></extra>"))
        fig.update_layout(barmode="group", xaxis=dict(title="Room type (rooms with 30+ stays)", categoryorder="category ascending"), yaxis_title="EUR per night", bargap=.25)
        show(fig, 280)
    with b.container(border=True, key=card_key()):
        card_head("ADR by meal package", "Does a bigger package earn a higher rate?", [(h, HOTEL_COLORS[h]) for h in hs])
        t = paid.groupby(["meal_package", "hotel"]).adr.agg(["mean", "size"]).reset_index()
        fig = go.Figure()
        for h in hs:
            q = t[t.hotel == h].set_index("meal_package").reindex(MEALS).dropna().reset_index()
            fig.add_trace(go.Bar(x=q.meal_package, y=q["mean"], name=h, customdata=q["size"],
                                 marker=dict(color=HOTEL_COLORS[h], cornerradius=5),
                                 hovertemplate=h + " · %{x}: €%{y:.0f} (%{customdata:,} stays)<extra></extra>"))
        fig.update_layout(barmode="group", yaxis_title="EUR per night", bargap=.3)
        show(fig, 280)

    a, b = st.columns(2)
    with a.container(border=True, key=card_key()):
        card_head("Revenue by season", "Realised room revenue vs. revenue lost to cancellations (ADR × nights)",
                  [("Realised", T["accent"]), ("Lost to cancellations", T["s2"])])
        t = d.groupby("season")[["revenue", "revenue_lost"]].sum().reindex(SEASONS).fillna(0) / 1e6
        fig = go.Figure()
        fig.add_trace(go.Bar(x=SEASONS, y=t.revenue, name="Realised", marker=dict(color=T["accent"], cornerradius=5),
                             text=[f"€{v:.1f}m" for v in t.revenue], textposition="inside",
                             hovertemplate="%{x}: €%{y:.2f}m realised<extra></extra>"))
        fig.add_trace(go.Bar(x=SEASONS, y=t.revenue_lost, name="Lost", marker=dict(color=mix(T["s2"], .35), cornerradius=5),
                             text=[f"€{v:.1f}m" for v in t.revenue_lost], textposition="inside",
                             hovertemplate="%{x}: €%{y:.2f}m lost<extra></extra>"))
        fig.update_layout(barmode="stack", yaxis_title="EUR million", bargap=.35)
        show(fig, 290)
    with b.container(border=True, key=card_key()):
        card_head("Demand vs. price by month", "Bars = arrivals that went ahead (per year) · line = ADR. High demand with a low ADR points to room for higher rates",
                  [("Arrivals", mix(T["accent"], .6)), ("ADR", T["ink"])])
        yrs = d.groupby("arrival_month_num").arrival_date_year.nunique().reindex(range(1, 13))
        arr = d[d.is_canceled == 0].groupby("arrival_month_num").size().reindex(range(1, 13)) / yrs
        adr_m = paid.groupby("arrival_month_num").adr.mean().reindex(range(1, 13))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=MON3, y=arr, name="Arrivals", marker=dict(color=mix(T["accent"], .6), cornerradius=5),
                             hovertemplate="%{x}: %{y:,.0f} arrivals per year<extra></extra>"))
        fig.add_trace(go.Scatter(x=MON3, y=adr_m, name="ADR", yaxis="y2", mode="lines+markers",
                                 line=dict(color=T["ink"], width=2), marker=dict(size=7, color="white", line=dict(color=T["ink"], width=2)),
                                 hovertemplate="%{x}: ADR €%{y:.0f}<extra></extra>"))
        fig.update_layout(yaxis=dict(title="Arrivals per year"),
                          yaxis2=dict(title="ADR (EUR)", overlaying="y", side="right", showgrid=False, rangemode="tozero", tickmode="auto", tickformat=".0f"))
        show(fig, 290)

    with st.container(border=True, key=card_key()):
        hsel = st.segmented_control("Hotel for the heatmap", hs, default=hs[0], key="adr_heat_hotel_" + "_".join(hs)) or hs[0]
        q = paid[paid.hotel == hsel]
        p = q.pivot_table(index="season", columns="reserved_room_type", values="adr", aggfunc="mean").reindex(SEASONS)
        n = q.pivot_table(index="season", columns="reserved_room_type", values="adr", aggfunc="size").reindex(SEASONS)
        minn = 30 if len(q) >= 3000 else 5        # smaller samples when filters are narrow
        p = p.where(n >= minn).dropna(axis=1, how="all").dropna(axis=0, how="all")
        card_head(f"{hsel}: ADR by season and room type", f"Darker cells are higher rates; blank = fewer than {minn} stays")
        if p.empty:
            st.markdown('<div class="note">Too few paid stays for this heatmap with the current filters. Widen the filters '
                        '(for example more months or all segments).</div>', unsafe_allow_html=True)
            return
        txt = p.map(lambda v: "" if pd.isna(v) else f"€{v:.0f}")
        fig = go.Figure(go.Heatmap(z=p.values, x=[str(c) for c in p.columns], y=list(p.index), text=txt.values, texttemplate="%{text}",
                                   colorscale=[[0, mix(T["accent"], .93)], [.5, mix(T["accent"], .5)], [1, T["accent"]]],
                                   showscale=False, xgap=4, ygap=4, hovertemplate="%{y} · room %{x}: €%{z:.0f}<extra></extra>"))
        fig.update_yaxes(showgrid=False, type="category")
        fig.update_xaxes(showline=False, title="Reserved room type", type="category")
        show(fig, 230)


def page_cancellations():
    d = F
    if empty(d):
        return
    c = st.columns(4)
    cr = d.is_canceled.mean() * 100
    kpi(c[0], "x", "Cancellation rate", f"{cr:.1f}%", chip(cr - RAW.is_canceled.mean() * 100, " pts", good_up=False), "vs. all",
        monthly(d, lambda g: g.is_canceled.mean() * 100), T["neg"])
    kpi(c[1], "invoice", "Revenue lost (est.)", eur(d.revenue_lost.sum()),
        f'<span class="chip neutral">{eur(d.loc[d.deposit_type != "Non Refund", "revenue_lost"].sum())}</span>', "excl. Non Refund",
        monthly(d, lambda g: g.revenue_lost.sum()), T["s3"])
    canc = d[d.is_canceled == 1]
    kpi(c[2], "wallet", "Lost per cancellation", eur(canc.booking_value.mean()) if len(canc) else "–",
        f'<span class="chip neutral">{canc.total_nights.mean():.1f}</span>' if len(canc) else "", "nights avg",
        monthly(canc, lambda g: g.booking_value.mean()) if len(canc) else [0, 0], T["s2"])
    kpi(c[3], "calendar", "Lead time: cancelled", f"{canc.lead_time.median():.0f} days" if len(canc) else "–",
        f'<span class="chip neutral">{d[d.is_canceled == 0].lead_time.median():.0f}</span>', "days if kept (median)",
        monthly(canc, lambda g: g.lead_time.median()) if len(canc) else [0, 0], T["accent"])
    st.write("")

    with st.container(border=True, key=card_key()):
        drv = st.segmented_control("Booking characteristic", list(DRIVERS), default="Deposit type", key="drv") or "Deposit type"
        col = DRIVERS[drv]
        t = d.groupby(col, observed=True).agg(rate=("is_canceled", "mean"), n=("is_canceled", "size"),
                                              lost=("revenue_lost", "sum")).reset_index()
        t["rate"] *= 100
        t[col] = t[col].astype(str)
        if col not in ("lead_time_band", "prev_cancel_band"):
            t = t.sort_values("rate", ascending=False)
        a, b = st.columns(2)
        with a:
            card_head(f"Cancellation rate by {drv.lower()}", "Hover for the number of bookings")
            mx = t.rate.max()
            fig = go.Figure(go.Bar(x=t[col], y=t.rate, customdata=t.n,
                                   marker=dict(color=[T["accent"] if v == mx else mix(T["accent"], .62) for v in t.rate],
                                               line=dict(color=mix(T["accent"], .22, "#000000"), width=.6), cornerradius=6),
                                   text=[f"{v:.0f}%" for v in t.rate], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{x}: %{y:.1f}% of %{customdata:,} bookings<extra></extra>"))
            fig.add_hline(y=cr, line=dict(color=T["ink"], dash="dot", width=1),
                          annotation_text=f"average {cr:.0f}%", annotation_position="top right",
                          annotation_font=dict(size=11, color=T["muted"]))
            fig.update_layout(yaxis=dict(title="Cancellation rate (%)", range=[0, 112]), xaxis=dict(type="category"))
            show(fig, 290)
        with b:
            card_head(f"Revenue lost by {drv.lower()}", "Estimated ADR × nights of cancelled bookings")
            zero_share = (d.loc[d.is_canceled == 1, "adr"] == 0).mean() if d.is_canceled.any() else 1.0
            if t.lost.sum() == 0 or zero_share >= .5:
                st.markdown(f'<div class="note">Revenue lost is only {eur(t.lost.sum())} for these filters. Most cancelled bookings '
                            'here were free rooms (ADR = 0, e.g. the Complementary segment), so cancelling them '
                            'lost almost no room revenue.</div>', unsafe_allow_html=True)
            else:
                mx = t.lost.max()
                fig = go.Figure(go.Bar(x=t[col], y=t.lost / 1e6,
                                       marker=dict(color=[T["s2"] if v == mx else mix(T["s2"], .6) for v in t.lost],
                                                   line=dict(color=mix(T["s2"], .22, "#000000"), width=.6), cornerradius=6),
                                       text=[eur(v) for v in t.lost], textposition="outside", cliponaxis=False,
                                       hovertemplate="%{x}: €%{y:.2f}m<extra></extra>"))
                fig.update_layout(yaxis=dict(title="Revenue lost (EUR m)", range=[0, t.lost.max() / 1e6 * 1.2 + .01]),
                                  xaxis=dict(type="category"))
                show(fig, 290)

    a, b = st.columns([1.15, 1])
    with a.container(border=True, key=card_key()):
        hs = hotels_in(d)
        card_head("Booking further ahead, cancelling more", "Cancellation rate by lead-time band", [(h, HOTEL_COLORS[h]) for h in hs])
        r = (d.groupby(["lead_time_band", "hotel"], observed=True).is_canceled.mean() * 100).reset_index()
        fig = go.Figure()
        for h in hs:
            s = r[r.hotel == h]
            fig.add_trace(go.Scatter(x=s.lead_time_band.astype(str), y=s.is_canceled, name=h, mode="lines+markers",
                                     line=dict(color=HOTEL_COLORS[h], width=2),
                                     marker=dict(size=8, color="white", line=dict(color=HOTEL_COLORS[h], width=2)),
                                     hovertemplate=h + ": %{y:.1f}%<extra></extra>"))
        fig.update_layout(xaxis_title="Booked ahead", yaxis_title="Cancellation rate (%)", hovermode="x unified")
        show(fig, 290)
    with b.container(border=True, key=card_key()):
        card_head("Lead time distribution", "Histogram of days between booking and arrival",
                  [("Stayed", T["accent"]), ("Cancelled", T["s2"])])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=d.loc[d.is_canceled == 0, "lead_time"], name="Stayed", xbins=dict(size=15),
                                   marker=dict(color=rgba(T["accent"], .75), line=dict(color="white", width=.5))))
        fig.add_trace(go.Histogram(x=d.loc[d.is_canceled == 1, "lead_time"], name="Cancelled", xbins=dict(size=15),
                                   marker=dict(color=rgba(T["s2"], .55), line=dict(color="white", width=.5))))
        fig.update_layout(barmode="overlay", xaxis_title="Lead time (days)", yaxis_title="Bookings", bargap=.05)
        show(fig, 290)

    a, b = st.columns([1.6, 1])
    with a.container(border=True, key=card_key()):
        hs = hotels_in(d)
        card_head("Revenue lost by arrival month", "When cancellations cost the most", [(h, HOTEL_COLORS[h]) for h in hs])
        t = d.groupby(["ym", "hotel"]).revenue_lost.sum().unstack()
        fig = go.Figure()
        for h in hs:
            fig.add_trace(go.Scatter(x=t.index, y=t[h] / 1e3, name=h, mode="lines", stackgroup="one",
                                     line=dict(color=HOTEL_COLORS[h], width=1.4), fillcolor=rgba(HOTEL_COLORS[h], .25),
                                     hovertemplate=h + ": €%{y:,.0f}k<extra></extra>"))
        fig.update_layout(yaxis_title="Revenue lost (EUR thousand)", hovermode="x unified")
        show(fig, 280)
    with b.container(border=True, key=card_key()):
        card_head("Strongest links with cancellation", "Cramér's V from a chi-square test (0 = none, 1 = perfect)")
        rows = []
        for name, col in DRIVERS.items():
            ct = pd.crosstab(d[col].astype(str), d.is_canceled)
            if ct.shape[0] > 1 and ct.shape[1] > 1:
                chi2 = chi2_contingency(ct)[0]
                rows.append((name, np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))))
        if rows:
            hbar(pd.Series(dict(rows)), fmt="{:.2f}", color=T["accent"], height=280, xtitle="Cramér's V", xmax=None,
                 hover="%{y}: %{x:.3f}")
        else:
            st.caption("Not enough variation in the filtered data.")


def page_markets():
    d = F
    if empty(d):
        return
    stay = d[d.is_canceled == 0]
    g = d.groupby("country")
    ct = pd.DataFrame({"bookings": g.size(), "cancel": g.is_canceled.mean() * 100, "revenue": g.revenue.sum(),
                       "lost": g.revenue_lost.sum()})
    ct["adr"] = paid_stays(d).groupby("country").adr.mean()
    ct = ct.drop(index="Unknown", errors="ignore").sort_values("revenue", ascending=False)

    c = st.columns(4)
    intl = d.country != "PRT"
    kpi(c[0], "user", "Countries", f"{d.country.nunique():,}",
        f'<span class="chip neutral">{intl.mean()*100:.0f}%</span>', "international bookings",
        monthly(d, lambda g: g.country.nunique()), T["accent"])
    top = ct.index[0] if len(ct) else "–"
    kpi(c[1], "sparkle", "Top revenue market", COUNTRY_NAMES.get(top, top),
        f'<span class="chip neutral">{ct.revenue.iloc[0] / max(ct.revenue.sum(), 1) * 100:.0f}%</span>' if len(ct) else "",
        "of revenue", monthly(d[d.country == top], lambda g: g.revenue.sum()), T["s2"])
    fam = d[d.party_type == "Family"]
    kpi(c[2], "layers", "Family bookings", f"{len(fam) / len(d) * 100:.1f}%",
        chip(fam.is_canceled.mean() * 100 - d.is_canceled.mean() * 100, " pts", good_up=False) if len(fam) else "",
        "cancel vs. avg", monthly(d, lambda g: (g.party_type.apply(lambda x: (x == "Family").mean()))), T["s3"])
    seg = d.groupby("market_segment").revenue.sum()
    kpi(c[3], "chart-capsule", "Top revenue segment", seg.idxmax(),
        f'<span class="chip neutral">{seg.max() / max(seg.sum(), 1) * 100:.0f}%</span>', "of revenue",
        monthly(d[d.market_segment == seg.idxmax()], lambda g: g.revenue.sum()), T["pos"])
    st.write("")

    a, b = st.columns([1.7, 1])
    with a.container(border=True, key=card_key()):
        metric = st.segmented_control("Map shows", ["Revenue", "Bookings", "Cancellation rate"], default="Revenue", key="map_metric") or "Revenue"
        col = {"Revenue": "revenue", "Bookings": "bookings", "Cancellation rate": "cancel"}[metric]
        card_head(f"{metric} by guest country", "Countries with 20+ bookings · grey = no data")
        t = ct[ct.bookings >= 20].reset_index()
        fig = px.choropleth(t, locations="country", color=col, hover_name="country",
                            hover_data={"bookings": ":,", "cancel": ":.1f", "revenue": ":,.0f", "country": False},
                            color_continuous_scale=[mix(T["accent"], .92), mix(T["accent"], .55), T["accent"], mix(T["accent"], .35, "#000000")])
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth", bgcolor="rgba(0,0,0,0)",
                        landcolor=T["track"], showland=True, showcountries=True, countrycolor="white")
        fig.update_layout(coloraxis_colorbar=dict(title=None, thickness=8, len=.55, outlinewidth=0))
        fig.update_traces(marker_line_color="white", marker_line_width=.5)
        show(fig, 340)
    with b.container(border=True, key=card_key()):
        rows = [(k, COUNTRY_NAMES.get(k, k), v / 1e3) for k, v in ct.revenue.head(9).items()]
        st.markdown(ranked_list(rows, "Top countries by realised revenue", "EUR k"), unsafe_allow_html=True)

    with st.container(border=True, key=card_key()):
        minb = 300 if len(d) > 30000 else 50
        big = ct[ct.bookings >= minb].copy()
        card_head("Value vs. cancellation risk by country",
                  f"Countries with {minb}+ bookings · bubble size = bookings · dashed lines = medians · "
                  "top-left = high value, low risk",
                  [("High value, low risk", T["pos"]), ("High value, high risk", T["accent"]), ("Lower value", T["faint"])])
        if len(big) >= 3:
            xm, ym = big.cancel.median(), big.revenue.median()
            colr = np.where((big.revenue >= ym) & (big.cancel < xm), T["pos"], np.where(big.revenue >= ym, T["accent"], T["faint"]))
            fig = go.Figure(go.Scatter(
                x=big.cancel, y=big.revenue / 1e3, mode="markers+text", text=big.index, textposition="middle center",
                textfont=dict(size=10, color=T["ink"]),
                marker=dict(size=np.sqrt(big.bookings) / np.sqrt(big.bookings.max()) * 60 + 10, color=[rgba(c_, .35) for c_ in colr],
                            line=dict(color=colr, width=1.2)),
                customdata=np.stack([big.bookings, big.adr.fillna(0), [COUNTRY_NAMES.get(i, i) for i in big.index]], axis=1),
                hovertemplate="<b>%{customdata[2]}</b><br>Cancellation %{x:.1f}%<br>Revenue €%{y:,.0f}k<br>"
                              "Bookings %{customdata[0]:,}<br>ADR €%{customdata[1]:.0f}<extra></extra>"))
            fig.add_vline(x=xm, line=dict(color=T["faint"], dash="dash", width=1))
            fig.add_hline(y=ym / 1e3, line=dict(color=T["faint"], dash="dash", width=1))
            fig.update_layout(xaxis_title="Cancellation rate (%)", yaxis=dict(title="Realised revenue (EUR thousand, log)", type="log"))
            show(fig, 380)
        else:
            st.caption("Too few countries in the filtered data for this chart.")

    a, b = st.columns([1.3, 1])
    with a.container(border=True, key=card_key()):
        card_head("Market segments: volume, revenue and cancellation risk", "Revenue bar taller than the grey bar = earns more than its booking share",
                  [("Bookings", T["faint"]), ("Realised revenue", T["accent"]), ("Cancellation rate", T["s2"])])
        s = d.groupby("market_segment").agg(b=("is_canceled", "size"), r=("revenue", "sum"), c=("is_canceled", "mean"))
        s = s.assign(bs=s.b / s.b.sum() * 100, rs=s.r / max(s.r.sum(), 1) * 100).sort_values("rs", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=s.index, y=s.bs, name="Bookings", marker=dict(color=mix(T["faint"], .3), cornerradius=5),
                             hovertemplate="%{x}: %{y:.1f}% of bookings<extra></extra>"))
        fig.add_trace(go.Bar(x=s.index, y=s.rs, name="Realised revenue", marker=dict(color=T["accent"], cornerradius=5),
                             customdata=s.c * 100, hovertemplate="%{x}: %{y:.1f}% of revenue · cancel %{customdata:.0f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=s.index, y=s.c * 100, name="Cancellation rate", yaxis="y2", mode="lines+markers",
                                 line=dict(color=T["s2"], width=2), marker=dict(size=7, color="white", line=dict(color=T["s2"], width=2)),
                                 hovertemplate="%{x}: %{y:.1f}% cancelled<extra></extra>"))
        fig.update_layout(barmode="group", yaxis_title="% of total", bargap=.3,
                          yaxis2=dict(title="Cancellation rate (%)", overlaying="y", side="right", showgrid=False, range=[0, 100], tickmode="linear", dtick=20))
        show(fig, 290)
    with b.container(border=True, key=card_key()):
        card_head("Adults-only vs. family bookings", "Booking volume, value and risk")
        p = d.groupby("party_type").agg(n=("is_canceled", "size"), c=("is_canceled", "mean"), r=("revenue", "sum"))
        p["adr"] = paid_stays(d).groupby("party_type").adr.mean()
        p["nights"] = stay.groupby("party_type").total_nights.mean()
        rows = "".join(
            f'<tr><td style="padding:8px 6px;color:{T["body"]}">{lab}</td>' +
            "".join(f'<td style="padding:8px 6px;text-align:right;font-weight:500;color:{T["ink"]}">{fmt(p.loc[k, col]) if k in p.index else "–"}</td>'
                    for k in ["Adults only", "Family"]) + "</tr>"
            for lab, col, fmt in [("Bookings", "n", lambda v: f"{v:,.0f}"), ("Cancellation rate", "c", lambda v: f"{v*100:.1f}%"),
                                  ("Realised revenue", "r", eur), ("ADR (paid stays)", "adr", lambda v: f"€{v:,.0f}"),
                                  ("Average nights", "nights", lambda v: f"{v:.1f}")])
        st.markdown(f'<table style="width:100%;border-collapse:collapse;font-size:13.5px;margin-top:10px">'
                    f'<tr style="color:{T["ink"]};font-size:12.5px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;background:{T["hover"]}">'
                    f'<th style="text-align:left;padding:8px 6px">Measure</th>'
                    f'<th style="text-align:right;padding:8px 6px">Adults only</th>'
                    f'<th style="text-align:right;padding:8px 6px">Family</th></tr>'
                    f'{rows}</table>', unsafe_allow_html=True)
        v = d.party_type.value_counts()
        st.write("")
        st.markdown(hatch_track_list([(k, int(x)) for k, x in v.items()], color=T["s3"], money=False), unsafe_allow_html=True)


def page_data():
    a, b = st.columns([1, 1.4])
    with a.container(border=True, key=card_key()):
        card_head("About the dataset")
        st.markdown(
            f"""<div style="font-size:13.5px;line-height:1.7;color:{T['body']}">
            <b>Source:</b> Antonio, de Almeida &amp; Nunes (2019), <i>Hotel booking demand datasets</i>, Data in Brief 22, 41–49,
            via TidyTuesday (2020-02-11).<br><b>Scope:</b> two hotels in Portugal (City Hotel, Resort Hotel), arrivals Jul 2015 – Aug 2017.<br>
            <b>Raw:</b> 119,390 bookings × 32 variables<br><b>Clean:</b> {len(RAW):,} bookings after notebook 02
            ({119390 - len(RAW):,} removed, {(119390 - len(RAW)) / 119390 * 100:.1f}%).<br>
            <b>Revenue lost</b> = ADR × nights of cancelled bookings (estimate, upper bound).<br>
            <b>Season</b> = Winter Dec–Feb, Spring Mar–May, Summer Jun–Aug, Autumn Sep–Nov.</div>""",
            unsafe_allow_html=True)
        st.write("")
        v = RAW.hotel.value_counts()
        st.markdown(hatch_track_list([(k, int(x)) for k, x in v.items()], money=False), unsafe_allow_html=True)
    with b.container(border=True, key=card_key()):
        card_head("Cleaning log", "Every pre-processing step from notebook 02")
        if LOG.exists():
            lg = pd.read_csv(LOG)
            st.dataframe(lg[[c for c in ["step", "check", "issue", "action", "rows_removed"] if c in lg]], hide_index=True,
                         use_container_width=True, height=330)
            removed = lg.groupby("check", sort=False).rows_removed.sum()
            st.caption(" · ".join(f"{k}: {v:,} removed" for k, v in removed.items()))
    a, b = st.columns(2)
    with a.container(border=True, key=card_key()):
        card_head("Missing values in the raw data", "% of rows empty, per column (before cleaning)")
        miss = raw_missing()
        if len(miss):
            hbar(miss, fmt="{:.2f}%", color=T["s2"], height=230, xtitle="% of rows missing", xmax=110, hover="%{y}: %{x:.2f}%")
        st.caption("Fixed in notebook 02: company dropped (flag kept), agent → No agent, country → Unknown, children → 0.")
    with b.container(border=True, key=card_key()):
        card_head("Rows removed by each cleaning check", "Invalid observations, 'Undefined' labels and the extreme ADR outlier")
        if LOG.exists():
            lg = pd.read_csv(LOG)
            lg = lg[lg.rows_removed > 0]
            lab = lg.apply(lambda r: f"{r['check']}: {str(r['issue'])[:34]}", axis=1)
            hbar(pd.Series(lg.rows_removed.values, index=lab), fmt="{:,.0f}", color=T["accent"], height=230, xtitle="Rows removed",
                 hover="%{y}: %{x:,.0f} rows")
        st.caption(f"Raw 119,390 → clean {len(RAW):,} bookings. 31,998 identical rows kept and flagged (likely group bookings).")
    with st.container(border=True, key=card_key()):
        card_head("Cleaned dataset", f"{len(F):,} bookings × {F.shape[1] - 1} columns used by the dashboard (first 500 shown)")
        st.dataframe(F.drop(columns=["ym"]).head(500), hide_index=True, use_container_width=True, height=300)
        st.download_button("Download cleaned data", F.drop(columns=["ym"]).to_csv(index=False).encode(), "hotel_bookings_clean.csv",
                           "text/csv", icon=":material/download:")


# ----------------------------------------------------------------------------- navigation + layout
PAGES = {
    "Summary": [st.Page(page_overview, title="Overview", icon=":material/home:", url_path="overview", default=True)],
    "Analysis": [
        st.Page(page_demand, title="Demand & seasons", icon=":material/calendar_month:", url_path="demand"),
        st.Page(page_pricing, title="Pricing (ADR)", icon=":material/payments:", url_path="pricing"),
        st.Page(page_cancellations, title="Cancellations", icon=":material/event_busy:", url_path="cancellations"),
        st.Page(page_markets, title="Guest markets", icon=":material/public:", url_path="markets"),
    ],
    "Data": [st.Page(page_data, title="Data quality", icon=":material/folder_open:", url_path="data")],
}
HEAD = {
    "Overview": ("Booking performance overview", "Key indicators for reservation and revenue management: volume, cancellations, revenue lost and ADR."),
    "Demand & seasons": ("Demand & seasons", "When guests arrive: peak and off-peak months, seasons and weekdays, for staffing and inventory planning."),
    "Pricing (ADR)": ("Pricing (ADR)", "How the average daily rate changes by season, hotel, room type and meal package."),
    "Cancellations": ("Cancellations & revenue lost", "Which booking characteristics are linked to cancellation, and how much revenue it costs."),
    "Guest markets": ("Guest markets", "Booking volume, revenue and cancellation risk by country, market segment and party type."),
    "Data quality": ("Data quality", "Dataset source, cleaning steps and the cleaned records. Filters are not used on this page."),
}

st.logo(str(HERE / "logo.svg"), size="large", icon_image=str(HERE / "logo_mark.svg"))
pg = st.navigation(PAGES)
with st.sidebar:
    st.markdown('<div class="side-foot">Analysis of Hotel Booking Cancellation Pattern<br>'
                '2 hotels in Portugal · Jul 2015 – Aug 2017<br>Filters at the top apply to every analysis page.</div>',
                unsafe_allow_html=True)

section = next(s for s, ps in PAGES.items() if any(p.title == pg.title for p in ps))
title, sub = HEAD[pg.title]
st.markdown(f'<div class="crumb">{icon("layers", 15, T["faint"])} {section} {icon("chevron-right", 14, T["faint"])} <b>{pg.title}</b></div>'
            f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>', unsafe_allow_html=True)
F = RAW if pg.title == "Data quality" else filter_bar()   # data quality page shows the full cleaned dataset, no filters
st.write("")
pg.run()
