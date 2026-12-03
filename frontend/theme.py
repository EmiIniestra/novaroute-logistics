"""Visual theme for NovaRoute Logistics.

All styling lives here. Pages do not need layout changes because the CSS
styles native Streamlit components such as metrics, tables, buttons, tabs,
forms, and alerts.
"""
import streamlit as st

from html import escape

# Paleta
INK = "#0E2A2F"        # Deep teal for the sidebar
INK_SOFT = "#16393F"
CANVAS = "#F4F6F5"     # Application background
SURFACE = "#FFFFFF"
LINE = "#DCE3E0"
TEXT = "#1B2A2C"
MUTED = "#5E6F70"
SIGNAL = "#C47F0A"     # Amber accent for routes and key information
SIGNAL_SOFT = "#FBF1DC"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
    font-family: 'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif !important;
}}
.stApp {{ background: {CANVAS}; color: {TEXT}; }}

/* Hide Streamlit's automatic navigation */
[data-testid="stSidebarNav"] {{
    display: none !important;
}}

/* Subtle native header */
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}

/* Main content */
.block-container {{
    padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1280px;
}}
h1 {{ font-weight: 700; font-size: 2rem !important; letter-spacing: -0.02em; color: {INK}; }}
h2 {{ font-weight: 650; font-size: 1.35rem !important; letter-spacing: -0.01em; color: {INK};
      margin-top: 1.6rem; }}
h3 {{ font-weight: 600; font-size: 1.05rem !important; color: {INK}; }}
p, li, label, [data-testid="stMarkdownContainer"] {{ line-height: 1.55; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
hr {{ border-color: {LINE}; }}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {INK}; border-right: none; min-width: 270px;
}}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] {{ padding-top: 1.4rem; }}
[data-testid="stSidebar"] * {{ color: #D5E2E0; }}
.nr-brand {{ display:flex; align-items:center; gap:.7rem; padding:.2rem .4rem 1.2rem; }}
.nr-mark {{
    width: 34px; height: 34px; border-radius: 9px; background: {SIGNAL};
    display:flex; align-items:center; justify-content:center;
    font-weight:700; color:{INK} !important; font-size:1.05rem;
}}
.nr-name {{ font-weight:650; font-size:1.05rem; color:#FFFFFF !important; line-height:1.1; }}
.nr-sub  {{ font-size:.78rem; color:#8FA9A6 !important; margin-top:2px; }}

/* Navigation: style the radio group as a menu */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{ display:none; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .2rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: .55rem .8rem; border-radius: 8px; width: 100%;
    border-left: 3px solid transparent; transition: background .15s;
    cursor: pointer;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {INK_SOFT}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {INK_SOFT}; border-left-color: {SIGNAL};
}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
    color: #FFFFFF !important; font-weight: 600;
}}

/* Metrics */
[data-testid="stMetric"] {{
    background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px;
    padding: 1.05rem 1.2rem; border-top: 3px solid {SIGNAL};
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .86rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{
    color: {INK}; font-weight: 700; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
}}

/* Tables */
[data-testid="stDataFrame"], [data-testid="stTable"] {{
    border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; background: {SURFACE};
}}
[data-testid="stTable"] th {{
    background: {CANVAS}; color: {MUTED}; font-weight: 600; font-size: .82rem;
}}
[data-testid="stTable"] td {{ font-variant-numeric: tabular-nums; }}

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
    border-radius: 9px; font-weight: 600; padding: .55rem 1.2rem;
    border: 1px solid {LINE}; background: {SURFACE}; color: {INK};
    transition: border-color .15s, background .15s;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: {SIGNAL}; color: {INK}; background: {SIGNAL_SOFT};
}}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {{
    background: {INK}; color: #FFFFFF; border-color: {INK};
}}
.stButton > button[kind="primary"]:hover {{ background: {INK_SOFT}; color:#FFFFFF; border-color:{INK_SOFT}; }}
.stButton > button:focus-visible {{ outline: 2px solid {SIGNAL}; outline-offset: 2px; }}

/* Input fields */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
    background: {SURFACE} !important; border-radius: 9px !important;
    border-color: {LINE} !important;
}}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {{
    border-color: {SIGNAL} !important; box-shadow: 0 0 0 1px {SIGNAL};
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: .6rem 0; font-weight: 500; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {INK}; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {SIGNAL}; height: 3px; }}

/* Expanders, alerts, and forms */
[data-testid="stExpander"] {{
    border: 1px solid {LINE}; border-radius: 12px; background: {SURFACE};
}}
[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid {LINE}; }}
[data-testid="stForm"] {{
    border: 1px solid {LINE}; border-radius: 14px; background: {SURFACE}; padding: 1.4rem;
}}

/* Charts and maps */
[data-testid="stPlotlyChart"], [data-testid="stImage"] img, [data-testid="stDeckGlJsonChart"],
[data-testid="stVegaLiteChart"], iframe {{
    border-radius: 12px;
}}
[data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] {{
    background: {SURFACE}; border: 1px solid {LINE}; padding: .6rem;
}}

@media (max-width: 768px) {{
    .block-container {{ padding-top: 1.2rem; }}
    h1 {{ font-size: 1.6rem !important; }}
}}
</style>
"""


def inject_theme() -> None:
    """Apply the global stylesheet."""
    st.markdown(_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Display the application brand in the sidebar."""
    st.sidebar.markdown(
        """
        <div class="nr-brand">
            <div class="nr-mark">N</div>
            <div>
                <div class="nr-name">NovaRoute</div>
                <div class="nr-sub">Logistics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def page_header(title: str, subtitle: str = "") -> None:
    """Display a consistent page header."""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="margin-bottom: 0.3rem;">{escape(str(title))}</h1>
            <p style="color: {MUTED}; margin-top: 0;">
                {escape(str(subtitle))}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )




def info_panel(title: str, items) -> None:
    """Display an information panel with a list of items."""

    with st.container(border=True):
        st.markdown(f"**{title}**")

        if isinstance(items, str):
            st.write(items)
            return

        for name, value in items:
            if value is None:
                st.write(f"• {name}")
            else:
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.write(name)

                with col2:
                    st.write(f"**{value}**")




def route_chips(title: str, nodes: list) -> None:
    """Display a route using visual chips."""

    chips = []

    for node in nodes:
        chips.append(
            f'<span style="'
            f'background:{INK};'
            f'color:white;'
            f'padding:8px 14px;'
            f'border-radius:9px;'
            f'font-weight:600;'
            f'margin:4px;'
            f'display:inline-block;'
            f'">{escape(str(node))}</span>'
        )

    separator = (
        f'<span style="color:{SIGNAL};'
        f'font-weight:bold; padding:0 5px;"> → </span>'
    )

    html = f"""
    <div style="
        background:{SURFACE};
        border:1px solid {LINE};
        border-radius:12px;
        padding:15px;
        line-height:3;
        color:{TEXT};
    ">
        {separator.join(chips)}
    </div>
    """

    st.subheader(title)
    st.html(html)
