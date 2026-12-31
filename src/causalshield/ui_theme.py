"""Clean Light Editorial Design System for CausalShield (Stripe / Notion Analytics aesthetic)."""

from __future__ import annotations

import html
from typing import Any
import plotly.graph_objects as go


PALETTE: dict[str, str] = {
    "canvas": "#F7F8FA",
    "surface": "#FFFFFF",
    "surface_subtle": "#F9FAFB",
    "border": "#E5E7EB",
    "border_strong": "#D1D5DB",
    "ink": "#111827",
    "ink_secondary": "#4B5563",
    "ink_muted": "#6B7280",
    "accent": "#0F766E",
    "accent_hover": "#115E59",
    "accent_soft": "#F0FDFA",
    "accent_border": "#99F6E4",
    "positive": "#15803D",
    "positive_soft": "#F0FDF4",
    "danger": "#B91C1C",
    "danger_soft": "#FEF2F2",
    "caution": "#B45309",
    "caution_soft": "#FFFBEB",
    "neutral": "#64748B",
    "neutral_soft": "#F1F5F9",
    "grid": "#F1F5F9",
}

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
}

STRATEGY_COLORS: dict[str, str] = {
    "CausalShield": PALETTE["accent"],
    "CausalShield (DML)": PALETTE["accent"],
    "RFM": PALETTE["caution"],
    "RFM Targeting": PALETTE["caution"],
    "Predictive": "#475569",
    "Predictive Targeting": "#475569",
    "Random": "#94A3B8",
    "Random Targeting": "#94A3B8",
}

QUADRANT_COLORS: dict[str, str] = {
    "Persuadables": PALETTE["positive"],
    "Sure Things": PALETTE["caution"],
    "Lost Causes": "#94A3B8",
    "Sleeping Dogs": PALETTE["danger"],
}


def get_custom_css() -> str:
    """Return scoped Clean Light Editorial CSS for Streamlit."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Montserrat:wght@500;600;700;800&display=swap');

:root {{
    --cs-canvas: {PALETTE['canvas']};
    --cs-surface: {PALETTE['surface']};
    --cs-border: {PALETTE['border']};
    --cs-ink: {PALETTE['ink']};
    --cs-secondary: {PALETTE['ink_secondary']};
    --cs-muted: {PALETTE['ink_muted']};
    --cs-accent: {PALETTE['accent']};
    --cs-accent-hover: {PALETTE['accent_hover']};
    --cs-accent-soft: {PALETTE['accent_soft']};
    --cs-positive: {PALETTE['positive']};
    --cs-danger: {PALETTE['danger']};
    --cs-caution: {PALETTE['caution']};
    --cs-font-display: 'Montserrat', 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
    --cs-font-sans: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --cs-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}

html, body, .stApp {{
    background-color: var(--cs-canvas) !important;
    color: var(--cs-ink) !important;
    font-family: var(--cs-font-sans) !important;
    -webkit-font-smoothing: antialiased;
}}

/* Keep Streamlit fixed top chrome subtle without clipping page header */
header[data-testid="stHeader"] {{
    background-color: rgba(247, 248, 250, 0.88) !important;
    backdrop-filter: blur(6px);
}}

/* Constrain desktop width & clear fixed Streamlit 3.75rem header cleanly */
.stMainBlockContainer, .block-container {{
    max-width: 1380px !important;
    padding-top: 4.1rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}}

/* Sidebar surface */
section[data-testid="stSidebar"] {{
    background-color: var(--cs-surface) !important;
    border-right: 1px solid var(--cs-border) !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.25rem !important;
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
}}
section[data-testid="stSidebar"] div[data-testid="stMetric"] {{
    padding: 0.65rem 0.85rem !important;
    background-color: {PALETTE['surface_subtle']} !important;
}}
section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {{
    font-size: 1.18rem !important;
}}

/* Typography */
h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
    font-family: var(--cs-font-sans) !important;
    color: var(--cs-ink) !important;
    letter-spacing: -0.02em !important;
}}
p, li, label, span, div {{
    font-family: var(--cs-font-sans);
}}
code {{
    font-family: var(--cs-font-mono) !important;
    font-size: 0.82em !important;
    background: #F3F4F6 !important;
    color: #1F2937 !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 4px !important;
    padding: 0.08rem 0.34rem !important;
}}

/* Clean KPI Metric Cards with tabular figures */
div[data-testid="stMetric"] {{
    background-color: var(--cs-surface) !important;
    border: 1px solid var(--cs-border) !important;
    border-radius: 10px !important;
    padding: 0.9rem 1.05rem !important;
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03) !important;
    transition: border-color 180ms ease !important;
}}
div[data-testid="stMetric"]:hover {{
    border-color: #CBD5E1 !important;
}}
div[data-testid="stMetricLabel"] {{
    font-size: 0.80rem !important;
    font-weight: 500 !important;
    color: var(--cs-secondary) !important;
}}
div[data-testid="stMetricValue"] {{
    font-size: 1.42rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    color: var(--cs-ink) !important;
    font-variant-numeric: tabular-nums !important;
}}
div[data-testid="stMetricDelta"] {{
    font-size: 0.78rem !important;
    font-variant-numeric: tabular-nums !important;
}}

/* Prominent framed card navigation tabs (supports Streamlit 1.68 React Aria stTab + legacy BaseWeb) */
div[data-testid="stTabs"] [role="tablist"],
div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.7rem !important;
    overflow: visible !important;
    border-bottom: none !important;
    background: transparent !important;
    padding: 0.3rem 0 0.2rem 0 !important;
    margin-bottom: 0.35rem !important;
}}
div[data-testid="stTabs"] [role="tablist"]::after {{
    display: none !important;
    content: none !important;
}}
div[data-testid="stTabs"] .react-aria-SelectionIndicator,
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"],
div[data-testid="stTabs"] [role="tab"] {{
    flex: 1 1 0% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    height: auto !important;
    min-height: 52px !important;
    padding: 0.75rem 1.25rem !important;
    margin: 0 !important;
    background-color: var(--cs-surface) !important;
    border: 1.5px solid {PALETTE['border_strong']} !important;
    border-radius: 10px !important;
    color: #1F2937 !important;
    font-family: var(--cs-font-display) !important;
    font-size: 1.0rem !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(17, 24, 39, 0.05) !important;
    transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease, transform 140ms ease, box-shadow 160ms ease !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"] p,
div[data-testid="stTabs"] [role="tab"] p {{
    font-family: var(--cs-font-display) !important;
    font-size: 1.0rem !important;
    font-weight: 600 !important;
    color: #1F2937 !important;
    margin: 0 !important;
    letter-spacing: -0.01em !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"]:hover,
div[data-testid="stTabs"] [data-testid="stTab"][data-hovered],
div[data-testid="stTabs"] [role="tab"]:hover {{
    background-color: var(--cs-accent-soft) !important;
    border-color: var(--cs-accent) !important;
    color: var(--cs-accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 10px rgba(15, 118, 110, 0.10) !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"]:hover p,
div[data-testid="stTabs"] [data-testid="stTab"][data-hovered] p,
div[data-testid="stTabs"] [role="tab"]:hover p {{
    color: var(--cs-accent) !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"]:active,
div[data-testid="stTabs"] [role="tab"]:active {{
    transform: scale(0.985) !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
div[data-testid="stTabs"] [data-testid="stTab"][data-selected],
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    background-color: var(--cs-accent) !important;
    border-color: var(--cs-accent) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(15, 118, 110, 0.22) !important;
    transform: none !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
div[data-testid="stTabs"] [data-testid="stTab"][data-selected] p,
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
div[data-testid="stTabs"] [data-testid="stTab"][data-selected] span {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
}}
div[data-testid="stTabs"] [data-testid="stTab"]:focus-visible,
div[data-testid="stTabs"] [data-testid="stTab"][data-focus-visible] {{
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.22) !important;
}}

/* Tactile minimalist buttons */
.stButton > button, .stDownloadButton > button {{
    border-radius: 7px !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    padding: 0.48rem 0.95rem !important;
    border: 1px solid {PALETTE['border_strong']} !important;
    background-color: var(--cs-surface) !important;
    color: var(--cs-ink) !important;
    box-shadow: none !important;
    transition: background-color 160ms ease, border-color 160ms ease, transform 120ms ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: {PALETTE['surface_subtle']} !important;
    border-color: #9CA3AF !important;
    color: var(--cs-ink) !important;
}}
.stButton > button:active, .stDownloadButton > button:active {{
    transform: scale(0.985) !important;
}}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {{
    background-color: var(--cs-accent) !important;
    border-color: var(--cs-accent) !important;
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--cs-accent-hover) !important;
    border-color: var(--cs-accent-hover) !important;
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p {{
    color: #FFFFFF !important;
}}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.18) !important;
}}

/* Chart & Table framing */
div[data-testid="stPlotlyChart"] {{
    background-color: var(--cs-surface) !important;
    border: 1px solid var(--cs-border) !important;
    border-radius: 10px !important;
    padding: 0.5rem 0.65rem 0.3rem 0.65rem !important;
}}
div[data-testid="stDataFrame"] {{
    border: 1px solid var(--cs-border) !important;
    border-radius: 9px !important;
    overflow: hidden !important;
    background-color: var(--cs-surface) !important;
}}
div[data-testid="stExpander"] {{
    background-color: var(--cs-surface) !important;
    border: 1px solid var(--cs-border) !important;
    border-radius: 9px !important;
}}

/* Custom Top Header */
.cs-header {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
    padding-bottom: 1rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--cs-border);
}}
.cs-brand-title {{
    font-family: var(--cs-font-display) !important;
    font-size: 2.0rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--cs-ink);
    line-height: 1.15;
    margin: 0;
}}
.cs-brand-sub {{
    font-family: var(--cs-font-display) !important;
    font-size: 1.18rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #1F2937;
    margin: 0.42rem 0 0 0;
    max-width: 78ch;
    line-height: 1.45;
    text-wrap: balance;
}}
.cs-source-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 600;
    border: 1px solid var(--cs-border);
    background: var(--cs-surface);
    color: var(--cs-secondary);
    white-space: nowrap;
}}
.cs-source-pill.is-sme {{
    background: var(--cs-accent-soft);
    border-color: {PALETTE['accent_border']};
    color: var(--cs-accent);
}}
.cs-source-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--cs-muted);
    display: inline-block;
}}
.cs-source-pill.is-sme .cs-source-dot {{
    background: var(--cs-accent);
}}

/* Executive 3-card Summary Strip */
.cs-exec-strip {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.15rem;
}}
@media (max-width: 900px) {{
    .cs-exec-strip {{
        grid-template-columns: 1fr;
    }}
}}
.cs-exec-card {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-top: 3px solid var(--cs-accent);
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
}}
.cs-exec-card.tone-danger {{ border-top-color: var(--cs-danger); }}
.cs-exec-card.tone-positive {{ border-top-color: var(--cs-positive); }}
.cs-exec-card.tone-teal {{ border-top-color: var(--cs-accent); }}
.cs-exec-card.tone-neutral {{ border-top-color: {PALETTE['neutral']}; }}

.cs-exec-label {{
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--cs-muted);
    margin-bottom: 0.3rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}}
.cs-exec-tag {{
    font-family: var(--cs-font-mono);
    font-size: 0.70rem;
    font-weight: 500;
    padding: 0.1rem 0.42rem;
    border-radius: 4px;
    background: #F3F4F6;
    color: var(--cs-secondary);
}}
.cs-exec-value {{
    font-size: 1.52rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--cs-ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}}
.cs-exec-sub {{
    font-size: 0.80rem;
    color: var(--cs-secondary);
    margin-top: 0.32rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}}

/* Section Header with direct inline explanation */
.cs-sec-head {{
    margin: 0.25rem 0 0.75rem 0;
}}
.cs-sec-title {{
    font-size: 1.04rem;
    font-weight: 600;
    color: var(--cs-ink);
    letter-spacing: -0.015em;
    margin: 0;
}}
.cs-sec-note {{
    font-size: 0.83rem;
    color: var(--cs-secondary);
    margin: 0.18rem 0 0 0;
    line-height: 1.45;
}}

/* Compact Inline Variable Legend Grid (replaces blue info box) */
.cs-field-box {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin: 0.4rem 0 0.85rem 0;
}}
.cs-field-box-title {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--cs-ink);
    margin-bottom: 0.55rem;
}}
.cs-field-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.42rem 1.25rem;
}}
@media (max-width: 900px) {{
    .cs-field-grid {{
        grid-template-columns: 1fr;
    }}
}}
.cs-field-item {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.28rem 0;
    border-bottom: 1px dashed #F1F5F9;
    font-size: 0.81rem;
}}
.cs-field-item:last-child {{
    border-bottom: none;
}}
.cs-field-desc {{
    color: var(--cs-secondary);
    line-height: 1.35;
}}
.cs-field-code {{
    font-family: var(--cs-font-mono);
    font-size: 0.74rem;
    color: var(--cs-accent);
    background: var(--cs-accent-soft);
    border: 1px solid {PALETTE['accent_border']};
    border-radius: 4px;
    padding: 0.08rem 0.38rem;
    white-space: nowrap;
    flex-shrink: 0;
}}

/* Inline term chips strip (Hillstrom variables directly beside title) */
.cs-chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.35rem 0 0.85rem 0;
}}
.cs-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 6px;
    padding: 0.24rem 0.58rem;
    font-size: 0.79rem;
    color: var(--cs-secondary);
}}
.cs-chip code {{
    border: none !important;
    background: #F3F4F6 !important;
    color: var(--cs-accent) !important;
    font-size: 0.74rem !important;
    padding: 0.04rem 0.30rem !important;
}}

/* 4-Quadrant inline legend below Bar Chart */
.cs-quad-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.5rem;
    margin-top: 0.55rem;
}}
.cs-quad-item {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 8px;
    padding: 0.52rem 0.72rem;
    font-size: 0.79rem;
    line-height: 1.35;
}}
.cs-quad-head {{
    display: flex;
    align-items: center;
    gap: 0.42rem;
    font-weight: 600;
    color: var(--cs-ink);
    margin-bottom: 0.15rem;
}}
.cs-quad-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}}
.cs-quad-desc {{
    color: var(--cs-secondary);
}}

/* 3-Step Horizontal Flow Strip (Tab 5 SME) */
.cs-steps-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.4rem 0 1.05rem 0;
}}
@media (max-width: 900px) {{
    .cs-steps-grid {{
        grid-template-columns: 1fr;
    }}
}}
.cs-step-card {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
}}
.cs-step-num {{
    font-family: var(--cs-font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--cs-accent);
    background: var(--cs-accent-soft);
    border: 1px solid {PALETTE['accent_border']};
    border-radius: 4px;
    padding: 0.08rem 0.36rem;
    display: inline-block;
    margin-bottom: 0.4rem;
}}
.cs-step-title {{
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--cs-ink);
    margin-bottom: 0.22rem;
}}
.cs-step-desc {{
    font-size: 0.79rem;
    color: var(--cs-secondary);
    line-height: 1.45;
}}

/* Sidebar brand label */
.cs-sb-kicker {{
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--cs-muted);
    margin: 0 0 0.35rem 0;
}}
.cs-sb-divider {{
    height: 1px;
    background: var(--cs-border);
    margin: 0.9rem 0;
}}

/* Causal Discovery Summary Strip (Tab 2) */
.cs-disc-strip {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin: 0.35rem 0 0.75rem 0;
}}
.cs-disc-cards {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.8rem;
}}
@media (max-width: 900px) {{
    .cs-disc-cards {{
        grid-template-columns: 1fr;
    }}
}}
.cs-disc-item {{
    padding-right: 0.6rem;
    border-right: 1px solid #F1F5F9;
}}
.cs-disc-item:last-child {{
    border-right: none;
    padding-right: 0;
}}
.cs-disc-kicker {{
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--cs-muted);
    margin-bottom: 0.18rem;
}}
.cs-disc-val {{
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--cs-ink);
    font-variant-numeric: tabular-nums;
}}
.cs-disc-sub {{
    font-size: 0.77rem;
    color: var(--cs-secondary);
    margin-top: 0.14rem;
    line-height: 1.35;
}}
.cs-disc-note {{
    margin-top: 0.65rem;
    padding-top: 0.55rem;
    border-top: 1px dashed #E5E7EB;
    font-size: 0.77rem;
    color: var(--cs-secondary);
    line-height: 1.45;
}}

/* ATE / ATT / ATC Breakdown Strip (Tab 2) */
.cs-effects-strip {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    margin: 0.35rem 0 1.05rem 0;
}}
.cs-effects-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
}}
@media (max-width: 900px) {{
    .cs-effects-grid {{
        grid-template-columns: 1fr;
    }}
}}
.cs-eff-card {{
    background: {PALETTE['surface_subtle']};
    border: 1px solid var(--cs-border);
    border-top: 3px solid var(--cs-accent);
    border-radius: 9px;
    padding: 0.82rem 0.95rem;
}}
.cs-eff-card.tone-teal {{ border-top-color: var(--cs-accent); }}
.cs-eff-card.tone-positive {{ border-top-color: var(--cs-positive); }}
.cs-eff-card.tone-caution {{ border-top-color: var(--cs-caution); }}
.cs-eff-card.tone-danger {{ border-top-color: var(--cs-danger); }}
.cs-eff-card.tone-neutral {{ border-top-color: {PALETTE['neutral']}; }}
.cs-eff-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.28rem;
}}
.cs-eff-label {{
    font-size: 0.80rem;
    font-weight: 600;
    color: var(--cs-secondary);
}}
.cs-eff-tag {{
    font-family: var(--cs-font-mono);
    font-size: 0.70rem;
    font-weight: 600;
    padding: 0.10rem 0.42rem;
    border-radius: 4px;
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    color: var(--cs-ink);
    white-space: nowrap;
}}
.cs-eff-val {{
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--cs-ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}}
.cs-eff-sub {{
    font-size: 0.78rem;
    color: var(--cs-secondary);
    margin-top: 0.28rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}}
.cs-eff-verdict {{
    margin-top: 0.75rem;
    padding-top: 0.62rem;
    border-top: 1px dashed #E5E7EB;
    font-size: 0.80rem;
    color: var(--cs-ink);
    line-height: 1.45;
}}

/* Individual Potential Outcomes Inspector Card (Tab 3: Scenario 1 vs Scenario 2 -> ITE ≈ CATE) */
.cs-po-card {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 10px;
    padding: 1.0rem 1.15rem;
    margin: 0.45rem 0 1.05rem 0;
}}
.cs-po-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #F1F5F9;
}}
.cs-po-title-wrap {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}}
.cs-po-id {{
    font-family: var(--cs-font-display);
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--cs-ink);
}}
.cs-po-seg-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: {PALETTE['surface_subtle']};
    border: 1px solid var(--cs-border);
    color: var(--cs-ink);
}}
.cs-po-action {{
    display: inline-flex;
    align-items: center;
    padding: 0.24rem 0.70rem;
    border-radius: 6px;
    font-size: 0.79rem;
    font-weight: 600;
    border: 1px solid var(--cs-border);
}}
.cs-po-action.tone-positive {{
    background: {PALETTE['positive_soft']};
    border-color: #BBF7D0;
    color: var(--cs-positive);
}}
.cs-po-action.tone-caution {{
    background: {PALETTE['caution_soft']};
    border-color: #FDE68A;
    color: var(--cs-caution);
}}
.cs-po-action.tone-danger {{
    background: {PALETTE['danger_soft']};
    border-color: #FECACA;
    color: var(--cs-danger);
}}
.cs-po-action.tone-neutral {{
    background: {PALETTE['neutral_soft']};
    border-color: #CBD5E1;
    color: {PALETTE['neutral']};
}}
.cs-po-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin: 0.65rem 0 0.85rem 0;
}}
.cs-po-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    background: {PALETTE['surface_subtle']};
    border: 1px solid var(--cs-border);
    border-radius: 6px;
    padding: 0.20rem 0.52rem;
    font-size: 0.77rem;
    color: var(--cs-secondary);
    font-variant-numeric: tabular-nums;
}}
.cs-po-chip strong {{
    color: var(--cs-ink);
    font-weight: 600;
}}
.cs-po-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.8rem;
}}
@media (max-width: 900px) {{
    .cs-po-grid {{
        grid-template-columns: 1fr;
    }}
}}
.cs-po-box {{
    background: {PALETTE['surface_subtle']};
    border: 1px solid var(--cs-border);
    border-radius: 9px;
    padding: 0.82rem 0.95rem;
}}
.cs-po-box.is-s1 {{
    border-top: 3px solid var(--cs-accent);
}}
.cs-po-box.is-s2 {{
    border-top: 3px solid {PALETTE['neutral']};
}}
.cs-po-box.is-delta {{
    background: var(--cs-accent-soft);
    border-color: {PALETTE['accent_border']};
    border-top: 3px solid var(--cs-accent);
}}
.cs-po-kicker {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--cs-secondary);
    margin-bottom: 0.24rem;
}}
.cs-po-val {{
    font-size: 1.38rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--cs-ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}}
.cs-po-sub {{
    font-size: 0.77rem;
    color: var(--cs-secondary);
    margin-top: 0.26rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}}
.cs-po-foot {{
    margin-top: 0.72rem;
    padding-top: 0.55rem;
    border-top: 1px dashed #E5E7EB;
    font-size: 0.76rem;
    color: var(--cs-muted);
    line-height: 1.45;
}}

/* Weekly 3-Action Board (Tab 1 SME Executive Summary) */
.cs-action-board {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.45rem 0 1.0rem 0;
}}
@media (max-width: 900px) {{
    .cs-action-board {{
        grid-template-columns: 1fr;
    }}
}}
.cs-action-item {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-left: 3.5px solid var(--cs-accent);
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.cs-action-item.tone-danger {{ border-left-color: var(--cs-danger); }}
.cs-action-item.tone-teal {{ border-left-color: var(--cs-accent); }}
.cs-action-item.tone-positive {{ border-left-color: var(--cs-positive); }}
.cs-action-item.tone-caution {{ border-left-color: var(--cs-caution); }}
.cs-action-step {{
    font-family: var(--cs-font-mono);
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--cs-accent);
    background: var(--cs-accent-soft);
    border: 1px solid {PALETTE['accent_border']};
    border-radius: 4px;
    padding: 0.08rem 0.40rem;
    display: inline-block;
    margin-bottom: 0.45rem;
}}
.cs-action-item.tone-danger .cs-action-step {{
    color: var(--cs-danger);
    background: {PALETTE['danger_soft']};
    border-color: #FECACA;
}}
.cs-action-item.tone-positive .cs-action-step {{
    color: var(--cs-positive);
    background: {PALETTE['positive_soft']};
    border-color: #BBF7D0;
}}
.cs-action-title {{
    font-size: 0.93rem;
    font-weight: 700;
    color: var(--cs-ink);
    margin-bottom: 0.28rem;
    line-height: 1.35;
}}
.cs-action-desc {{
    font-size: 0.81rem;
    color: var(--cs-secondary);
    line-height: 1.48;
    margin-bottom: 0.55rem;
}}
.cs-action-hint {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--cs-accent);
    padding-top: 0.45rem;
    border-top: 1px dashed #E5E7EB;
}}

/* Closed-Loop Pilot 80/20 Realized ROI Verdict Card (Tab 3) */
.cs-pilot-verdict {{
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-top: 3.5px solid var(--cs-accent);
    border-radius: 10px;
    padding: 1.0rem 1.15rem;
    margin: 0.6rem 0 0.95rem 0;
}}
.cs-pilot-verdict.tone-positive {{ border-top-color: var(--cs-positive); }}
.cs-pilot-verdict.tone-caution {{ border-top-color: var(--cs-caution); }}
.cs-pilot-verdict.tone-danger {{ border-top-color: var(--cs-danger); }}
.cs-pv-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-bottom: 0.65rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #F1F5F9;
}}
.cs-pv-title {{
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--cs-ink);
}}
.cs-pv-badge {{
    font-family: var(--cs-font-display);
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.24rem 0.72rem;
    border-radius: 6px;
    border: 1px solid var(--cs-border);
}}
.cs-pv-badge.tone-positive {{
    background: {PALETTE['positive_soft']};
    border-color: #BBF7D0;
    color: var(--cs-positive);
}}
.cs-pv-badge.tone-caution {{
    background: {PALETTE['caution_soft']};
    border-color: #FDE68A;
    color: var(--cs-caution);
}}
.cs-pv-badge.tone-danger {{
    background: {PALETTE['danger_soft']};
    border-color: #FECACA;
    color: var(--cs-danger);
}}
.cs-pv-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}}
@media (max-width: 900px) {{
    .cs-pv-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}
.cs-pv-tile {{
    background: {PALETTE['surface_subtle']};
    border: 1px solid var(--cs-border);
    border-radius: 8px;
    padding: 0.68rem 0.82rem;
}}
.cs-pv-kicker {{
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--cs-muted);
    margin-bottom: 0.18rem;
}}
.cs-pv-val {{
    font-size: 1.16rem;
    font-weight: 700;
    color: var(--cs-ink);
    font-variant-numeric: tabular-nums;
}}
.cs-pv-detail {{
    font-size: 0.81rem;
    color: var(--cs-secondary);
    line-height: 1.48;
    padding-top: 0.5rem;
    border-top: 1px dashed #E5E7EB;
}}
</style>
"""


def style_plotly_fig(
    fig: go.Figure,
    height: int | None = None,
    show_legend: bool = True,
    margin_t: int | None = None,
    margin_b: int = 24,
) -> go.Figure:
    """Apply consistent Clean Light Editorial styling to any Plotly figure without title/legend overlap."""
    has_title = bool(getattr(fig.layout.title, "text", None))
    if margin_t is None:
        if has_title and show_legend:
            eff_margin_t = 72
        elif has_title or show_legend:
            eff_margin_t = 48
        else:
            eff_margin_t = 24
    else:
        eff_margin_t = margin_t

    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": PALETTE["surface"],
        "plot_bgcolor": PALETTE["surface"],
        "font": dict(
            family="Be Vietnam Pro, -apple-system, BlinkMacSystemFont, sans-serif",
            size=12,
            color=PALETTE["ink"],
        ),
        "title": dict(
            font=dict(size=13.5, color=PALETTE["ink"]),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        "hoverlabel": dict(
            bgcolor=PALETTE["surface"],
            bordercolor=PALETTE["border_strong"],
            font=dict(size=12, color=PALETTE["ink"]),
        ),
        "showlegend": show_legend,
        "legend": dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=11, color=PALETTE["ink_secondary"]),
            title=dict(text=""),
        ),
        "margin": dict(l=16, r=16, t=eff_margin_t, b=margin_b),
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["border"],
        tickfont=dict(size=11, color=PALETTE["ink_muted"]),
        title_font=dict(size=11.5, color=PALETTE["ink_secondary"]),
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        linecolor=PALETTE["border"],
        tickfont=dict(size=11, color=PALETTE["ink_muted"]),
        title_font=dict(size=11.5, color=PALETTE["ink_secondary"]),
        zeroline=False,
    )
    return fig


def render_top_header_html(is_sme_mode: bool, source_badge: str) -> str:
    """Render minimalist top bar with brand name, 1-line subtitle, and active data source pill."""
    safe_badge = html.escape(source_badge)
    cls = "cs-source-pill is-sme" if is_sme_mode else "cs-source-pill"
    return (
        '<div class="cs-header">'
        "<div>"
        '<div class="cs-brand-title">CausalShield</div>'
        '<p class="cs-brand-sub">Trí tuệ nhân quả giúp doanh nghiệp SME tối ưu ngân sách khuyến mãi và cảnh báo sớm sụt giảm doanh số có kiểm chứng trên dữ liệu POS sẵn có.</p>'
        "</div>"
        f'<div class="{cls}"><span class="cs-source-dot"></span>{safe_badge}</div>'
        "</div>"
    )


def render_executive_strip_html(cards: list[dict[str, str]]) -> str:
    """Render the 3-card Executive Decision Strip at the top of the workspace."""
    parts = ['<div class="cs-exec-strip">']
    for card in cards:
        tone = html.escape(card.get("tone", "teal"))
        label = html.escape(card.get("label", ""))
        tag = html.escape(card.get("tag", ""))
        value = html.escape(card.get("value", ""))
        sub = html.escape(card.get("sub", ""))
        tag_html = f'<span class="cs-exec-tag">{tag}</span>' if tag else ""
        parts.append(
            f'<div class="cs-exec-card tone-{tone}">'
            f'<div class="cs-exec-label"><span>{label}</span>{tag_html}</div>'
            f'<div class="cs-exec-value">{value}</div>'
            f'<div class="cs-exec-sub">{sub}</div>'
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def render_section_header_html(title: str, inline_note: str) -> str:
    """Render a crisp section title with concise 1-line annotation right underneath."""
    safe_title = html.escape(title)
    safe_note = html.escape(inline_note)
    return (
        '<div class="cs-sec-head">'
        f'<div class="cs-sec-title">{safe_title}</div>'
        f'<p class="cs-sec-note">{safe_note}</p>'
        "</div>"
    )


def render_field_legend_grid_html(items: list[tuple[str, str]], title: str | None = None) -> str:
    """Render a compact 2-column white card placing plain Vietnamese labels directly next to column codes."""
    title_html = f'<div class="cs-field-box-title">{html.escape(title)}</div>' if title else ""
    rows = []
    for desc, code in items:
        rows.append(
            '<div class="cs-field-item">'
            f'<span class="cs-field-desc">{html.escape(desc)}</span>'
            f'<span class="cs-field-code">{html.escape(code)}</span>'
            "</div>"
        )
    return f'<div class="cs-field-box">{title_html}<div class="cs-field-grid">{"".join(rows)}</div></div>'


def render_inline_term_chips_html(items: list[tuple[str, str]]) -> str:
    """Render compact inline chips pairing plain-Vietnamese meaning right beside each variable code."""
    chips = [
        f'<span class="cs-chip">{html.escape(desc)} <code>{html.escape(code)}</code></span>'
        for desc, code in items
    ]
    return f'<div class="cs-chip-row">{"".join(chips)}</div>'


def render_quadrant_legend_html() -> str:
    """Render 4 color-matched behavioral quadrant definitions directly under the segment bar chart."""
    quads = [
        ("Khách cần kích cầu — Nên tặng mã (Persuadables)", QUADRANT_COLORS["Persuadables"], "Chỉ mua thêm khi có mã giảm giá — Tập trung ngân sách vào nhóm này để thu thêm lợi nhuận."),
        ("Khách quen vốn tự mua — Đừng tốn mã (Sure Things)", QUADRANT_COLORS["Sure Things"], "Không tặng mã vẫn ghé mua đều — Giữ lại voucher để không mất oan biên lợi nhuận."),
        ("Khách khó quay lại — Không ưu tiên (Lost Causes)", QUADRANT_COLORS["Lost Causes"], "Tặng mã vẫn khó phát sinh đơn mới — Bỏ qua để tránh lãng phí ngân sách."),
        ("Khách nhạy cảm quảng cáo — Chặn gửi tin (Sleeping Dogs)", QUADRANT_COLORS["Sleeping Dogs"], "Nhận tin khuyến mãi dồn dập dễ khó chịu và giảm mua — Đưa vào danh sách chặn gửi."),
    ]
    cells = []
    for name, color, desc in quads:
        cells.append(
            '<div class="cs-quad-item">'
            f'<div class="cs-quad-head"><span class="cs-quad-dot" style="background:{color};"></span>{html.escape(name)}</div>'
            f'<div class="cs-quad-desc">{html.escape(desc)}</div>'
            "</div>"
        )
    return f'<div class="cs-quad-grid">{"".join(cells)}</div>'


def render_sme_steps_html() -> str:
    """Render minimalist 3-step horizontal workflow for SME CSV self-serve onboarding."""
    steps = [
        ("01", "Xuất 2 file sẵn có từ KiotViet / Sapo", "Chỉ cần File Hóa đơn (Mã khách/SĐT, Ngày mua, Thành tiền) và File Khách đã gửi mã đợt trước — hệ thống tự nhận diện tên cột Tiếng Việt."),
        ("02", "Tự tách nhóm so sánh & Mã hóa SĐT", "Khách chưa nhận mã đợt trước tự làm nhóm đối chứng để so sánh công bằng; số điện thoại được băm bảo mật SHA-256 ngay trên bộ nhớ."),
        ("03", "Nhận danh sách phát mã & Đo lãi thật 80/20", "Tải ngay danh sách khách nên tặng mã, giữ lại 20% khách đối chứng để chạy thử 2–4 tuần rồi nạp hóa đơn mới vào đo lãi tiền thật."),
    ]
    cards = []
    for num, title, desc in steps:
        cards.append(
            '<div class="cs-step-card">'
            f'<div class="cs-step-num">{html.escape(num)}</div>'
            f'<div class="cs-step-title">{html.escape(title)}</div>'
            f'<div class="cs-step-desc">{html.escape(desc)}</div>'
            "</div>"
        )
    return f'<div class="cs-steps-grid">{"".join(cards)}</div>'


def render_discovery_strip_html(cards: list[dict[str, str]], method_note: str) -> str:
    """Render compact 3-column Causal Discovery summary & LiNGAM methodological safeguard note."""
    items = []
    for c in cards:
        items.append(
            '<div class="cs-disc-item">'
            f'<div class="cs-disc-kicker">{html.escape(c.get("label", ""))}</div>'
            f'<div class="cs-disc-val">{html.escape(c.get("value", ""))}</div>'
            f'<div class="cs-disc-sub">{html.escape(c.get("sub", ""))}</div>'
            "</div>"
        )
    return (
        '<div class="cs-disc-strip">'
        f'<div class="cs-disc-cards">{"".join(items)}</div>'
        f'<div class="cs-disc-note">{html.escape(method_note)}</div>'
        "</div>"
    )


def render_effects_breakdown_html(cards: list[dict[str, str]], verdict: str) -> str:
    """Render the 3-card Potential Outcomes effect breakdown strip (ATE / ATT / ATC) plus managerial verdict."""
    blocks = []
    for card in cards:
        tone = html.escape(card.get("tone", "teal"))
        tag = html.escape(card.get("tag", ""))
        label = html.escape(card.get("label", ""))
        val = html.escape(card.get("value", ""))
        sub = html.escape(card.get("sub", ""))
        tag_html = f'<span class="cs-eff-tag">{tag}</span>' if tag else ""
        blocks.append(
            f'<div class="cs-eff-card tone-{tone}">'
            f'<div class="cs-eff-head"><span class="cs-eff-label">{label}</span>{tag_html}</div>'
            f'<div class="cs-eff-val">{val}</div>'
            f'<div class="cs-eff-sub">{sub}</div>'
            "</div>"
        )
    return (
        '<div class="cs-effects-strip">'
        f'<div class="cs-effects-grid">{"".join(blocks)}</div>'
        f'<div class="cs-eff-verdict"><strong>Kết luận kiểm toán chiến dịch:</strong> {html.escape(verdict)}</div>'
        "</div>"
    )


def render_potential_outcomes_card_html(
    customer_id: str,
    segment: str,
    profile_chips: list[tuple[str, str]],
    y1_text: str,
    y0_text: str,
    cate_text: str,
    ci_text: str,
    net_profit_text: str,
    action_label: str,
    action_tone: str = "positive",
) -> str:
    """Render the side-by-side 2-scenario Individual Potential Outcomes Inspector card (Y(1) vs Y(0) -> CATE ≈ ITE)."""
    seg_color = QUADRANT_COLORS.get(segment, PALETTE["neutral"])
    safe_id = html.escape(customer_id)
    safe_seg = html.escape(segment)
    safe_action = html.escape(action_label)
    safe_tone = html.escape(action_tone)

    chips_html = "".join(
        f'<span class="cs-po-chip">{html.escape(k)}: <strong>{html.escape(v)}</strong></span>'
        for k, v in profile_chips
    )

    return (
        '<div class="cs-po-card">'
        '<div class="cs-po-header">'
        '<div class="cs-po-title-wrap">'
        f'<span class="cs-po-id">{safe_id}</span>'
        f'<span class="cs-po-seg-pill"><span class="cs-quad-dot" style="background:{seg_color};"></span>{safe_seg}</span>'
        "</div>"
        f'<span class="cs-po-action tone-{safe_tone}">{safe_action}</span>'
        "</div>"
        f'<div class="cs-po-chips">{chips_html}</div>'
        '<div class="cs-po-grid">'
        '<div class="cs-po-box is-s1">'
        '<div class="cs-po-kicker">Kịch bản 1 — Nếu GỬI voucher · Ŷ₁ = E[Y(1) | x]</div>'
        f'<div class="cs-po-val">{html.escape(y1_text)}</div>'
        '<div class="cs-po-sub">Doanh số dự kiến sau chiến dịch khi khách này nhận được mã khuyến mãi.</div>'
        "</div>"
        '<div class="cs-po-box is-s2">'
        '<div class="cs-po-kicker">Kịch bản 2 — Giả định KHÔNG gửi · Ŷ₀ = E[Y(0) | x]</div>'
        f'<div class="cs-po-val">{html.escape(y0_text)}</div>'
        '<div class="cs-po-sub">Sức mua tự nhiên của chính khách này nếu doanh nghiệp không phát mã.</div>'
        "</div>"
        '<div class="cs-po-box is-delta">'
        '<div class="cs-po-kicker">Gửi mã cho khách này có thêm doanh số &amp; lợi nhuận không? · CATE ≈ Ŷ₁ − Ŷ₀</div>'
        f'<div class="cs-po-val">{html.escape(cate_text)}</div>'
        f'<div class="cs-po-sub">Ước tính lãi ròng thêm: <strong>{html.escape(net_profit_text)}</strong> · Khoảng tin cậy 90%: <strong>{html.escape(ci_text)}</strong></div>'
        "</div>"
        "</div>"
        '<div class="cs-po-foot">'
        "Ước tính trước chiến dịch: ngoài thực tế chỉ quan sát được 1 trong 2 kịch bản trên cùng một khách hàng; "
        "CausalShield ước lượng mức mua thêm nhờ mã để trả lời thẳng câu hỏi gửi ưu đãi cho khách này có mang lại thêm lợi nhuận hay không."
        "</div>"
        "</div>"
    )


def render_weekly_action_board_html(actions: list[dict[str, str]]) -> str:
    """Render the 3-card plain-Vietnamese Weekly Action Board on Tab 1 for SME owners."""
    cards = []
    for item in actions:
        tone = html.escape(item.get("tone", "teal"))
        step = html.escape(item.get("step", ""))
        title = html.escape(item.get("title", ""))
        desc = html.escape(item.get("desc", ""))
        hint = html.escape(item.get("tab_hint", ""))
        cards.append(
            f'<div class="cs-action-item tone-{tone}">'
            "<div>"
            f'<span class="cs-action-step">{step}</span>'
            f'<div class="cs-action-title">{title}</div>'
            f'<div class="cs-action-desc">{desc}</div>'
            "</div>"
            f'<div class="cs-action-hint">{hint}</div>'
            "</div>"
        )
    return f'<div class="cs-action-board">{"".join(cards)}</div>'


def render_pilot_verdict_card_html(
    verdict: str,
    detail: str,
    lift_text: str,
    net_profit_text: str,
    ci_text: str,
    roi_text: str,
    p_val_text: str,
    tone: str = "positive",
) -> str:
    """Render the Closed-Loop 80/20 Pilot Realized ROI scorecard on Tab 3."""
    safe_tone = html.escape(tone)
    return (
        f'<div class="cs-pilot-verdict tone-{safe_tone}">'
        '<div class="cs-pv-head">'
        '<div class="cs-pv-title">Kết quả Đo Lãi Tiền Thật sau Thử nghiệm Thực địa 80/20 (Nhóm A Nhận mã vs. Nhóm B Đối chứng)</div>'
        f'<span class="cs-pv-badge tone-{safe_tone}">{html.escape(verdict)}</span>'
        "</div>"
        '<div class="cs-pv-grid">'
        '<div class="cs-pv-tile">'
        '<div class="cs-pv-kicker">Doanh thu tăng thêm thật / khách</div>'
        f'<div class="cs-pv-val">{html.escape(lift_text)}</div>'
        "</div>"
        '<div class="cs-pv-tile">'
        '<div class="cs-pv-kicker">Lợi nhuận ròng tiền thật thu về</div>'
        f'<div class="cs-pv-val">{html.escape(net_profit_text)}</div>'
        "</div>"
        '<div class="cs-pv-tile">'
        '<div class="cs-pv-kicker">Khoảng tin cậy 95% (Bootstrap)</div>'
        f'<div class="cs-pv-val">{html.escape(ci_text)}</div>'
        "</div>"
        '<div class="cs-pv-tile">'
        '<div class="cs-pv-kicker">Tỷ suất ROI thực tế &amp; p-value</div>'
        f'<div class="cs-pv-val">{html.escape(roi_text)} · p={html.escape(p_val_text)}</div>'
        "</div>"
        "</div>"
        f'<div class="cs-pv-detail">{html.escape(detail)}</div>'
        "</div>"
    )

