"""Unit tests for CausalShield Clean Light Editorial UI design system & Streamlit theme config."""

from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_streamlit_config_locks_clean_light_editorial_theme():
    cfg_path = ROOT_DIR / ".streamlit" / "config.toml"
    assert cfg_path.exists(), ".streamlit/config.toml must exist to lock Clean Light theme"
    raw = cfg_path.read_text(encoding="utf-8")
    assert 'base = "light"' in raw
    assert 'primaryColor = "#0F766E"' in raw
    assert 'backgroundColor = "#F7F8FA"' in raw
    assert 'secondaryBackgroundColor = "#FFFFFF"' in raw
    assert 'textColor = "#111827"' in raw


def test_ui_theme_exports_tokens_css_plotly_styler_and_escapes_html():
    from causalshield.ui_theme import (
        PALETTE,
        PLOTLY_CONFIG,
        get_custom_css,
        render_executive_strip_html,
        render_field_legend_grid_html,
        render_quadrant_legend_html,
        render_sme_steps_html,
        render_top_header_html,
        style_plotly_fig,
    )

    assert PALETTE["accent"] == "#0F766E"
    assert PALETTE["canvas"] == "#F7F8FA"
    assert PALETTE["surface"] == "#FFFFFF"
    assert PLOTLY_CONFIG["displayModeBar"] is False

    css = get_custom_css()
    assert "Be Vietnam Pro" in css
    assert "Montserrat" in css
    assert "JetBrains Mono" in css
    assert "tabular-nums" in css
    assert "#0F766E" in css
    assert "--cs-font-display" in css
    assert "padding-top: 4.1rem !important;" in css
    assert '[data-testid="stTab"]' in css
    assert '[role="tablist"]::after' in css
    assert ".react-aria-SelectionIndicator" in css
    assert "min-height: 52px !important;" in css

    fig = style_plotly_fig(go.Figure(), height=320)
    assert fig.layout.paper_bgcolor == "#FFFFFF"
    assert fig.layout.plot_bgcolor == "#FFFFFF"
    assert fig.layout.height == 320

    header = render_top_header_html(is_sme_mode=True, source_badge="<script>alert(1)</script>")
    assert "<script>" not in header
    assert "&lt;script&gt;" in header

    strip = render_executive_strip_html(
        [{"label": "Rủi ro", "value": "19 cảnh báo", "sub": "Báo động giả 3.92%", "tone": "danger"}]
    )
    assert "cs-exec-strip" in strip
    assert "19 cảnh báo" in strip

    legend = render_field_legend_grid_html([("Mã khách hàng ẩn danh", "household_key")])
    assert "household_key" in legend
    assert "Persuadables" in render_quadrant_legend_html()
    assert "01" in render_sme_steps_html()
