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

    from causalshield.ui_theme import (
        render_effects_breakdown_html,
        render_potential_outcomes_card_html,
    )

    eff_html = render_effects_breakdown_html(
        [
            {"tag": "ATE", "label": "Toàn tệp", "value": "+$7.51", "sub": "Kỳ vọng chung", "tone": "teal"},
            {"tag": "ATT · T=1", "label": "Đã gửi mã", "value": "+$4.90", "sub": "Dưới hòa vốn", "tone": "caution"},
            {"tag": "ATC · T=0", "label": "Bị bỏ quên", "value": "+$11.47", "sub": "Gấp 2.34x ATT", "tone": "positive"},
        ],
        verdict="Nhóm T=0 có sức bật cao hơn.",
    )
    assert "cs-effects-strip" in eff_html
    assert "ATC · T=0" in eff_html

    po_html = render_potential_outcomes_card_html(
        customer_id="KH_001<script>",
        segment="Persuadables",
        profile_chips=[("Chi nhánh", "CN_Quan1"), ("Đã nhận mã trước đó", "Chưa nhận (T=0)")],
        y1_text="540,000 đ",
        y0_text="180,000 đ",
        cate_text="+360,000 đ",
        ci_text="[+250,000 đ, +470,000 đ]",
        net_profit_text="+86,000 đ",
        action_label="Nên tặng Voucher",
        action_tone="positive",
    )
    assert "cs-po-card" in po_html
    assert "<script>" not in po_html
    assert "Kịch bản 1" in po_html
    assert "Kịch bản 2" in po_html

    from causalshield.ui_theme import (
        render_pilot_verdict_card_html,
        render_weekly_action_board_html,
    )

    board_html = render_weekly_action_board_html(
        [
            {"step": "VIỆC 01", "title": "Kiểm tra quầy <script>", "desc": "Doanh thu giảm mạnh", "tab_hint": "Xem chi tiết ở Tab 2", "tone": "danger"},
            {"step": "VIỆC 02", "title": "Tặng mã đúng khách", "desc": "Chỉ gửi cho nhóm mua thêm", "tab_hint": "Tải danh sách ở Tab 3", "tone": "teal"},
            {"step": "VIỆC 03", "title": "Thử nhỏ 80/20", "desc": "Giữ lại 20% khách đối chứng", "tab_hint": "Đo lãi thật ở Tab 3", "tone": "positive"},
        ]
    )
    assert "cs-action-board" in board_html
    assert "<script>" not in board_html
    assert "VIỆC 01" in board_html

    verdict_html = render_pilot_verdict_card_html(
        verdict="NÊN NHÂN RỘNG TOÀN CHUỖI",
        detail="Nhóm A vượt trội Nhóm B <script>",
        lift_text="+45,000 đ/khách",
        net_profit_text="+1,250,000 đ",
        ci_text="[+420,000 đ, +2,080,000 đ]",
        roi_text="+78.1%",
        p_val_text="0.0042",
        tone="positive",
    )
    assert "cs-pilot-verdict" in verdict_html
    assert "<script>" not in verdict_html
    assert "NÊN NHÂN RỘNG TOÀN CHUỖI" in verdict_html


