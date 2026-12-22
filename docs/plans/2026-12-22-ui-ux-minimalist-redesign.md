# CausalShield Clean Light Editorial UI/UX Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` + `superpowers:test-driven-development` + `superpowers:verification-before-completion` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign the CausalShield 5-tab Streamlit web application into a refined Clean Light Editorial analytics interface (Stripe / Notion Analytics style) with a 3-card Executive Summary Strip, zero `st.info` blue boxes, inline term annotations directly beside metrics/variables/charts, unified Plotly styling, and locked light theme with a single Deep Teal (`#0F766E`) accent.

**Architecture:** Lock Streamlit's light theme in `.streamlit/config.toml`; centralize palette tokens, `Be Vietnam Pro` + `JetBrains Mono` typography, scoped CSS, unified Plotly layout helper, and semantic HTML micro-components inside `src/causalshield/ui_theme.py` (automatically hot-reload synced by `_sync_local_package`); refactor `app/streamlit_app.py` to consume `ui_theme`, remove all `st.info` boxes and decorative emojis, and add direct inline annotations (`help=` tooltips, inline variable chips, 4-quadrant bar legend, 3-step SME flow).

**Tech Stack:** Python 3.12+, Streamlit `>=1.50.0`, Plotly `>=5.22.0`, `pytest` (`streamlit.testing.v1.AppTest`).

**Spec:** [2026-12-22-ui-ux-minimalist-redesign.md](file:///c:/Doanchuyennganh/test/causalshield/docs/specs/2026-12-22-ui-ux-minimalist-redesign.md)

## Global Constraints
- Theme locked to Clean Light: canvas `#F7F8FA`, surface `#FFFFFF`, border `#E5E7EB`, ink `#111827`, single brand accent `#0F766E`.
- Semantic colors (`#15803D`, `#B91C1C`, `#B45309`, `#64748B`) used strictly for data meaning (profit/loss, alerts, behavioral quadrants, SMD balance).
- Zero `st.info(...)` callout boxes across all 5 tabs and sidebar (`len(at.info) == 0`).
- Zero decorative emojis in page title, tabs, headings, buttons, and sidebar labels.
- Preserve all existing widget keys and test contracts (`active_data_source`, `btn_sme_demo`, `tab3_cluster`, `tab3_cluster_sme`, `handoff_tab1_to_tab3`, `"Tab 3"` handoff button label, `"Nhóm Đối chứng tự nhiên"` success message, all 16 Vietnamese field annotations).
- `Be Vietnam Pro` + `JetBrains Mono` with `font-variant-numeric: tabular-nums` so Vietnamese diacritics and financial figures align cleanly.

## Review Focus
- Dark-mode browser override: `.streamlit/config.toml` MUST explicitly set `base = "light"` so user OS dark mode never breaks contrast against white cards or custom CSS.
- XSS / HTML safety in custom components: all dynamic text passed to HTML helpers (`source_badge`, KPI values, inline notes) MUST be escaped with `html.escape()`.
- Missing forecast in SME short-history mode (`< 8` weeks): Executive Strip Card 1 MUST gracefully show `"Cần ≥ 8 tuần"` instead of crashing on empty `fc_metrics`.
- Plotly chart modebar & background mismatch: every `st.plotly_chart` MUST apply `style_plotly_fig(...)` and pass `config=PLOTLY_CONFIG` so white cards and charts blend seamlessly with no floating clutter icons.
- Filter/tab state handoff: Tab 1 -> Tab 3 handoff button MUST keep `"Tab 3"` in its label and update `cluster_state_key` / `dept_state_key` cleanly in both Benchmark and SME modes.

---

### Task 1: Design System Config & Theme Module (`ui_theme.py` + `.streamlit/config.toml`)

**Files:**
- Create: `.streamlit/config.toml`
- Create: `src/causalshield/ui_theme.py`
- Test: `tests/test_ui_theme.py`

**Interfaces:**
- Produces:
  - `PALETTE: dict[str, str]`
  - `PLOTLY_CONFIG: dict[str, object]`
  - `get_custom_css() -> str`
  - `style_plotly_fig(fig: go.Figure, height: int | None = None, show_legend: bool = True, margin_t: int = 38) -> go.Figure`
  - `render_top_header_html(is_sme_mode: bool, source_badge: str) -> str`
  - `render_executive_strip_html(cards: list[dict[str, str]]) -> str`
  - `render_section_header_html(title: str, inline_note: str) -> str`
  - `render_field_legend_grid_html(items: list[tuple[str, str]], title: str | None = None) -> str`
  - `render_inline_term_chips_html(items: list[tuple[str, str]]) -> str`
  - `render_quadrant_legend_html() -> str`
  - `render_sme_steps_html() -> str`

- [ ] **Step 1: Write failing tests in `tests/test_ui_theme.py`** verifying `.streamlit/config.toml` locks light theme (`base = "light"`, `primaryColor = "#0F766E"`), `ui_theme` exports `PALETTE`, `CUSTOM_CSS`, `style_plotly_fig`, and HTML helpers escape user-supplied `<script>` payloads safely.
- [ ] **Step 2: Run `pytest tests/test_ui_theme.py -v` and confirm RED.**
- [ ] **Step 3: Create `.streamlit/config.toml` and `src/causalshield/ui_theme.py`.**
- [ ] **Step 4: Run `pytest tests/test_ui_theme.py -v` and confirm GREEN.**

---

### Task 2: Executive-First 5-Tab Redesign in `app/streamlit_app.py`

**Files:**
- Modify: `app/streamlit_app.py`
- Modify: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `causalshield.ui_theme` (`PALETTE`, `PLOTLY_CONFIG`, `get_custom_css`, `style_plotly_fig`, and `render_*_html` helpers).

- [ ] **Step 1: Add failing TDD test `test_streamlit_minimalist_light_redesign_has_zero_info_boxes_and_executive_strip` in `tests/test_app_smoke.py`** asserting `len(at.info) == 0`, clean emoji-free tab labels, Executive Strip rendered, and all 16 inline Vietnamese field annotations preserved in both Benchmark and SME modes.
- [ ] **Step 2: Run `pytest tests/test_app_smoke.py::test_streamlit_minimalist_light_redesign_has_zero_info_boxes_and_executive_strip -v` and confirm RED.**
- [ ] **Step 3: Refactor `app/streamlit_app.py`** to inject `get_custom_css()`, render Top Header + 3-card Executive Summary Strip, remove all `st.info(...)` boxes and decorative emojis, add inline `?` `help=` tooltips on KPIs/controls/columns, embed compact white inline variable annotations directly beside terms/charts, and apply `style_plotly_fig(...)` + `config=PLOTLY_CONFIG` to every Plotly figure.
- [ ] **Step 4: Run full project suite `pytest tests/ -v` and confirm 100% PASS.**
- [ ] **Step 5: Verify visually on live local Streamlit server (optional browser screenshot check) and commit & push to `origin/main`.**
