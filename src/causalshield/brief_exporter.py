"""1-Page Printable Monday Executive Action Brief Generator (Clean Light Editorial A4 HTML / Print-to-PDF)."""

from __future__ import annotations

from datetime import datetime
import html


def generate_monday_action_brief_html(
    business_name: str,
    currency: str,
    top_alert_label: str,
    n_alerts: int,
    top_shap_driver: str,
    n_persuadables_selected: int,
    n_excluded_vips_dogs: int,
    budget_text: str,
    net_profit_text: str,
    roi_text: str,
    fairness_status: str,
    cannibalization_note: str,
) -> str:
    """Render an XSS-safe, print-ready 1-page Vietnamese Monday Executive Action Brief."""
    e_biz = html.escape(str(business_name))
    e_curr = html.escape(str(currency))
    e_alert = html.escape(str(top_alert_label))
    e_shap = html.escape(str(top_shap_driver))
    e_budget = html.escape(str(budget_text))
    e_profit = html.escape(str(net_profit_text))
    e_roi = html.escape(str(roi_text))
    e_fair = html.escape(str(fairness_status))
    e_cannib = html.escape(str(cannibalization_note))
    today_str = datetime.now().strftime("%d/%m/%Y")

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CausalShield — Bản tin Hành động Sáng Thứ 2 ({e_biz})</title>
<style>
  @page {{ size: A4 portrait; margin: 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    background: #F7F8FA;
    color: #111827;
    margin: 0;
    padding: 24px;
    line-height: 1.5;
  }}
  .sheet {{
    max-width: 820px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-top: 4px solid #0F766E;
    border-radius: 10px;
    padding: 26px 30px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 1px solid #E5E7EB;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .brand {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F766E;
  }}
  h1 {{
    font-size: 20px;
    margin: 4px 0 2px 0;
    color: #111827;
  }}
  .sub {{
    font-size: 12.5px;
    color: #4B5563;
  }}
  .meta {{
    text-align: right;
    font-size: 12px;
    color: #6B7280;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 10px 14px;
    background: #F9FAFB;
  }}
  .kpi-label {{
    font-size: 11px;
    font-weight: 600;
    color: #6B7280;
    text-transform: uppercase;
  }}
  .kpi-val {{
    font-size: 18px;
    font-weight: 700;
    color: #111827;
    margin-top: 2px;
  }}
  .action-card {{
    border: 1px solid #E5E7EB;
    border-left: 4px solid #0F766E;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
  }}
  .action-card.warn {{ border-left-color: #B91C1C; }}
  .action-card.ethic {{ border-left-color: #15803D; }}
  .action-kicker {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #0F766E;
    margin-bottom: 3px;
  }}
  .action-card.warn .action-kicker {{ color: #B91C1C; }}
  .action-card.ethic .action-kicker {{ color: #15803D; }}
  .action-title {{
    font-size: 14.5px;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .action-desc {{
    font-size: 13px;
    color: #374151;
    margin: 0;
  }}
  .footer {{
    margin-top: 16px;
    padding-top: 10px;
    border-top: 1px dashed #E5E7EB;
    font-size: 11.5px;
    color: #6B7280;
    display: flex;
    justify-content: space-between;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .sheet {{ border: none; border-top: 3px solid #0F766E; padding: 0; max-width: 100%; }}
  }}
</style>
</head>
<body>
  <div class="sheet">
    <div class="header">
      <div>
        <div class="brand">CausalShield · Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng</div>
        <h1>Bản tin Hành động Sáng Thứ 2 — {e_biz}</h1>
        <div class="sub">Khuyến nghị vận hành tuần này từ mô hình Conformal Prediction, Double Machine Learning &amp; Tối ưu Ngân sách</div>
      </div>
      <div class="meta">
        <div>Ngày xuất: <strong>{today_str}</strong></div>
        <div>Đơn vị tiền tệ: <strong>{e_curr}</strong></div>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Điểm cảnh báo sụt giảm</div>
        <div class="kpi-val">{int(n_alerts)} điểm (Conformal 90%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Ngân sách khuyến mãi đề xuất</div>
        <div class="kpi-val">{e_budget}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Lợi nhuận ròng tăng thêm</div>
        <div class="kpi-val">{e_profit} (ROI {e_roi})</div>
      </div>
    </div>

    <div class="action-card warn">
      <div class="action-kicker">HÀNH ĐỘNG 1 · CẢNH BÁO SỚM SỤT GIẢM DOANH SỐ (CONFORMAL + SHAP)</div>
      <div class="action-title">Kiểm tra ngay điểm nóng: {e_alert} ({int(n_alerts)} cảnh báo vượt ngưỡng sàn an toàn)</div>
      <p class="action-desc">Nguyên nhân dẫn dắt chính theo giải thích SHAP: <strong>{e_shap}</strong>. Ưu tiên rà soát trưng bày kệ hàng, tồn kho và lịch gửi tin tại cụm chi nhánh/ngành hàng này trước khi doanh số chạm đáy.</p>
    </div>

    <div class="action-card">
      <div class="action-kicker">HÀNH ĐỘNG 2 · PHÂN BỔ VOUCHER ĐÚNG NGƯỜI (CAUSAL FOREST DML &amp; POTENTIAL OUTCOMES)</div>
      <div class="action-title">Chỉ phát voucher cho {int(n_persuadables_selected):,} khách Persuadables · Chặn lãng phí {int(n_excluded_vips_dogs):,} khách VIP tự mua &amp; Sleeping Dogs</div>
      <p class="action-desc">Nhập file <code>danh_sach_nen_tang_voucher.csv</code> vào Zalo OA / KiotViet / Sapo dưới ngân sách <strong>{e_budget}</strong> để thu về lợi nhuận ròng kỳ vọng <strong>{e_profit}</strong>. Tuyệt đối không phát đại trà cho nhóm Sure Things (VIP vốn tự mua) nhằm bảo toàn biên lợi nhuận gộp.</p>
    </div>

    <div class="action-card ethic">
      <div class="action-kicker">HÀNH ĐỘNG 3 · KIỂM SOÁT ĂN MÒN NỘI BỘ (CANNIBALIZATION) &amp; ĐẠO ĐỨC DỮ LIỆU</div>
      <div class="action-title">Trạng thái Công bằng Quy tắc 4/5: {e_fair}</div>
      <p class="action-desc">{e_cannib} Mọi mã định danh/số điện thoại khách hàng đã được băm 1 chiều SHA-256 tuân thủ Nghị định 13/2023/NĐ-CP.</p>
    </div>

    <div class="footer">
      <span>CausalShield Decision Engine · Đội C36 — Khoa học Dữ liệu</span>
      <span>Mẹo: Bấm Ctrl+P (hoặc Cmd+P) để lưu trực tiếp thành file PDF 1 trang A4 gửi Quản lý Chi nhánh.</span>
    </div>
  </div>
</body>
</html>"""
