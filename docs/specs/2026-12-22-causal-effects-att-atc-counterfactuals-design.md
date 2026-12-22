# Đặc tả Thiết kế: Phân rã Hiệu ứng Nhân quả (`ATE / ATT / ATC`) & Bộ Mô phỏng 2 Kịch bản Cá nhân (`Potential Outcomes: ITE ≈ CATE`)

**Ngày:** 2026-12-22  
**Phạm vi:** `src/causalshield/causal_core.py`, `src/causalshield/cache_builder.py`, `src/causalshield/ui_theme.py`, `app/streamlit_app.py`, `docs/defense_guide.md`, `docs/project_overview.md`, `docs/CausalShield-MoTaDeTai-v2-CausalDiscovery.docx`  
**Trạng thái:** Chờ người dùng phê duyệt trước khi lập kế hoạch triển khai (`writing-plans`)

---

## 1. Mục tiêu & Giá trị Thực tiễn
Chuyển hóa trọn bộ khung **Potential Outcomes (Kết quả tiềm năng)** từ lý thuyết học thuật thành công cụ ra quyết định trực quan bằng số tiền thật cho cả Ban Giám khảo lẫn chủ doanh nghiệp SME:
1. **Phân rã `ATE` $\to$ `ATT` & `ATC` (Tab 2):** Cho thấy sự thật quản trị mà một con số `ATE` trung bình che lấp — chiến dịch cũ gửi cho nhóm `T=1` có hiệu ứng thấp hơn ngưỡng hòa vốn (`ATT`), trong khi nhóm bị bỏ quên `T=0` lại có sức bật cao hơn gấp >2 lần (`ATC`), chứa gần 70% khách hàng vàng `Persuadables`.
2. **Mô phỏng 2 Kịch bản Cá nhân `ITE ≈ CATE` (Tab 3):** Cho phép chọn trực tiếp từng khách hàng thuộc 4 nhóm hành vi để xem song song **Kịch bản 1 (Có gửi voucher: $\hat{Y}_i(1)$)** vs **Kịch bản 2 giả định (Không gửi voucher: $\hat{Y}_i(0)$)** $\Rightarrow$ **Chênh lệch nhân quả cá nhân $\hat{\text{CATE}}_i$**, lãi ròng dự kiến và khuyến nghị hành động cụ thể.

---

## 2. Thiết kế Tính toán (`causal_core.py` & `cache_builder.py`)
* Bổ sung cột **`treated_spend_pred`** ($\hat{Y}_i(1) = \max(0, \hat{Y}_i(0) + \hat{\tau}(x_i))$) song hành cùng `baseline_spend_pred` ($\hat{Y}_i(0)$) và `cate` ($\hat{\tau}(x_i)$) trong bảng `household_cate`.
* Bổ sung hàm tổng hợp **`compute_effects_summary(hh_cate, breakeven_lift)`** tính trên miền chồng lấn `in_overlap` (và hỗ trợ fallback tính trực tiếp nếu đọc cache cũ):
  * `ate` ($E[\hat{\tau}(X)]$), `att` ($E[\hat{\tau}(X) \mid T=1]$), `atc` ($E[\hat{\tau}(X) \mid T=0]$) kèm cỡ mẫu (`n_overlap`, `n_treated_overlap`, `n_control_overlap`) và khoảng tin cậy 95%.
  * `atc_to_att_ratio` (`atc / att` khi `att > 0`), `breakeven_lift`, `persuadables_in_treated`, `persuadables_in_control`, `missed_persuadables_pct`.
  * `targeting_verdict`: câu kết luận quản trị tự động (so sánh `ATT` với ngưỡng hòa vốn và `ATC` với `ATT`).
* Lưu `effects_summary.json` vào `artifacts/ui_cache/` (kèm dự phòng tự tính khi thiếu khóa trên cache cũ để tuyệt đối không phát sinh `KeyError`).

---

## 3. Tích hợp Giao diện Clean Light Editorial (0 hộp xanh `st.info`)
1. **Tab 2 (`Phòng thí nghiệm Nhân quả`) — Dải 3 Thẻ Hiệu ứng `ATE` · `ATT` · `ATC` (`cs-effects-strip`):**
   * Đặt ngay sau biểu đồ ATE & Cân bằng SMD, thiết kế thẻ trắng `#FFFFFF` viền mảnh `1px solid #E5E7EB`, số liệu `tabular-nums`, hoạt động cho cả **Benchmark USD (`$`)** và **Doanh nghiệp SME (VNĐ)**:
     * **ATE (Toàn tệp · $E[Y(1)-Y(0)]$):** Tác động kỳ vọng nếu gửi đại trà 100% khách.
     * **ATT (Nhóm đã gửi mã `T=1` · Hậu kiểm chiến dịch cũ):** Đánh giá chiến dịch cũ đang lãi hay lỗ dưới điểm hòa vốn.
     * **ATC (Nhóm bị bỏ quên `T=0` · Cơ hội mở rộng):** Chỉ rõ sức bật gấp bao nhiêu lần `ATT` và tỷ lệ `% khách Persuadables` đang nằm chờ ở nhóm chưa gửi mã.
2. **Tab 3 (`Tối ưu ngân sách`) — Bộ Mô phỏng 2 Kịch bản Giả định Cá nhân (`Potential Outcomes Inspector`):**
   * Đặt ngay dưới biểu đồ đường cong lợi nhuận & 4 nhóm hành vi.
   * Thanh chọn 2 cột gọn: **(1) Chọn nhóm hành vi mẫu** (*Persuadables / Sure Things / Sleeping Dogs / Lost Causes*) và **(2) Chọn mã khách hàng cụ thể** trong tập đang lọc.
   * Hiển thị **Thẻ So sánh 2 Kịch bản (`cs-po-card`)**:
     * Hàng thông tin hồ sơ khách (`household_key` / `KH_...`, chi nhánh, tổng chi trước KM, lần mua cuối, trạng thái `T=1`/`T=0` đợt trước).
     * 3 ô song song: **Kịch bản 1 — Có gửi mã $\hat{Y}_i(1)$** | **Kịch bản 2 — Giả định KHÔNG gửi $\hat{Y}_i(0)$** | **Chênh lệch nhân quả $\hat{\text{CATE}}_i \approx \text{ITE}_i$** (kèm khoảng tin cậy 90%, lãi ròng dự kiến và nhãn hành động *Nên tặng* / *Không tốn mã* / *Chặn gửi*).
     * Ghi chú 1 dòng ngắn giải thích *Bài toán nền tảng của Suy luận Nhân quả* (vì sao dùng `CATE` xấp xỉ cho `ITE`).

---

## 4. Cập nhật Bộ Tài liệu Dự thi
* Cập nhật [project_overview.md](file:///c:/Doanchuyennganh/test/causalshield/docs/project_overview.md), [defense_guide.md](file:///c:/Doanchuyennganh/test/causalshield/docs/defense_guide.md) (bổ sung **Câu hỏi phản biện số 12** về `ITE / CATE / ATE / ATT / ATC` & Bài toán nền tảng Potential Outcomes) và [CausalShield-MoTaDeTai-v2-CausalDiscovery.docx](file:///c:/Doanchuyennganh/test/causalshield/docs/CausalShield-MoTaDeTai-v2-CausalDiscovery.docx).
