# Đặc tả Thiết kế UI/UX: Tái thiết kế CausalShield theo Phong cách Clean Light Editorial (Phương án A)

**Ngày:** 2026-12-22  
**Ngăn xếp kỹ thuật:** Streamlit (`app/streamlit_app.py`) + `.streamlit/config.toml` + Custom Scoped CSS + Plotly Unified Theme  
**Trạng thái:** Chờ người dùng phê duyệt trước khi lập kế hoạch triển khai (`writing-plans`)

---

## 1. Mục tiêu & Nguyên tắc cốt lõi ("Nhìn 3 giây hiểu ngay — Đẹp tinh tế, không màu mè")
* **Đối tượng sử dụng:** (1) Chủ doanh nghiệp SME cần xem nhanh điểm rơi doanh số và danh sách phát voucher; (2) Ban Giám khảo IT Got Talent cần thấy rõ độ chặt chẽ khoa học của mô hình nhân quả khi chiếu lên máy chiếu hội trường sáng đèn.
* **Nguyên tắc "Kết luận trước — Bằng chứng sau":**
  * Bỏ **100% các hộp thông báo màu xanh `st.info(...)` dài dòng** ở đầu các Tab.
  * Chuyển toàn bộ giải thích thành **chú thích trực tiếp kế bên đúng cụm từ/chỉ số/tiêu đề cần giải thích** (dạng nhãn chú thích gọn kế bên cụm từ, icon `?` tooltip `help=` trên từng KPI/bộ lọc/cột bảng, và giải thích trực tiếp trên nhãn trục/hover biểu đồ).
  * Khóa chặt **1 chủ đề sáng duy nhất (Clean Light)** và **1 màu nhấn chủ đạo duy nhất**, gỡ sạch emoji thừa (`1️⃣`, `⚡`, `🎯`, `🚫`, `🏢`, `📊`, `🛡️`) để tạo cảm giác sản phẩm tài chính/phân tích dữ liệu chuyên nghiệp kiểu Stripe / Notion Analytics.

---

## 2. Hệ thống Thiết kế (Design System — Clean Light Editorial)

### 2.1 Bảng màu khóa cứng (`.streamlit/config.toml` + CSS + Plotly)
| Vai trò | Mã màu | Quy tắc sử dụng |
|---|---|---|
| **Nền chính (Canvas)** | `#F7F8FA` | Xám trắng lạnh dịu mắt, đồng bộ cho cả vùng nội dung chính |
| **Nền bề mặt / Thẻ (Surface)** | `#FFFFFF` | Thẻ KPI, vùng biểu đồ, Sidebar (Sidebar nền `#FFFFFF` có đường viền phải `1px solid #E5E7EB`) |
| **Đường viền mảnh (Hairline)** | `#E5E7EB` | Viền `1px solid` nhẹ, bo góc thống nhất `8px` (nút `6px`, thẻ lớn `10px`), không dùng bóng đổ nặng |
| **Chữ chính (Ink)** | `#111827` | Xám than đậm (tuyệt đối không dùng đen kịt `#000000`) |
| **Chữ phụ & Chú thích nội tuyến** | `#4B5563` / `#6B7280` | Dùng cho phụ đề ngắn và chú thích đặt trực tiếp kế bên thuật ngữ |
| **Màu nhấn duy nhất (Brand Accent)** | `#0F766E` *(Deep Teal)* | Nút bấm chính, gạch chân Tab đang mở, đường dự báo chính, thanh trượt, radio đang chọn (hover `#115E59`, nền nhấn nhạt `#F0FDFA`) |
| **Màu ngữ nghĩa dữ liệu (Chỉ dùng cho số liệu)** | Tích cực `#15803D` · Cảnh báo/Lỗ `#B91C1C` · Thận trọng `#B45309` · Trung tính `#64748B` | Chỉ xuất hiện trên dữ liệu có ý nghĩa Lãi/Lỗ, Cảnh báo rơi ngưỡng, 4 nhóm hành vi nhân quả và biểu đồ cân bằng SMD |

### 2.2 Typography (Hỗ trợ 100% dấu tiếng Việt sắc nét)
* **Font chính (UI & Tiêu đề):** `Be Vietnam Pro` (fallback `-apple-system, BlinkMacSystemFont, sans-serif`), phân cấp tinh tế bằng trọng số `400 / 500 / 600 / 700`, tiêu đề lớn siết `letter-spacing: -0.025em`.
* **Font số & mã biến (Monospace / Tabular):** `JetBrains Mono` + `font-variant-numeric: tabular-nums` áp dụng cho toàn bộ KPI, tiền tệ (`VNĐ` / `$`), tên biến (`household_key`, `outcome_sales`...) và ô bảng số liệu để cột số thẳng tắp.

---

## 3. Cấu trúc Bố cục Mới (Executive-First Layout)

```text
+--------------------+--------------------------------------------------------------------+
| SIDEBAR (#FFFFFF)  | HEADER GỌN (1 hàng)                                                |
|                    | CausalShield                        [Đang xem: Benchmark $ | SME]  |
| Nguồn dữ liệu      | Trí tuệ nhân quả tối ưu khuyến mãi & cảnh báo sớm sụt giảm SME     |
| (●) Benchmark ($)  +--------------------------------------------------------------------+
| ( ) SME VNĐ        | EXECUTIVE SUMMARY STRIP — 3 THẺ QUYẾT ĐỊNH 5 GIÂY (#FFFFFF 1px)    |
|                    | [1. Cảnh báo sụt giảm] [2. Tác động thật vs BI] [3. Lãi vượt RFM]  |
| ------------------ |  19 điểm cần xử lý      +$7.51 vs ảo giác +$454   +$5,400.77 (+41%)  |
| Tóm tắt tệp dữ liệu+--------------------------------------------------------------------+
| • Bản ghi: 39.6M   | TABS SẠCH (không emoji, gạch chân Teal #0F766E):                   |
| • Hộ phân tích     | [Cảnh báo sớm] [Phòng TN Nhân quả] [Tối ưu What-If]                |
| • Dung lượng cache | [Công bằng & Minh bạch] [Dữ liệu Doanh nghiệp]                     |
|                    +--------------------------------------------------------------------+
|                    | NỘI DUNG TỪNG TAB:                                                 |
|                    |  - 0 khung xanh st.info                                            |
|                    |  - KPI có icon (?) tooltip giải thích ngay kế bên                  |
|                    |  - Thuật ngữ có chú thích nội tuyến ngay sát bên                   |
|                    |  - Biểu đồ Plotly nền trắng đồng bộ, bỏ modebar rác                |
+--------------------+--------------------------------------------------------------------+
```

---

## 4. Thiết kế Chi tiết Từng Khu vực (Bỏ hoàn toàn `st.info` — Chú thích trực tiếp kế bên)

1. **Thanh Tóm tắt Quyết định (Executive Strip — 3 thẻ trên cùng):**
   * **Thẻ 1 — Rủi ro doanh số:** Số cảnh báo sụt giảm (`19` điểm / hoặc trạng thái SME) + chú thích ngắn ngay dưới: *"Dải Conformal tự co giãn · báo động giả 3.92% ≤ 5%"*.
   * **Thẻ 2 — Sự thật nhân quả:** Hiệu ứng thật (`+$7.51/hộ` hoặc VNĐ) đối chiếu trực tiếp với *"Ảo giác BI trừ ngang +$454.66"* ngay trong 1 thẻ.
   * **Thẻ 3 — Giá trị kinh tế:** Lãi ròng CausalShield (`+$1,390.72` / VNĐ) + *"Vượt cách tặng VIP (RFM) +$5,400.77"*.
2. **Tab 1 — Cảnh báo sớm:**
   * Hàng KPI 4 cột với nhãn thuần Việt + `help=` tooltip kế bên từng chỉ số (*Sai số dự báo WAPE*, *Báo động giả Lower-tail*, *Điểm rơi bất thường*, *Cảnh báo sớm trước đáy*).
   * Thanh chọn `Chi nhánh / Cụm × Ngành hàng` đặt ngang hàng với nút `"Chuyển sang Tab 3 tối ưu giải cứu"` (gọn trong 1 hàng duy nhất, không lãng phí chiều dọc).
   * Biểu đồ Conformal đồng bộ màu Teal (`#0F766E`) cho dự báo, Slate (`#111827`) cho thực tế, dải tin cậy Teal rất nhạt (`rgba(15,118,110,0.12)`), chỉ chấm đỏ (`#B91C1C`) cho điểm cảnh báo sụt giảm.
   * Biểu đồ SHAP & Bảng cảnh báo đặt song song dưới, giữ 100% nhãn tiếng Việt kế tên biến gốc.
3. **Tab 2 — Phòng thí nghiệm Nhân quả:**
   * **Bỏ hoàn toàn 2 khung `st.info` xanh lớn.**
   * Thay bằng **Thẻ Chú giải Cột Dữ liệu Gọn (Inline Field Chips — nền trắng viền mảnh)** đặt ngay phía trên bảng mẫu / DAG, trong đó mỗi mục hiển thị song song `Tên dễ hiểu` + badge mã biến kế bên:
     * Mã khách hàng ẩn danh (`household_key`) · Mua lần cuối cách đây bao nhiêu ngày (`pre_recency_days`) · Đã ghé mua bao nhiêu lần (`pre_frequency`) · Tổng tiền đã chi trước chiến dịch (`pre_monetary`) + trung bình mỗi hóa đơn (`pre_avg_basket`) · Trước đây từng nhận/dùng mã giảm giá mấy lần (`pre_prior_campaigns`, `pre_coupon_redemptions`) · Chi nhánh hay mua (`primary_store_cluster`), độ tuổi / thu nhập nếu có (`age_desc`, `income_desc` — thiếu thì ghi `Unknown`) · Kết quả: Sau ngày mở chiến dịch 1 tháng mua bao nhiêu tiền (`outcome_sales`).
   * **Biểu đồ ATE & Cân bằng SMD & Overlap & 3 Phản chứng DoWhy:** Đồng bộ bảng màu tiết chế (xám trung tính cho các phương pháp nền, đỏ trầm cho `Naive` bị nhiễu, xanh Teal `#0F766E` cho `CausalForestDML` / sau khử nhiễu); mỗi tiêu đề nhỏ kèm 1 dòng chú thích ngắn ngay dưới (ví dụ: *"Chuẩn cân bằng vàng: SMD < 0.10"*).
   * **Khu vực Hillstrom RCT (64.000 khách):** Bỏ khung xanh, thay bằng dòng mô tả nội tuyến gọn ngay dưới tiêu đề mục với các cặp chú thích kế bên trực tiếp: *lịch sử mua năm trước (`history`), độ mới (`recency`), kênh mua (`channel`), vùng ở (`zip_code`) và số tiền chi tiêu sau 2 tuần (`spend`)* — kèm ghi chú nhỏ *"Thước đo kiểm chứng chuẩn cố định · Doanh nghiệp SME không cần bộ này"*.
4. **Tab 3 — Tối ưu ngân sách (What-If):**
   * Bỏ khung `st.info` xanh.
   * Bộ điều khiển lọc + thanh trượt chi phí/biên lãi/ngân sách gom trong **1 khung trắng có viền mảnh (Control Bar)**, mỗi thanh trượt có `help=` tooltip kế bên.
   * Biểu đồ đường cong lợi nhuận (trái) và biểu đồ 4 nhóm hành vi (phải): đặt **chú thích 4 nhóm hành vi trực tiếp ngay dưới biểu đồ cột 4 nhóm** dạng 4 ô mini gọn kế bên màu tương ứng:
     * **Persuadables** *(Chỉ mua thêm nhờ mã → Nên tặng)*
     * **Sure Things** *(VIP tự mua → Không tốn mã)*
     * **Lost Causes** *(Không phản hồi → Bỏ qua)*
     * **Sleeping Dogs** *(Phản tác dụng → Chặn gửi)*
5. **Tab 4 — Công bằng & Minh bạch:**
   * Bỏ khung `st.info` xanh.
   * 3 thẻ KPI có `help=` tooltip giải thích trực tiếp *Quy tắc 4/5 (≥ 0.80)* và lý do mô hình tối ưu lợi nhuận có thể lệch sang nhóm thu nhập cao.
   * Tiêu đề mỗi bảng gắn chú thích trực tiếp kế bên: *Độ tuổi nếu có (`age_desc` — thiếu ghi `Unknown`)*, *Thu nhập nếu có (`income_desc` — thiếu ghi `Unknown`)*, và khi ở chế độ SME hiện thêm bảng theo *Chi nhánh (`primary_store_cluster`)* & *Ngành hàng (`primary_department`)*.
6. **Tab 5 — Dữ liệu Doanh nghiệp SME:**
   * Bỏ khung `st.info` xanh.
   * Thay bằng **Thanh Quy trình 3 Bước tối giản (01 · 02 · 03)** trên thẻ trắng viền mảnh: `01 Xuất 2 file CSV (Hóa đơn & Danh sách gửi mã)` → `02 Tự tách Đối chứng T=0 & Ẩn danh SHA-256` → `03 Đồng bộ Tab 1–5 (VNĐ) & Xuất CSV phát mã`.
   * Khu vực tải mẫu / chạy thử / upload 2 file và khu vực tham số tài chính (VNĐ) chia khối rõ ràng, mỗi trường đều có `help=` tooltip kế bên.

---

## 5. Ràng buộc Kỹ thuật & Tính Tương thích
* Giữ nguyên toàn bộ key session state & hành vi của 34 bài kiểm thử hiện tại (`active_data_source`, `btn_sme_demo`, `tab3_cluster`, `tab3_cluster_sme`, `handoff_tab1_to_tab3`, giữ nhãn `"Tab 3"` trên nút chuyển giao và `"Nhóm Đối chứng tự nhiên"` trong thông báo thành công Tab 5).
* Bổ sung test kiểm thử tự động xác nhận: tồn tại `.streamlit/config.toml` khóa theme `light` với màu nhấn `#0F766E`, **0 hộp `st.info` trên toàn bộ ứng dụng (`len(at.info) == 0`)**, và vẫn hiển thị đủ 100% các chú thích cột dữ liệu tiếng Việt trực tiếp kế bên cụm từ.
