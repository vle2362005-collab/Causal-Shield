# Thiết kế Ngắn: Đồng bộ Nguồn Dữ liệu Doanh nghiệp SME Xuyên suốt Tab 1 → Tab 5

**Ngày:** 2026-12-22  
**Trạng thái:** Đã được người dùng phê duyệt

## 1. Mục tiêu & Lý do
Giúp doanh nghiệp SME sau khi tải 2 file CSV bán hàng & khuyến mãi (kiểu KiotViet/Sapo/Haravan bằng VNĐ) ở **Tab 5** (hoặc bấm chạy dữ liệu mẫu SME Việt Nam) có thể xem đầy đủ toàn bộ hệ sinh thái phân tích trên chính dữ liệu của mình ở **Tab 1 (Cảnh báo sớm Conformal & SHAP)**, **Tab 2 (Phòng thí nghiệm Nhân quả — DAG, Bóc trần ảo giác BI, SMD, Overlap, Phản chứng DoWhy)**, **Tab 3 (Tối ưu Khuyến mãi & What-If theo Chi nhánh × Ngành hàng bằng VNĐ)** và **Tab 4 (Kiểm toán Công bằng theo Tuổi/Thu nhập nếu có hoặc theo Chi nhánh/Ngành hàng)**, đồng thời giữ nguyên chế độ mặc định **Benchmark Quốc tế (Dunnhumby 39,6M + Hillstrom 64K — USD `$`)** cho Ban Giám khảo chấm thi kèm nút gạt chuyển đổi 1 chạm ở Sidebar.

## 2. Các Phương án Đã Cân nhắc
1. **Giữ tách biệt (Tab 1–4 cố định USD, chỉ Tab 5 chạy CSV VNĐ):** Đơn giản nhưng doanh nghiệp không xem được cảnh báo sớm doanh số tuần (Tab 1), đồ thị DAG/phản chứng (Tab 2) hay kiểm toán công bằng (Tab 4) trên dữ liệu của chính họ. *(Loại)*
2. **Đưa khung upload CSV lên đầu Tab 1:** Làm rối trải nghiệm chấm thi nhanh của Ban Giám khảo khi mở trang lần đầu. *(Loại)*
3. **Nạp CSV ở Tab 5 + Đồng bộ xuyên suốt Tab 1 → 5 kèm Nút gạt Nguồn Dữ liệu ở Sidebar (Đã chọn):** Giữ trải nghiệm mở trang tức thì ở chế độ Benchmark Quốc tế (`0.32 MB` cache), và tự động đồng bộ toàn bộ Tab 1–5 sang VNĐ ngay khi doanh nghiệp nạp CSV ở Tab 5 hoặc gạt công tắc nguồn dữ liệu ở Sidebar.

## 3. Kiến trúc & Luồng Hoạt động
- **`sme_adapter.py`:**
  - Mở rộng `generate_sample_sme_csvs()` phủ đều lịch sử hóa đơn theo tuần (~24 tuần trên 3 chi nhánh × 3 ngành hàng) kèm tín hiệu sụt giảm cục bộ cuối kỳ tại `CN_Quan7 | ChamSocDa` để Tab 1 minh họa trực quan cảnh báo sớm Conformal bằng VNĐ mà không làm sai lệch hiệu ứng nhân quả.
  - Bổ sung `build_sme_weekly_panel()` gom hóa đơn theo `(store_cluster, department, week_no)` và tự cắt tuần lẻ cuối kỳ chưa đủ ngày để tránh báo động giả.
  - Hỗ trợ cột tùy chọn `do_tuoi` / `thu_nhap` trong `build_sme_household_panel()` (nếu thiếu vẫn gán `Unknown`).
  - Bổ sung `run_sme_full_bundle()` đóng gói kết quả Tab 1 (Conformal + SHAP nếu `>= 8` tuần, hoặc thông báo thiếu số tuần lịch sử), Tab 2 (Causal DAG, ATE, SMD, Overlap, Refutations, DR-OPE), Tab 3 & 5 (Optimizer VNĐ + danh sách Nên tặng / Không nên tặng).
- **`app/streamlit_app.py`:**
  - Thêm công tắc `st.sidebar.radio` (`key="active_data_source"`) chuyển đổi giữa `"benchmark"` (`📊 Benchmark Quốc tế — $`) và `"sme"` (`🏢 Doanh nghiệp SME — VNĐ`).
  - Xử lý trạng thái kích hoạt từ `btn_sme_demo` và chữ ký cặp file upload trước khi khởi tạo widget Sidebar để tự động chuyển sang `"sme"` trong cùng một lượt chạy mà không vi phạm vòng đời `st.session_state` của Streamlit.
  - Chuẩn hóa đơn vị tiền tệ (`$` vs `VNĐ`), dải thanh trượt What-If ở Tab 3, khóa bộ lọc riêng theo từng nguồn dữ liệu (`tab3_cluster` vs `tab3_cluster_sme`), và bổ sung kiểm toán công bằng theo Chi nhánh/Ngành hàng ở Tab 4 khi dữ liệu SME không có cột tuổi/thu nhập.
