# Kế hoạch Triển khai: Đồng bộ Nguồn Dữ liệu SME Xuyên suốt Tab 1 → 5

> **Quy chuẩn thực thi:** Tuân thủ TDD (`RED -> Verify RED -> GREEN -> Verify GREEN`) và xác minh toàn bộ `pytest tests/ -v` trước khi commit/push.

## Task 1: Mở rộng `sme_adapter.py` tạo chuỗi thời gian tuần & gói dữ liệu toàn diện Tab 1–5
- **Files:** `tests/test_sme_adapter.py`, `src/causalshield/sme_adapter.py`
- **Các bước:**
  1. Viết test TDD kiểm tra:
     - `build_sme_weekly_panel()` gom đúng doanh số tuần theo `(store_cluster, department, week_no)` và hỗ trợ cột tùy chọn `do_tuoi`, `thu_nhap` trong `build_sme_household_panel()`.
     - `run_sme_full_bundle()` trả về đầy đủ cả khối dự báo Conformal (`forecast_available=True` khi `>= 8` tuần; `forecast_available=False` an toàn khi `< 8` tuần), khối nhân quả (`causal`), và khối tối ưu VNĐ (`optimization`, `recommended_targets`, `avoid_targets`).
  2. Chạy `pytest tests/test_sme_adapter.py -v` xác nhận `RED`.
  3. Cập nhật `src/causalshield/sme_adapter.py` để vượt qua toàn bộ test (`GREEN`).

## Task 2: Tích hợp Nút gạt Nguồn dữ liệu Sidebar & Đồng bộ VNĐ Xuyên suốt Tab 1 → 5
- **Files:** `tests/test_app_smoke.py`, `app/streamlit_app.py`
- **Các bước:**
  1. Viết test TDD trong `tests/test_app_smoke.py` kiểm tra:
     - Mặc định khi mở app, nguồn dữ liệu là `"benchmark"` (`USD $`).
     - Khi bấm `btn_sme_demo` ở Tab 5, `active_data_source` tự động chuyển sang `"sme"`, toàn bộ Tab 1–5 hiển thị dữ liệu SME bằng **VNĐ** (`CN_Quan1`/`CN_Quan7`/`CN_ThuDuc`, không văng lỗi), và có thể gạt công tắc Sidebar quay lại `"benchmark"` mượt mà.
  2. Chạy test xác nhận `RED`.
  3. Cập nhật `app/streamlit_app.py` (Sidebar switcher, định dạng tiền tệ động `$` / `đ`, Tab 1–4 tương thích hoàn toàn với cả 2 nguồn dữ liệu, Tab 4 kiểm toán thêm theo Chi nhánh khi SME thiếu tuổi/thu nhập).
  4. Chạy toàn bộ `pytest tests/ -v` xác nhận 100% `GREEN`, sau đó commit & push lên `origin/main`.
