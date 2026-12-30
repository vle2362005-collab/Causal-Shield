# Bộ Hóa đơn Thực tế Quán Cafe Việt Nam (Đã ẩn danh SHA-256)

Thư mục này chứa cặp tệp CSV trích xuất trực tiếp từ dữ liệu máy tính tiền POS thực tế của một quán cà phê tại Việt Nam (**32.178 hóa đơn thực tế, tổng doanh thu 2,02 tỷ VNĐ trong 42 tuần tròn từ 10/03/2026 đến 27/12/2026**), phục vụ kiểm thử thực địa và quay Video Demo tại **Tab 5 (`Dữ liệu Doanh nghiệp`)**.

## 1. Cam kết Bảo mật (0% PII) & Trung thực Khoa học (0% sửa doanh thu)
- **Ẩn danh tuyệt đối (`SHA-256`):** Toàn bộ tên/SĐT khách hàng gốc đã được băm một chiều thành mã `KH_XXXXXXXXXX`; toàn bộ thông tin quản trị, tài khoản ngân hàng và SĐT quán đã được loại bỏ hoàn toàn trước khi xuất CSV.
- **Không chỉnh sửa bất kỳ 1 đồng doanh thu nào:** Tệp `cafe_doc_la_invoices_sha256.csv` giữ nguyên **100% toàn bộ 31.900 hóa đơn thực tế trong 42 tuần tròn** (`2,01 tỷ VNĐ` — gồm **2.722 đơn của 828 khách quen có định danh `KH_...`** cho Tab 2–3 và **29.178 đơn khách vãng lai gắn chuẩn POS `KHACH_LE`** để Tab 1 theo dõi đủ 100% doanh thu toàn quán).
- **Tệp 2 là kịch bản kiểm chứng `Placebo VIP Stress-Test` minh bạch:** Vì quán chưa từng triển khai chiến dịch phát voucher lịch sử (hiệu ứng khuyến mãi thật = `0 đ`), tệp `cafe_doc_la_placebo_vip_log.csv` mô phỏng nhật ký chọn thiên lệch vào nhóm khách uống nhiều trước mốc `15/11/2026` (`327` nhận / `408` đối chứng) để kiểm tra xem thuật toán có bị ảo giác VIP đánh lừa hay không.

## 2. Hướng dẫn nạp thử trên Web Live (`Tab 5`)
1. Mở **Tab 5 (`Dữ liệu Doanh nghiệp`)** tại `https://causalshield.streamlit.app`.
2. Kéo-thả:
   - **File 1 (Hóa đơn):** `cafe_doc_la_invoices_sha256.csv`
   - **File 2 (Danh sách gửi mã):** `cafe_doc_la_placebo_vip_log.csv`
3. Nhập thông số quán cafe: Chi phí mã **`15.000 đ`**, Biên lãi gộp **`55%`**, Ngân sách **`1.500.000 đ`**, bấm chạy:
   - **Tab 1 Conformal (toàn bộ 31.900 hóa đơn / 42 tuần):** `WAPE 17,53% < Naive 17,92%`, độ phủ **`86,36%`**, báo giả **`3,41% ≤ 5%`** (giảm **`10×`** so với BI ngưỡng cứng `-20%`: `34,09%`, `37` báo động), phát hiện chính xác **`8` điểm cảnh báo sụt giảm thật** trên `6` chuỗi (`Tại quán | CÀ PHÊ` tuần `42`, `ĐÁ XAY` tuần `35`, `NƯỚC ÉP` tuần `36`, `TRÀ SỮA` tuần `36 & 40`, `SỮA CHUA` tuần `42`, `Mang đi | TRÀ` tuần `35–36`).
   - **Tab 2 Khử ảo giác VIP (735 khách định danh tiền chiến dịch):** BI trừ ngang bị nhiễu báo ảo **`+5.991 đ/khách`**, còn `CausalForestDML` kéo thẳng về đúng vùng `0 đ` (**`-885 đ/khách`**, 95% CI `[-21.032, +19.261]`).
   - **Tab 3 Lá chắn Chặn đốt tiền oan & Khởi tạo Pilot 80/20:** `RFM` đốt `1,5 triệu đ` lỗ **`-1.001.237 đ` (`-66,8%`)** và `PredictiveML` lỗ **`-1.733.819 đ` (`-115,6%`)**, trong khi **CausalShield tự động phanh gấp (chọn `0` khách, chi `0 đ`, loại `369` khách vốn tự uống) → cứu chủ quán `+1.001.237 đ` so với RFM**! Từ đây, chủ quán chuyển sang quy trình chạy thử nhỏ **Pilot 80/20** đợt đầu để thu dữ liệu phản hồi thật.
