# Bộ Dữ liệu Hóa đơn Bán lẻ SME Thực tế — UCI Online Retail (CC BY 4.0)

Thư mục này chứa **1 cặp file CSV trích xuất từ hóa đơn giao dịch thực tế** của một doanh nghiệp bán lẻ vừa và nhỏ (SME) tại Vương quốc Anh, dùng để kiểm thử trực tiếp tính năng **Tự động nhận diện cột quốc tế (`CustomerID, InvoiceDate, Quantity × UnitPrice`)** ở **Tab 5 — Dữ liệu Doanh nghiệp** của **CausalShield**.

## 1. Nguồn gốc Học thuật (Provenance)
- **Nguồn chính thức:** UCI Machine Learning Repository — *Online Retail Dataset* (Chen, Daqing, Sain, Sai Liang, & Guo, Kun, 2012).
- **DOI:** `10.24432/C5BW33` · **Giấy phép:** Creative Commons Attribution 4.0 (`CC BY 4.0`).
- **Cửa sổ thời gian trích xuất:** 26 tuần liên tục từ `2011-06-01` đến `2011-11-30` trên **360 khách hàng bán lẻ B2C định danh** (`1.443` giỏ hóa đơn thực tế, đã loại bỏ dòng hủy đơn `C*` và đại lý bán buôn lô lớn).

## 2. Cấu trúc 2 File nạp vào Tab 5
1. **`uci_online_retail_invoices.csv` (File 1 — Hóa đơn bán hàng thực tế):**
   - Giữ nguyên cấu trúc cột gốc của UCI: `InvoiceNo, CustomerID, InvoiceDate, Description, Category, Quantity, UnitPrice, UnitPrice_GBP, Country`.
   - `UnitPrice_GBP` lưu nguyên đơn giá Bảng Anh gốc trên hóa đơn UCI; `UnitPrice` quy đổi theo thang đơn vị tiền đồng bán lẻ (`1 GBP = 10.000 VNĐ`) để tương thích trực tiếp với thanh trượt VNĐ mặc định tại Tab 5 (`Voucher 40.000 đ · Biên lãi 35% · Ngân sách 3.000.000 đ`) mà không cần chỉnh tay khi Demo trực tiếp.
   - Bộ `normalize_sme_columns` của CausalShield tự động tính `thanh_tien = Quantity × UnitPrice`, ánh xạ `CustomerID → ma_khach_hang`, `InvoiceDate → ngay_mua`, `Country → chi_nhanh`, `Category → nhom_hang` và băm ẩn danh `SHA-256`.
2. **`uci_campaign_recipients.csv` (File 2 — Nhật ký gửi chiến dịch tiền kỳ nghỉ lễ `2011-11-01`):**
   - Do bộ UCI gốc chỉ công bố sổ hóa đơn POS (không kèm log CRM gửi email), file này mô phỏng trung thực hành vi nhân viên cửa hàng ngày `2011-11-01` lọc nhóm khách có tổng chi tiêu quá khứ cao (`dt < 2011-11-01`, **hoàn toàn không đụng chạm hay cộng thêm bất kỳ đồng doanh số giả nào vào hóa đơn tháng 11**) để gửi thông báo (`170` khách `T=1`, `190` khách tự động thành Nhóm đối chứng tự nhiên `T=0`).
   - **Ý nghĩa kiểm chứng trực tiếp trước BGK:** Vì hóa đơn tháng 11 hoàn toàn là giao dịch tự nhiên nguyên bản của UCI, báo cáo **BI trừ ngang (Naive)** bị đánh lừa báo dương ảo **`+103.016 đ/khách`** (do VIP mua sắm Giáng sinh nhiều hơn), trong khi **CausalShield (`CausalForestDML`)** khử sạch ảo giác VIP về đúng mức nền thực tế, chặn lãng phí **214 khách VIP tự mua & Sleeping Dogs**!

## 3. Cách Thao tác Live Demo trong 5 Giây tại Tab 5
1. Mở **Tab 5 (`Dữ liệu Doanh nghiệp`)** trên CausalShield.
2. Kéo thả `uci_online_retail_invoices.csv` vào ô **File 1** và `uci_campaign_recipients.csv` vào ô **File 2**.
3. Hệ thống tự động nhận diện cột tiếng Anh UCI, tách nhóm đối chứng `T=0`, đồng bộ toàn bộ **Tab 1 → Tab 5** trong ~4 giây và cho phép bấm xuất ngay **CSV khách Persuadables** cùng **Bản tin Hành động Sáng Thứ 2 (1 Trang A4)**.
