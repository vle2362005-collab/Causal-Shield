# ĐỘI C36: CAUSALSHIELD

- **Đội thi:** C36 — Bảng C (Khoa học Dữ liệu), HUTECH IT Got Talent
- **Bộ Slide đồng bộ 3 định dạng (7 slide chính chuẩn `3p15s` + 2 slide Phụ lục Q&A = 9 slide):**
  - Bản Web tương tác: `docs/CausalShield-C36-BanKet-Slides.html`
  - Bản PDF Full-HD: `docs/CausalShield-C36-BanKet-Slides.pdf`
  - Bản PowerPoint có sẵn Speaker Notes: `docs/CausalShield-C36-BanKet.pptx`
- **Chuẩn kiểm soát nhịp độ:** **`3 phút 15 giây` Slide (~430 từ)** + **`1 phút 30 giây` Video Demo thao tác Web nói live đè tiếng (4 nhịp · 6 khung khoanh đỏ)** = **về đích chuẩn ở `4 phút 45 giây`**, dư **15 giây** an toàn tuyệt đối!

---

## PHẦN 1 — KỊCH BẢN NÓI CÔ ĐỌNG CHUẨN TỪNG GIÂY (`3P15S` SLIDE + `1P30S` VIDEO = `4P45S`)

### 1. NGHIÊN CỨU — BÀI TOÁN, KIẾN TRÚC & THUẬT TOÁN (0:00 – 1:45 · 105 giây)

**[0:00 – 0:15 | Slide 1 — Trang bìa]** *(15 giây · ~35 từ)*
> Kính chào Quý Ban Giám khảo, em đại diện đội **C36** trình bày đề tài **CausalShield** — mảnh ghép trí tuệ nhân quả trên dữ liệu POS sẵn có, giúp doanh nghiệp SME **cảnh báo sớm sụt giảm có bảo chứng** và **tối ưu khuyến mãi sinh lời thật**.

**[0:15 – 0:50 | Slide 2 — 2 Điểm mù POS & Ranh giới `Sure Things` vs. `Persuadables`]** *(35 giây · ~85 từ)*
> Doanh nghiệp SME đều có POS nhưng vướng hai điểm mù đắt giá. **Thứ nhất**, đặt ngưỡng cứng giảm 20% làm hàng mùa vụ báo động giả tới **14,22%**. **Thứ hai**, lọc khách bằng **RFM hay ML dự báo** chỉ tìm người có mức chi tiêu nền $Y(0)$ cao — nhóm **Sure Things**. Trên 2.500 hộ Dunnhumby, nhóm này tự mua tới **705 đô** nhưng tặng mã chỉ tăng thêm **3,99 đô** gây lỗ biên lãi; trong khi nhóm **Persuadables** mua thêm tới **23,44 đô — gấp 5,9 lần**. Báo cáo BI trừ ngang ảo giác **+454,66 đô** nhưng hiệu ứng thật chỉ **+7,51 đô** — lệch **98,3%**.

**[0:50 – 1:15 | Slide 3 — Kiến trúc 4 Tầng Filter-Coupled & 3 Nguồn Dữ liệu]** *(25 giây · ~60 từ)*
> Hệ thống thiết kế theo kiến trúc **4 tầng Filter-Coupled** trên tam giác 3 nguồn dữ liệu: **39,6 triệu** bản ghi Dunnhumby, **64.000** khách Hillstrom RCT và CSV KiotViet / `UCI Online Retail`. **DuckDB** quét out-of-core ~2 GB CSV, khóa chống rò rỉ thời gian, loại tuần biên dưới 7 ngày, chuẩn `Intent-to-Treat`, nén UI Cache chỉ còn **0,39 MB** chạy dưới **50 mili-giây** và vượt trọn **62/62 bài kiểm thử**.

**[1:15 – 1:45 | Slide 4 — Bản đồ 16 Thuật toán & 3 Quyết định Phương pháp]** *(30 giây · ~75 từ)*
> Về phương pháp luận, nhóm đặt **16 thuật toán** vào đúng 5 cụm bài toán với **3 quyết định nghiên cứu chủ chốt**: dùng **Weighted Conformal Barber 2023** để thích ứng trôi mùa vụ; chủ động **bác bỏ LiNGAM tuyến tính** vì biến nhận mã là nhị phân nên dùng **Temporal PC kết hợp GES BIC** khám phá đồ thị; và dùng **Propensity-Adaptive X-Learner** trên miền chồng lấn **Crump [0,10; 0,90]** để chặn nổ phương sai ở đuôi khách VIP.

---

### 2. KIỂM CHỨNG TOÁN HỌC & THỰC NGHIỆM ĐỐI CHỨNG (1:45 – 3:10 · 85 giây)

**[1:45 – 2:30 | Slide 5 — Kiểm chứng Hợp lệ & Ablation Độc lập (Tầng 2 + Hillstrom RCT)]** *(45 giây · ~105 từ)*
> Chuyển sang **Kiểm chứng toán học và Thực nghiệm độc lập**. Về kiểm chứng: cân bằng đặc trưng kéo `Max SMD` từ **1,50 xuống 0,10**; đạt trọn **5/5 kiểm định phản chứng kép** trên cả OLS lẫn DML; và `LinearDML` khử **96,2% sai lệch** trên **21.307 khách Holdout Hillstrom RCT**.
> Về thực nghiệm Ablation: ở Tầng 2, `Seasonal-Residual LightGBM` đạt **WAPE 8,06% vượt Naive 8,35%**, độ phủ **88,73%**, giảm **4,1 lần báo giả** xuống **3,43%** và cảnh báo sớm **5 tuần**. Trên ma trận **42 kịch bản Hillstrom** (`5 mô hình × 2 nhánh × 3 mức chi phí` kèm **Paired Bootstrap**), ở mức mã **1,50 đến 3 đô**, cả **5/5 mô hình nhân quả đều vượt RFM có ý nghĩa thống kê rất cao (`p < 0,001`)**, còn mốc 20% đạt lãi thực **+1.409 đô (ROI 220,4%)**.

**[2:30 – 3:10 | Slide 6 — Tổng quát hóa 39,6M (`Campaign 8 · 13 · 18`), Kệ hàng & Cầu nối Pilot 80/20]** *(40 giây · ~90 từ)*
> Về thực nghiệm tổng quát trên 39,6 triệu bản ghi, cả **3/3 chiến dịch độc lập `Campaign 8, 13 và 18`** đều khử trên **93% nhiễu VIP** và nhất quán quy luật **ATC vượt ATT**; riêng Campaign 18 nhóm bị bỏ quên có sức bật gấp **2,34 lần**, giữ **69,9% khách vàng**, cùng `X-Learner OOF DR-OPE Qini +9.005`. Mô hình `Two-Way Fixed Effects` bóc tách ăn mòn kệ **35%**, còn cân bằng Công bằng 4/5 chuyển `WARN` sang `PASS` chỉ tốn **1,02% lãi**. Toàn bộ lợi nhuận hiện là **ước tính ngoại tuyến** (+1.391 đô, `LCB ROI 76,9%`; SME +4,30 triệu đồng) — nên nhóm tích hợp **ngôn ngữ chủ shop dễ hiểu** và nút **Tách 20% Đối chứng Pilot** để thử nhỏ trên cửa hàng thật. Sau đây mời Quý BGK xem **Video 1 phút 30 giây** thao tác trực tiếp trên Web ạ!

---

### 3. VIDEO DEMO WEB `1 PHÚT 30 GIÂY` — NÓI LIVE ĐÈ TIẾNG & 6 KHUNG KHOANH ĐỎ (3:10 – 4:40 · 90 giây)

*(Mẹo dựng Video bằng CapCut / PowerPoint: Quay màn hình `https://causalshield.streamlit.app` hoặc `localhost:8501` không cần thu tiếng, chèn sẵn 6 khung viền đỏ `#DC2626` + nhãn ngắn 3–5 chữ ở đúng 4 nhịp bên dưới; có thể chèn trực tiếp file `.mp4` giữa Slide 6 và Slide 7 trong PowerPoint để bấm `→` phát liền không cần `Alt+Tab`!)*

| Nhịp & Giây | Thao tác quay trên Web | Khung KHOANH ĐỎ trên Video (Chữ nhãn gợi ý) | Lời bạn nói LIVE đè lên Video (~195 từ) |
|---|---|---|---|
| **Nhịp 1**<br>`0:00 – 0:20`<br>*(20 giây)* | **Tab 1:** Rê qua 4 thẻ KPI $\rightarrow$ mở nhanh bảng **Ablation 3 Phương pháp** $\rightarrow$ trỏ dấu `X` đỏ + `TreeSHAP` $\rightarrow$ bấm nút xanh **`Mở Tab 3 tối ưu`**. | **Khoanh đỏ #1:** Thẻ `WAPE 8,06%` + `Báo giả 3,43%` + dòng `Locally-Adaptive Weighted` *(Nhãn: "Barber-2023 Conformal: Giảm 4,1× báo giả")*. | *"Ở Tab 1, khung khoanh đỏ cho thấy WAPE giảm còn 8,06% vượt Naive, độ phủ 88,7%, báo giả 3,43% thấp hơn 4,1 lần ngưỡng cứng BI 14,22%. Đồ thị đánh dấu đỏ điểm rơi kèm TreeSHAP chỉ nguyên nhân; bấm Mở Tab 3 tối ưu để chuyển lọc trực tiếp."* |
| **Nhịp 2**<br>`0:20 – 0:44`<br>*(24 giây)* | **Tab 2:** Lướt **Đồ thị DAG (`34/103`)** $\rightarrow$ dừng ở **Dải `ATE · ATT · ATC`** & **`5/5 Refutations`** $\rightarrow$ cuộn qua **Bảng Đa chiến dịch `8 · 13 · 18`** $\rightarrow$ mở nhanh **Ablation Hillstrom `5×2×3`**. | **Khoanh đỏ #2:** Khung `ATC gấp 2,34× ATT` + bảng `3/3 chiến dịch` + cột `p = 0,0000` *(Nhãn: "3/3 Chiến dịch nhất quán + Bootstrap p < 0,001")*. | *"Sang Tab 2 là đồ thị khám phá 34/103 cạnh. Dưới này khoanh đỏ dải ATC gấp 2,34 lần ATT, trọn 5/5 phản chứng, bảng tổng quát 3/3 chiến dịch Campaign 8, 13, 18 và cột p = 0,0000 chứng minh 5/5 mô hình nhân quả vượt RFM trên Hillstrom RCT."* |
| **Nhịp 3**<br>`0:44 – 1:06`<br>*(22 giây)* | **Tab 3 $\rightarrow$ Tab 4:** Mở bảng đối chiếu **`Sure Things vs. Persuadables`** $\rightarrow$ trỏ thẻ **“Gửi mã cho khách này có thêm lợi nhuận không?”** $\rightarrow$ bấm **`An toàn cao (LCB)`** + tích **`Công bằng 4/5`** $\rightarrow$ bấm sang **Tab 4**. | **Khoanh đỏ #3 (Tab 3):** Thẻ `Ŷ₁ vs Ŷ₀` + nút `LCB (ROI 76,9%)`.<br>**Khoanh đỏ #4 (Tab 4):** Thẻ `ĐẠT (PASS)` + `1,02%` *(Nhãn: "4/5 Fairness: WARN → PASS")*. | *"Tại Tab 3, bảng đối chiếu tách bạch Sure Things tự mua và Persuadables tăng mua nhờ mã. Chủ shop kiểm tra từng khách theo câu hỏi ‘Gửi mã cho khách này có thêm lợi nhuận không?’, bật An toàn cao LCB đẩy ROI lên 76,9%, rồi tích Công bằng 4/5: sang Tab 4 thấy trạng thái nhảy sang ĐẠT (PASS) chỉ tốn 1,02% lãi."* |
| **Nhịp 4**<br>`1:06 – 1:30`<br>*(24 giây)* | **Sidebar $\rightarrow$ Tab 5:** Gạt 1 click sang **`Doanh nghiệp SME (VNĐ)`** $\rightarrow$ mở **Tab 5** $\rightarrow$ trỏ ô CSV KiotViet/UCI + KPI **`Lợi nhuận ước tính`** $\rightarrow$ bấm **`Tách sẵn 20% Nhóm Đối chứng Pilot`** + trỏ nút **Bản tin A4**. | **Khoanh đỏ #5:** Khung **Pilot 80/20** (`Nhóm A 80% / Nhóm B 20% · |SMD| < 0,10`).<br>**Khoanh đỏ #6:** Nút **Bản tin A4** *(Nhãn: "Thử nhỏ 80/20 đo tiền thật + Bản tin A4")*. | *"Cuối cùng gạt 1 click sang chế độ SME VNĐ ở Tab 5: nhận trực tiếp CSV KiotViet có dấu và UCI Retail, ghi rõ lợi nhuận ước tính, bấm nút Tách sẵn 20% Nhóm Đối chứng Pilot ra ngay Nhóm A 80% và Nhóm B 20% (|SMD| dưới 0,10) để thử thực địa, cùng nút xuất Bản tin Sáng Thứ 2 gồm 1 trang A4 gọn đẹp ạ!"* |

---

### 4. CHỐT HẠ (4:40 – 4:45 · 5 giây)

**[4:40 – 4:45 | Slide 7 — Cảm ơn]** *(5 giây · ~20 từ)*
> Với chi phí chỉ **10–30 đô/tháng** không cần GPU, CausalShield sẵn sàng vận hành ngay. Em xin cảm ơn và kính mời Quý Ban Giám khảo đặt câu hỏi phản biện ạ! *(Giữ sẵn tab Web Live đang mở trên trình duyệt để BGK yêu cầu kiểm tra thao tác trực tiếp!)*

---

## PHẦN 2 — HỎI ĐÁP CHUYÊN SÂU VỀ THỐNG KÊ NHÂN QUẢ & KINH TẾ LƯỢNG (TECHNICAL Q&A)

### 1. Câu hỏi 1 — Vì sao `ate_discovered = -$4.68` khác `ate_full_backdoor = +$7.51` & đường cong `Cinelli-Hazlett OVB` cắt mốc 0 ở `0.25×`?
- **Giải trình Thống kê:**
  > *"Hai con số này phản ánh cùng một sự thật thống kê mà hệ thống đã công khai minh bạch bằng khoảng tin cậy 95% `[-$50.49, +$65.52]` ngay trên thẻ ATE: **tác động trung bình toàn cục (`ATE`) trên toàn bộ 2.500 hộ là nhỏ và không khác 0 có ý nghĩa thống kê**, vì hơn 70% khách hàng là VIP tự mua hoặc không phản hồi làm loãng trung bình. Chính vì phát đại trà toàn tệp là mong manh và dễ lỗ, CausalShield **tuyệt đối không ra quyết định dựa trên ATE toàn cục**, mà lọc riêng phân khúc dị biệt **Persuadables** có CATE cao vượt ngưỡng hòa vốn, đồng thời trang bị chế độ **Thận trọng LCB** ở Tab 3 chỉ chọn 48 hộ có cận dưới khoảng tin cậy vẫn sinh lời chắc chắn (đẩy ROI lên `76,9%`)."*

### 2. Câu hỏi 2 — Trên bảng Hillstrom RCT ở Tab 2, vì sao ở mức 30% ngân sách `RFM (+$1.972)` nhỉnh hơn `CausalShield (+$1.908)`?
- **Giải trình Thực nghiệm & Ma trận Ablation 5 Mô hình × 2 Nhánh × 3 Chi phí (Paired Bootstrap 95% CI):**
  > *"Nhóm công khai đầy đủ cả 3 mốc 20%, 30%, 50% cùng **Ma trận Ablation 42 kịch bản (`5 Mô hình Nhân quả × 2 Nhánh Mens/Womens × 3 Bậc Chi phí $0.15 · $1.50 · $3.00` kèm Paired Bootstrap 95% CI & p-value)** ngay trên Tab 2. Ở chi phí gửi email siêu rẻ `$0.15`, tặng nhầm VIP tự mua gần như không tốn vốn nên khoảng tin cậy 95% của các mô hình nhân quả và RFM giao nhau (`p ≥ 0.34`, không có khác biệt ý nghĩa thống kê); riêng ở ngân sách hẹp **Top 20%** (`+$1.409` vs `+$1.304`) hoặc **50%** (`+$2.998` vs `+$2.688`), CausalShield vẫn nhỉnh hơn RFM và bỏ xa PredictiveML (`Qini +1.161` vs `-739`). Đặc biệt, ngay khi chi phí mã tiến tới ngưỡng bán lẻ thực tế **SMS/ZNS Mini-Coupon (`$1.50`)** hoặc **Voucher tiền mặt (`$3.00`)**, RFM lập tức lỗ sâu từ `-$4.951` đến `-$14.446`, trong khi **cả 5 mô hình nhân quả (`T-Learner, X-Learner, DR-Learner, LinearDML, CausalForestDML`) đều vượt RFM có ý nghĩa thống kê cao (`p < 0.05` đến `p < 0.001`) trên cả 2 nhánh Mens và Womens** (vượt từ `+$2.327` đến `+$14.446`!). Đồng thời trên Dunnhumby, quy luật `ATC > ATT` và khử `>93%` nhiễu VIP cũng được kiểm chứng lặp lại trên **3/3 (100%) chiến dịch lịch sử (`Campaign 8 · 13 · 18`)** và `Propensity-Adaptive X-Learner OOF DR-OPE` đạt `Qini +9.005,4` (`Top-30% DR Lift +$78,39 > RFM +$72,69`)."*

### 3. Câu hỏi 3 — Trong bảng `Two-Way Fixed Effects Cannibalization` (Tab 2), vì sao ngành `FRZN MEAT/MEAT DINNERS` có `Direct Lift = -$20.80`?
- **Giải trình Kinh tế lượng:**
  > *"`Two-Way Fixed Effects (Store FE + Week FE)` khử sạch khác biệt cố định giữa các cửa hàng và mùa vụ chung toàn chuỗi, nhưng **chưa khử được nội sinh động cấp mặt hàng** khi quản lý siêu thị đưa nhóm thịt đông lạnh tồn kho bán chậm lên chương trình xả hàng. Vì vậy hệ thống trung thực gắn nhãn cảnh báo **'Khuyến mãi kém hiệu quả'** thay vì kết luận giảm giá làm sụt cầu; để khử nốt nội sinh động này ở bước nghiên cứu tiếp theo có thể kết hợp thêm biến công cụ (Instrumental Variables — ví dụ giá bán sỉ từ nhà sản xuất)."*

### 4. Câu hỏi 4 — Bộ `4/5 Fairness Quota Rebalancer` cân bằng đồng thời cả Tuổi và Thu nhập thế nào để đảm bảo hội tụ?
- **Giải trình Thuật toán Tối ưu:**
  > *"Trong `optimizer.py`, nhóm thiết kế thuật toán tối ưu rời rạc dẫn hướng bởi hàm thế hai tầng $(\Phi, \Psi)$: trong đó $\Phi = \sum \max(0, 0.80 - \text{DI}_g)$ đo tổng độ thiếu hụt dưới chuẩn 4/5 của mọi phân nhóm, còn $\Psi$ đo tổng tỷ lệ vượt trần của các nhóm dẫn đầu để phá thế hòa đa thuộc tính. Ở mỗi bước, thuật toán chỉ chấp nhận phép hoán đổi hộ khách hàng làm giảm nghiêm ngặt $(\Phi, \Psi)$ với tỷ suất hy sinh lợi nhuận thấp nhất trên mỗi đơn vị công bằng tăng thêm — nhờ vậy hội tụ hữu hạn sang `PASS` trong vài mili-giây mà không cần cài solver MILP nặng trên Cloud."*

### 5. Câu hỏi 5 — Cặp file `data/sample_real_uci_sme/` có nguồn gốc thế nào và vì sao quy đổi tỷ giá đơn vị bán lẻ?
- **Giải trình Dữ liệu:**
  > *"File 1 (`uci_online_retail_invoices.csv`) là **1.443 giỏ hóa đơn thực tế** trích từ bộ chuẩn học thuật **UCI Online Retail (`DOI: 10.24432/C5BW33`, CC BY 4.0)** giữ nguyên cột đơn giá gốc Bảng Anh `UnitPrice_GBP`, quy đổi theo thang đơn vị sức mua bán lẻ `1 GBP = 10.000 đ` để giỏ hàng khớp trực tiếp với thang voucher `40.000 đ` trên Tab 5 mà không chỉnh sửa bất kỳ giao dịch tháng 11 nào. File 2 mô phỏng nhật ký lọc nhóm chi tiêu cao trước ngày `01/11/2011` gửi thông báo — khi nạp vào Tab 5, báo cáo BI trừ ngang bị nhiễu báo dương `+103.016 đ`, còn CausalShield bóc tách ngay thiên lệch VIP và chặn lãng phí 214 khách tự mua."*

### 6. Câu hỏi 6 — Tỷ suất sinh lời `40,7%` được tính thế nào, đã thử trên khách hàng thật chưa và làm sao kiểm chứng trên chuỗi cửa hàng nhỏ?
- **Giải trình Tài chính & Thực nghiệm Pilot 2 Nhóm:**
  > *"Thứ nhất, `40,7%` được tính trên **lợi nhuận ròng sau khi nhân biên lãi gộp**, không tính trên doanh thu: với voucher `$5` và biên lãi `30%`, ngưỡng hòa vốn là `$16,67/hộ`. Hệ thống tự dừng ở đúng **684 hộ Persuadables** (chi thực `$3.420`), tạo doanh thu tăng thêm kỳ vọng `$16.035,74` → nhân biên lãi `30%` ra lãi gộp `$4.810,72` → trừ vốn `$3.420` còn **lãi ròng `+$1.390,72`**, chia cho `$3.420` ra đúng **`40,66% ≈ 40,7%`**.*
  > *Thứ hai, nhóm xin trả lời trung thực: `40,7%` là **ROI kỳ vọng ngoại tuyến** trên giao dịch thật của 2.500 hộ Dunnhumby, chưa chạy tiền thật tại cửa hàng Việt Nam; tuy nhiên thuật toán đã được kiểm chứng không vòng vo trên bộ thí nghiệm chia 2 nhóm thật **Hillstrom RCT (21.307 khách Holdout độc lập)** đạt **lãi thực `+$1.408,81` (`ROI 220,4%`)** ở ngân sách 20%.*
  > *Đặc biệt, tiếp thu góp ý chuẩn mực về thử nghiệm thực địa trước khi kết luận, ngay tại **Tab 3 và Tab 5** nhóm đã tích hợp sẵn nút **'Tách sẵn 20% Nhóm Đối chứng Pilot'** (dùng Stratified Block Rerandomization theo chi nhánh & mức chi tiêu cũ, giữ `|SMD| < 0,05`), xuất sẵn 2 file CSV **Nhóm A gửi mã (80%)** và **Nhóm B đối chứng không gửi (20%)** để chuỗi cửa hàng nhỏ chạy Pilot 2–4 tuần và đo thẳng ROI tiền thật trước khi nhân rộng."*

### 7. Câu hỏi 7 — Ở chế độ SME Việt Nam (mẫu 300 khách, 2.030 hóa đơn), vì sao số liệu văn bản (`+4.301.218 đ`, `ROI +143,4%`) lệch nhẹ so với Ảnh 4/5 (`+4.292.865 đ`, `ROI 143,1%`), và nhóm kiểm soát phương sai `CATE(x)` / đồ thị nhân quả ra sao trên cỡ mẫu nhỏ?
- **Giải trình Tính tất định & Kiểm soát Phương sai Mẫu nhỏ (`n = 300`):**
  > *"Dạ em cảm ơn thầy/cô đã đặt câu hỏi rất sắc về cả tính nhất quán số liệu lẫn kiểm soát phương sai trên cỡ mẫu nhỏ `n = 300`. Em xin trả lời ngắn gọn 2 ý chính ạ!*
  > *1. **Về độ lệch nhẹ giữa văn bản (`+4.301.218 đ, ROI +143,4%`) và Ảnh 4/5 (`+4.292.865 đ, ROI 143,1%`):** Mức chênh này chỉ là **`8.353 đ` (`0,19%`, ~`111 đ/khách` trên 75 khách)** ạ! Nguyên nhân là ở thời điểm chụp Ảnh 4/5, chế độ SME 300 khách tại Tab 5 huấn luyện trực tiếp tại chỗ với `CausalForestDML` và `LightGBM` ở chế độ đa luồng mặc định (`n_jobs = -1`), nên thứ tự cộng dồn dấu phẩy động đa luồng (`OpenMP/BLAS`) giữa **Linux Cloud** (nơi chụp ảnh) và **Windows cục bộ** (nơi xuất văn bản) xê dịch cực nhẹ ở vài ngưỡng chia lá ạ! Tuy nhiên, **75 khách nên tặng, 112 khách loại trừ và đồ thị `17/93` cạnh hoàn toàn bất biến**; đồng thời hiện tại nhóm **đã khóa cứng thực thi đơn luồng tất định (`n_jobs = 1`, `deterministic = True`, `force_col_wise = True`)** ngay trong mã nguồn để kết quả đồng nhất tuyệt đối **`+4.301.218 đ (ROI +143,4%)`** trên mọi hệ điều hành ạ!*
  > *2. **Về kiểm soát phương sai trên cỡ mẫu nhỏ `n = 300`:** Với **`CATE(x)`**, nhóm ép cây nông **`max_depth = 4`**, lá tối thiểu **`min_samples_leaf = max(8, n // 25)`** (`≥ 11` khách/lá) kết hợp **`honest splitting`** và `cross-fitting`; nếu tập chồng lấn dưới `80` khách thì tự động hạ bậc về **`LinearDML` phạt Ridge (`alpha = 10`)**, đồng thời lọc **`Overlap [0,05; 0,95]`**, chặn biên `[P1, P99]` và có chế độ **Thận trọng `LCB`** — bật `LCB` trên 300 khách vẫn giữ **`ROI +143,2%`** và đạt trọn **5/5 phản chứng** ạ! Với **Đồ thị nhân quả**, nhóm khóa chiều **`Z → T → Y`**, chuẩn hóa `log1p` + điều chuẩn `Ridge 1e-7`, giới hạn điều kiện `PC` tối đa `2` biến và **phạt Occam BIC (`k · ln 300`)** cắt từ **`93` xuống `17` cạnh**, đồng thời giữ **tập Back-door bảo thủ đầy đủ** khi chạy CATE kết hợp nút **Tách sẵn 20% Nhóm Đối chứng Pilot** để xác nhận trên thực địa ạ!"*

### 8. Câu hỏi 8 — Nhóm có thể giải thích sự khác nhau giữa khách hàng có khả năng mua cao và khách hàng thực sự tăng khả năng mua nhờ nhận voucher không?
- **Giải trình Bản chất Predictive ML vs. Causal Uplift (`Sure Things` vs. `Persuadables`):**
  > *"Dạ thưa Quý Ban Giám khảo, sự khác nhau giữa hai nhóm khách hàng này chính là ranh giới cốt lõi giữa **ML dự báo truyền thống** và **Suy luận Nhân quả** trong đề tài CausalShield của nhóm ạ!*
  > *1. **Khách hàng có khả năng mua cao (`Sure Things` — VIP vốn tự mua):** Là những người có mức chi tiêu nền rất lớn **ngay cả khi không nhận khuyến mãi** — tức dự báo $\hat{Y}(0)$ cao ạ! Nếu dùng RFM hay Predictive ML thông thường để lọc khách, doanh nghiệp sẽ ưu tiên gửi voucher cho đúng nhóm này và tự cắt mất biên lợi nhuận trên những đơn hàng khách vốn dĩ đã mua rồi ạ!*
  > *2. **Khách hàng thực sự tăng mua nhờ voucher (`Persuadables` — khách nhạy giá cần cú hích):** Được đo bằng **độ chênh lệch giữa hai kịch bản** của cùng một người $\text{CATE}(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ — tức không có mã thì mua ít, nhờ có voucher mới chi tiêu tăng vượt ngưỡng hòa vốn ạ!*
  > *3. **Số liệu thực tế trên 2.500 hộ Dunnhumby ở Tab 3:** Nhóm **Sure Things** (`782` hộ) có chi tiêu nền tới **`$704,88/tháng`** nhưng gửi voucher chỉ tăng thêm **`+$3,99/hộ`** (dưới xa hòa vốn `$16,67` nên lỗ ròng `-$3,80/hộ`). Ngược lại, nhóm **Persuadables** (`684` hộ) có chi tiêu nền chỉ **`$305,06/tháng`** nhưng nhờ voucher lại tăng thêm **`+$23,44/hộ` — cao gấp `5,9 lần`** (ví dụ Hộ `#438` tăng `+$36,88` so với Hộ VIP `#1864` nền `$2.152,51` chỉ tăng `+$5,88`) ạ! Nhờ tách rạch ròi $\hat{Y}(0)$ và $\hat{Y}(1) - \hat{Y}(0)$ bằng `CausalForestDML`, CausalShield tránh bẫy lỗ của `RFM` (`-$4.010`) và thu về lãi ròng **`+$1.390,72`** ạ!"*

### 9. Câu hỏi 9 — Một chủ cửa hàng nhỏ không rành về dữ liệu cần chuẩn bị những gì để dùng CausalShield, và họ dựa vào đâu để tin danh sách khách nên phát voucher? *(kèm góp ý đổi thuật ngữ dễ hiểu & thử nhỏ 1 cửa hàng thật có nhóm không nhận mã)*
- **Giải trình Khả năng Áp dụng SME, 3 Tầng Tin cậy & Nâng cấp Ngôn ngữ Chủ Shop:**
  > *"Dạ em xin cảm ơn câu hỏi và góp ý rất thực tế của thầy/cô ạ!*
  > *1. **Chủ cửa hàng nhỏ cần chuẩn bị gì?** Không cần biết lập trình hay xử lý dữ liệu phức tạp, chỉ cần xuất đúng **2 file CSV/Excel sẵn có** từ KiotViet / Sapo / Haravan: **File 1** là lịch sử hóa đơn (tối thiểu 3 cột: Mã khách/SĐT, Ngày mua, Thành tiền) và **File 2** là danh sách khách từng được gửi tin/voucher đợt cũ, sau đó nhập 3 con số quen thuộc (giá trị voucher, biên lãi gộp, ngân sách đợt tới) — hệ thống tự nhận diện cả cột tiếng Việt có dấu và mã hóa SĐT `SHA-256` ạ!*
  > *2. **Dựa vào đâu để tin danh sách phát voucher?** Qua **3 tầng minh bạch**: (i) Soi trực tiếp từng khách ở Tab 3 để trả lời câu hỏi **“gửi mã cho người này có thêm lợi nhuận không”** và lý do loại khách quen tự mua; (ii) Tự kiểm tra chéo **5/5 phép thử phản chứng** kèm chế độ **An toàn cao (`LCB`)** và kiểm chứng sinh lời thật trên **Hillstrom RCT (`21.307` khách Holdout)**; và (iii) **Tự kiểm chứng tiền thật qua Pilot 80/20** — vì lợi nhuận hiển thị trước chiến dịch là **ước tính**, nhóm đã gắn sẵn nút **“Tách sẵn 20% Nhóm Đối chứng Pilot”** ở Tab 3 & Tab 5 để chạy thử nhỏ trên 1 cửa hàng thật (80% nhận mã vs. 20% không nhận mã đối chứng cân bằng `|SMD| < 0,10`) trong 2–4 tuần rồi đo thẳng lãi tiền thật trước khi nhân rộng ạ!*
  > *3. **Tiếp thu góp ý ngôn ngữ dễ hiểu:** Nhóm đã Việt hóa mềm mại ngay trên Tab 3 & Tab 5 thành các câu hỏi trực diện như **“Gửi mã cho nhóm này có thêm lợi nhuận không?”**, **“Gửi mã có giúp mua thêm không?”**, **“Khách quen vốn tự mua — đừng tặng mã”** và gắn nhãn minh bạch **“Lợi nhuận ước tính trước chạy thử 80/20”** ạ!"*

---

## PHẦN 3 — GIẢI THÍCH NHANH VỀ NÚT “BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2”

1. **Nút ở đâu?** Ở **cuối Tab 3** (theo kịch bản lọc đang xem) và **giữa Tab 5** (ngay trên bảng danh sách khách SME).
2. **Tạo bằng cách nào?** Hàm `generate_monday_action_brief_html` trong `src/causalshield/brief_exporter.py` đọc trực tiếp số thực từ 4 tầng thuật toán trên RAM (**0% LLM ảo giác**), lọc toàn bộ chuỗi đầu vào qua `html.escape()` chống mã độc XSS, rồi đổ vào khuôn HTML5 + CSS `@page { size: A4 portrait }` không phụ thuộc thư viện PDF nặng.
3. **Dùng ra sao?** Chủ shop tải trong 1 giây, mở trên trình duyệt bấm `Ctrl+P` ra ngay **1 trang A4 gồm 3 hành động tuần mới** gửi thẳng vào nhóm Zalo quản lý chi nhánh.
