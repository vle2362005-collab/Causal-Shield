# ĐỘI C36: CAUSALSHIELD

- **Đội thi:** C36 — Bảng C (Khoa học Dữ liệu), HUTECH IT Got Talent
- **Bộ Slide trình chiếu chính thức (8 slide chính chuẩn `3p15s` + 2 slide Phụ lục Q&A = 10 slide):**
  - Bản Web tương tác trực tiếp (HTML5 v7 giàu hình ảnh, ít chữ, có ảnh 3 nguồn dữ liệu thật): `docs/CausalShield-C36-BanKet-Slides.html`
  - Cặp hóa đơn Quán Cafe Việt Nam thật (đã ẩn danh `SHA-256`, 0% PII, 0% sửa doanh thu) phục vụ quay Video Demo: `data/sample_real_cafe_vn/`
- **Chuẩn kiểm soát nhịp độ:** **`3 phút 15 giây` Slide (8 slide chính)** + **`1 phút 30 giây` Video Demo thao tác Web nói live đè tiếng (20s xác nhận thuật toán + 70s trải nghiệm Chủ Quán Cafe VN & SME)** = **về đích chuẩn ở `4 phút 45 giây`**, dư **15 giây** an toàn tuyệt đối!

---

## PHẦN 1 — KỊCH BẢN NÓI CÔ ĐỌNG ĐÃ MỞ NGOẶC GIẢI NGHĨA TỪ VIẾT TẮT (`3P15S` SLIDE + `1P30S` VIDEO = `4P45S`)

> **Quy ước luyện đọc:** Các cụm trong dấu ngoặc *(...)* là giải nghĩa tiếng Việt dễ hiểu để nắm rõ bản chất từng từ viết tắt. Mạch kể chuyện đi thẳng từ **Thực trạng & Bài toán (Slide 2 — nêu rõ nguồn Dunnhumby)** $\rightarrow$ **3 Nguồn Dữ liệu kèm ảnh bảng thực tế (Slide 3)** $\rightarrow$ **Hướng giải quyết: Kiến trúc & Thuật toán (Slide 4–5)** $\rightarrow$ **Kiểm chứng & Thực nghiệm (Slide 6–7)** $\rightarrow$ **Video Demo Chủ Quán Cafe VN `1p30s`** $\rightarrow$ **Cảm ơn (Slide 8)**!

### 1. THỰC TRẠNG, BÀI TOÁN & 3 NGUỒN DỮ LIỆU THỰC TẾ (0:00 – 1:15 · 75 giây)

**[0:00 – 0:15 | Slide 1 — Trang bìa]** *(15 giây)*
> Kính chào Quý Ban Giám khảo, em đại diện đội **C36** trình bày đề tài **CausalShield** — mảnh ghép trí tuệ nhân quả trên dữ liệu **POS** *(phần mềm máy tính tiền bán hàng)* sẵn có, giúp **SME** *(doanh nghiệp vừa và nhỏ)* **cảnh báo sớm sụt giảm có bảo chứng** và **tối ưu khuyến mãi sinh lời thật**.

**[0:15 – 0:45 | Slide 2 — Thực trạng 2 Điểm mù & Bài toán (Ghi rõ nguồn biểu đồ)]** *(30 giây)*
> Từ thực trạng doanh nghiệp nhỏ đều có dữ liệu bán hàng nhưng vướng hai điểm mù tốn tiền — **cả hai biểu đồ trên màn hình đều được trích xuất trực tiếp từ bộ dữ liệu bán lẻ thực tế Dunnhumby – The Complete Journey (`39,61` triệu bản ghi, `2.500` hộ gia đình ở Chiến dịch 18)**:
> **Thứ nhất**, cảnh báo ngưỡng cứng **BI** *(báo cáo kinh doanh truyền thống, giảm 20% mới báo)* khiến hàng mùa vụ báo động giả tới **14,22%**.
> **Thứ hai**, lọc khách theo **RFM** *(xếp hạng độ mới, tần suất, tổng tiền)* hay **ML** *(học máy)* dự báo thông thường chỉ tìm nhóm **Sure Things** *(782 hộ VIP vốn tự mua tới 705 đô nhưng tặng mã chỉ mua thêm 3,99 đô gây lỗ biên lãi)*, trong khi nhóm **Persuadables** *(684 hộ nhạy giá thực sự tăng mua nhờ mã)* tăng thêm tới **23,44 đô — gấp 5,9 lần**. Báo cáo trừ ngang báo ảo **+454,66 đô**, nhưng tác động thật chỉ **+7,51 đô** — lệch **98,3%**. Từ đó nhóm đặt bài toán: **cảnh báo sớm có bảo chứng** và **tách đúng nhóm khách tăng mua nhờ mã**.

**[0:45 – 1:15 | Slide 3 — 3 Nguồn Dữ liệu & Hình ảnh Dữ liệu Thực tế]** *(30 giây)*
> Để nghiên cứu và kiểm chứng chặt chẽ, hệ thống dùng **tam giác 3 nguồn dữ liệu thực tế** như các bảng mẫu trực tiếp trên màn hình:
> - **Nguồn 1 — Dunnhumby Complete Journey (Kaggle, Mỹ):** **39,61 triệu** dòng qua 8 bảng **CSV** *(bảng tính)* của **2.500 hộ** trong 2 năm để kiểm thử quy mô lớn và đa chiến dịch.
> - **Nguồn 2 — Hillstrom 64K RCT (MineThatData):** **64.000 khách** **RCT** *(thử nghiệm chia 2 nhóm ngẫu nhiên có đối chứng)* với **21.307 Holdout** *(tập chấm điểm độc lập)* để đo lãi thực không vòng vo.
> - **Nguồn 3 — Hóa đơn thật Quán Cafe Việt Nam (`Tiệm Cafe Độc & Lạ`):** Nhóm xin trực tiếp **32.178 hóa đơn thật** *(doanh thu **2,02 tỷ đồng** trong **42 tuần**, gồm **828 khách quen** lặp lại đã băm ẩn danh **SHA-256** không lộ **PII** — thông tin cá nhân, giữ nguyên 0% sửa doanh thu)* cùng bộ chuẩn **UCI Online Retail** để kiểm thử thực địa.

---

### 2. HƯỚNG GIẢI QUYẾT — KIẾN TRÚC 4 TẦNG & 5 CHẶNG THUẬT TOÁN (1:15 – 2:05 · 50 giây)

**[1:15 – 1:40 | Slide 4 — Kiến trúc Hệ thống 4 Tầng Filter-Coupled]** *(25 giây)*
> Để giải quyết bài toán trên cả dữ liệu lớn lẫn tệp **POS** quán nhỏ, hệ thống tổ chức theo kiến trúc **4 tầng liên kết trực tiếp (`Filter-Coupled`)**: Tầng 1 dùng **DuckDB** quét thẳng 2 GB dữ liệu không tràn RAM, khóa chặt thời gian `DAY < START_DAY`, dùng chuẩn **ITT** *(Intent-to-Treat — xét theo danh sách được gửi mã thay vì người đã dùng mã)*, giữ trọn **100% cỡ mẫu** bằng nhãn `"Unknown"` cho **68%** hộ thiếu nhân khẩu và mã hóa **SHA-256**. Tầng 2 cảnh báo sớm, Tầng 3 khám phá và ước lượng nhân quả, Tầng 4 tối ưu ngân sách và tách **Pilot 80/20** — nén **UI Cache** *(bộ nhớ đệm giao diện)* còn **0,39 MB** và đạt **64/64 bài kiểm thử**.

**[1:40 – 2:05 | Slide 5 — Bản đồ 5 Chặng Thuật toán & Đồ thị DAG Thực tế]** *(25 giây)*
> Về các thuật toán Khoa học Dữ liệu áp dụng qua 5 chặng, nhóm chốt **3 quyết định kỹ thuật sát dữ liệu bán lẻ**:
> - Một là dùng **Weighted Conformal** *(dự báo khoảng tin cậy có trọng số thời gian của Barber 2023)* giúp dải cảnh báo tự co giãn theo mùa vụ.
> - Hai là **chủ động bác bỏ LiNGAM** *(thuật toán khám phá nhân quả tuyến tính)* vì nhận mã là nhị phân 0/1, thay bằng khóa thời gian kết hợp **PC và GES BIC** *(kiểm định độc lập và cắt cạnh thừa theo nguyên lý tiết kiệm)* dựng **DAG** *(đồ thị nhân quả)* giữ **34/103 cạnh** và định danh 3 biến gây nhiễu thật.
> - Ba là dùng **X-Learner** *(mô hình nhân quả thích ứng mất cân bằng)* trên miền chồng lấn **Crump** để chặn nổ sai số ở nhóm VIP.

---

### 3. KIỂM CHỨNG TOÁN HỌC & THỰC NGHIỆM ĐỐI CHỨNG (2:05 – 3:05 · 60 giây)

**[2:05 – 2:40 | Slide 6 — Kiểm chứng Hợp lệ & Thực nghiệm Đối đầu (3 Biểu đồ)]** *(35 giây)*
> Về **Kiểm chứng toán học**: nhóm kéo **Max SMD** *(độ lệch chuẩn hóa tối đa giữa hai nhóm)* từ **1,50 xuống 0,10** — cân bằng **17/18 biến dưới ngưỡng 0,10** *(riêng `age_Other = 0,1006`)*, vượt trọn **5/5 kiểm định phản chứng kép** trên cả **OLS** *(hồi quy tuyến tính)* lẫn **DML** *(Double Machine Learning — học máy khử nhiễu hai bước)*, và khử **96,2% sai lệch** trên **21.307** khách đối chứng độc lập Hillstrom **RCT**.
> Về **Thực nghiệm đối đầu**: cảnh báo sớm đạt **WAPE** *(tỷ lệ sai số tổng doanh số)* **8,06%** tốt hơn mốc cơ sở **8,35%**, độ phủ **88,7%**, giảm **4,1 lần báo giả** xuống còn **3,43%** và sớm **5 tuần**. Trên **42 kịch bản Hillstrom** kiểm định **Bootstrap CI** *(khoảng tin cậy lặp mẫu)*, khi chi phí mã **1,50–3 đô**, **19/20 cặp mô hình nhân quả** thắng RFM có ý nghĩa thống kê (`p < 0,05`; riêng voucher **3 đô cả 5/5 mô hình đạt `p < 0,001`**), Top-20% đạt lãi thực **+1.409 đô**.

**[2:40 – 3:05 | Slide 7 — Tổng quát hóa 3 Chiến dịch, Quán Cafe VN & Cầu nối Demo SME]** *(25 giây)*
> Tổng quát hóa trên **3/3 chiến dịch lịch sử** (`Campaign 8, 13, 18`), cả 3 đều khử **93,2%–98,3% nhiễu VIP** với **ATC** *(nhóm bỏ quên)* luôn cao hơn **ATT** *(nhóm cũ đã gửi)* — bỏ lỡ **69,9%** khách vàng, **OOF DR-OPE** đạt **+9.005**. **Two-Way FE** *(hiệu ứng cố định hai chiều)* phát hiện ăn mòn kệ hàng trung bình **35%** *(riêng Sữa tươi lan tỏa Halo dương **+13,13 đô**)*, còn **Công bằng 4/5** đạt **PASS** chỉ tốn **1,02%** lãi. Đặc biệt, trên **32.178 hóa đơn thật Quán Cafe Độc & Lạ**, Conformal giảm **10 lần báo giả** (`34,1% → 3,41%`) và phép thử Placebo tự phanh gấp cứu **+1,00 triệu đ** so với RFM. Mời Quý BGK xem **Video 1 phút 30 giây** trải nghiệm trực tiếp cho **chủ quán không rành dữ liệu** ạ!

---

### 4. VIDEO DEMO WEB `1 PHÚT 30 GIÂY` — `20S` XÁC NHẬN THUẬT TOÁN + `70S` TRỌNG TÂM CHỦ QUÁN CAFE VN & SME (3:05 – 4:35 · 90 giây)

| Nhịp & Giây | Thao tác quay trên Web | Khung KHOANH ĐỎ trên Video | Lời bạn nói LIVE đè lên Video *(đã mở ngoặc từ viết tắt)* |
|---|---|---|---|
| **Nhịp 1 — Xác nhận Tab 1 & Tab 2**<br>`0:00 – 0:20`<br>*(20 giây)* | Lướt mượt **Tab 1** (KPI `WAPE 8,06%`, `Báo giả 3,43%`, SHAP + nút `Mở Tab 3`) $\rightarrow$ lướt **Tab 2** (`DAG 34 cạnh`, `5/5 Refutations PASS`, `p = 0,0000`). | **Khoanh đỏ #1:** Thẻ `WAPE 8,06%` + `Báo giả 3,43%`.<br>**Khoanh đỏ #2:** `DAG 34 cạnh` + `5/5 PASS` + `Bootstrap p = 0,0000`. | *"Đầu tiên, khung khoanh đỏ trên **Tab 1 và Tab 2** xác nhận toàn bộ thuật toán vừa báo cáo đang chạy thật: cảnh báo **Conformal** sai số **WAPE** *(tỷ lệ sai số tổng doanh số)* **8,06%**, báo giả **3,43%** nối thẳng sang Tab 3 giải cứu, cùng **DAG** *(đồ thị nhân quả)* 34 cạnh, **5/5 phản chứng PASS** và kiểm định **Bootstrap**."* |
| **Nhịp 2 — TRỌNG TÂM CHỦ QUÁN (1): Hóa đơn thật Quán Cafe Độc & Lạ (Tab 5 → Tab 1)**<br>`0:20 – 0:55`<br>*(35 giây)* | Mở **Tab 5** (`Dữ liệu Doanh nghiệp`), kéo-thả 2 tệp trong `data/sample_real_cafe_vn/` (`cafe_doc_la_invoices_sha256.csv` 31.900 đơn + `cafe_doc_la_placebo_vip_log.csv`), nhập mã `15.000 đ` · biên `55%` · ngân sách `1.500.000 đ` $\rightarrow$ bấm chạy (`~2,5 giây`!) → mở nhanh **Tab 1** trỏ `8` điểm cảnh báo thật (`CÀ PHÊ`, `ĐÁ XAY`, `TRÀ SỮA`, `NƯỚC ÉP`, `WAPE 17,53% < Naive 17,92%`, báo giả `3,41%`). | **Khoanh đỏ #3:** 2 tệp hóa đơn thật Quán Cafe VN đã ẩn danh `SHA-256` (`31.900` đơn) + `8` điểm cảnh báo thật ở Tab 1 (`WAPE 17,53% < Naive 17,92%`).<br>**Khoanh đỏ #4:** Bảng so sánh: `RFM` lỗ **`-1.001.237 đ`** vs. **CausalShield tự phanh gấp `0 đ` (cứu `+1,00 triệu đ`, loại `369` khách tự uống)**! | *"Và đây là trải nghiệm thực tế cho một **chủ quán cafe không rành dữ liệu**: chủ quán kéo-thả thẳng tệp **31.900 hóa đơn thật** của **Tiệm Cafe Độc & Lạ** *(đã băm ẩn danh **SHA-256**, giữ nguyên 0% sửa doanh thu)*. Ở **Tab 1**, Conformal tự thắng mốc **Naive** (`17,53%` vs `17,92%`), giảm **10 lần báo giả** xuống **3,41%** và bắt trúng **8 điểm sụt giảm thật** ở `CÀ PHÊ`, `ĐÁ XAY`, `TRÀ SỮA`, `NƯỚC ÉP`. Sang khuyến mãi, vì quán chưa từng phát voucher thật *(tác động thật bằng 0 đồng)*, khi thử tình huống giả lập gửi mã vào nhóm **VIP**, cách làm cũ **RFM** vẫn đốt **1,5 triệu đồng** gây lỗ hơn **1 triệu đồng**; còn **CausalShield** tự bóc trần tác động thật bằng **0 (`-885 đ`)** và **tự động phanh gấp không chi 1 đồng nào — loại 369 khách vốn tự uống**, đúng nghĩa **Lá chắn Nhân quả** giữ tiền cho chủ quán!"* |
| **Nhịp 3 — TRỌNG TÂM CHỦ QUÁN (2): Sau đợt 1 (SME VNĐ), Tab 3 dễ hiểu, Pilot 80/20 & Bản tin A4**<br>`0:55 – 1:30`<br>*(35 giây)* | Bấm 1 nút **`Chạy thử mẫu SME (300 khách - VNĐ)`** ở Tab 5 (trỏ `75` khách nên tặng / `112` khách loại, lãi ước tính `+4,30 triệu đ`, vượt VIP `+7,52 triệu đ`) $\rightarrow$ sang **Tab 3** trỏ câu hỏi **“Gửi mã cho khách này có thêm lợi nhuận không?”** + nút **`An toàn cao (LCB)`** $\rightarrow$ bấm **`Tách sẵn 20% Nhóm Đối chứng Pilot`** & trỏ nút **`Tải Bản tin Hành động Sáng Thứ 2 (1 trang A4)`**. | **Khoanh đỏ #5:** Câu hỏi dễ hiểu ở Tab 3 + nút **An toàn cao LCB**.<br>**Khoanh đỏ #6:** Khung **Pilot 80/20** (`80%` gửi / `20%` đối chứng) & nút **Bản tin A4**. | *"Và khi quán đã có dữ liệu sau đợt khuyến mãi đầu tiên *(như bộ mẫu **SME 300 khách VNĐ**)*, hệ thống trả ngay **75 khách nên tặng** và **112 khách loại trừ** *(lãi ước tính **+4,30 triệu đồng**, lời hơn tặng **VIP** **+7,52 triệu đồng**)*. Sang **Tab 3**, mọi thuật ngữ đều đổi sang câu hỏi dễ hiểu **‘Gửi mã cho khách này có thêm lợi nhuận không?’** kèm nút **An toàn cao LCB** *(chỉ chọn khách chắc lời nhất)*. Đặc biệt, vì lãi hiện là **ước tính**, chủ quán bấm **‘Tách sẵn 20% Nhóm Đối chứng Pilot’** để chạy thử nhỏ 2 đến 4 tuần đo tiền thật, và tải **Bản tin Sáng Thứ 2** gọn **1 trang A4** *(0% AI/LLM bịa số)* gửi thẳng vào nhóm Zalo giao ban ạ!"* |

---

### 5. CHỐT HẠ (4:35 – 4:45 · 10 giây)

**[4:35 – 4:45 | Slide 8 — Cảm ơn]** *(10 giây)*
> Với chi phí vận hành chỉ **10 đến 30 đô một tháng** không cần **GPU** *(máy chủ đồ họa đắt tiền)*, CausalShield giúp doanh nghiệp nhỏ ứng dụng trí tuệ nhân quả ngay trên dữ liệu bán hàng sẵn có. Em xin cảm ơn và kính mời Quý Ban Giám khảo đặt câu hỏi hoặc yêu cầu kiểm tra thao tác trực tiếp trên Web ạ!

---

## PHẦN 2 — HỎI ĐÁP CHUYÊN SÂU VỀ THỐNG KÊ NHÂN QUẢ & KINH TẾ LƯỢNG (TECHNICAL Q&A)

### 1. Câu hỏi 1 — Vì sao `ate_discovered = -$4.68` khác `ate_full_backdoor = +$7.51` & đường cong `Cinelli-Hazlett OVB` cắt mốc 0 ở `0.25×`?
- **Giải trình Thống kê:**
  > *"Hai con số này phản ánh cùng một sự thật thống kê mà hệ thống đã công khai minh bạch bằng khoảng tin cậy 95% `[-$50.49, +$65.52]` ngay trên thẻ ATE: **tác động trung bình toàn cục (`ATE`) trên toàn bộ 2.500 hộ là nhỏ và không khác 0 có ý nghĩa thống kê**, vì hơn 70% khách hàng là VIP tự mua hoặc không phản hồi làm loãng trung bình. Chính vì phát đại trà toàn tệp là mong manh và dễ lỗ, CausalShield **tuyệt đối không ra quyết định dựa trên ATE toàn cục**, mà lọc riêng phân khúc dị biệt **Persuadables** có CATE cao vượt ngưỡng hòa vốn, đồng thời trang bị chế độ **Thận trọng LCB** ở Tab 3 chỉ chọn 48 hộ có cận dưới khoảng tin cậy vẫn sinh lời chắc chắn (đẩy ROI lên `76,9%`)."*

### 2. Câu hỏi 2 — Trên bảng Hillstrom RCT ở Tab 2, vì sao ở mức 30% ngân sách `RFM (+$1.972)` nhỉnh hơn `CausalShield (+$1.908)`?
- **Giải trình Thực nghiệm & Ma trận Ablation 5 Mô hình × 2 Nhánh × 3 Chi phí (Paired Bootstrap 95% CI):**
  > *"Nhóm công khai đầy đủ cả 3 mốc 20%, 30%, 50% cùng **Ma trận Ablation 42 kịch bản (`5 Mô hình Nhân quả × 2 Nhánh Mens/Womens × 3 Bậc Chi phí $0.15 · $1.50 · $3.00` kèm Paired Bootstrap 95% CI & p-value)** ngay trên Tab 2. Ở chi phí gửi email siêu rẻ `$0.15`, tặng nhầm VIP tự mua gần như không tốn vốn nên khoảng tin cậy 95% của các mô hình nhân quả và RFM giao nhau (`p ≥ 0.34`, không có khác biệt ý nghĩa thống kê); riêng ở ngân sách hẹp **Top 20%** (`+$1.409` vs `+$1.304`) hoặc **50%** (`+$2.998` vs `+$2.688`), CausalShield vẫn nhỉnh hơn RFM và bỏ xa PredictiveML (`Qini +1.161` vs `-739`). Đặc biệt, ngay khi chi phí mã tiến tới ngưỡng bán lẻ thực tế **SMS/ZNS Mini-Coupon (`$1.50`)** hoặc **Voucher tiền mặt (`$3.00`)**, RFM lập tức lỗ sâu từ `-$4.951` đến `-$14.446`, trong khi **19/20 cặp mô hình nhân quả (`T-Learner, X-Learner, DR-Learner, LinearDML, CausalForestDML` trên 2 nhánh Mens/Womens — riêng `T-Learner` ở `Mens $1.50` có `p = 0,07`) đều vượt RFM có ý nghĩa thống kê cao (`p < 0,05`, riêng mức `$3.00` cả 5/5 mô hình đạt `p < 0,001`)**, vượt từ `+$2.327` đến `+$14.446`! Đồng thời trên Dunnhumby, quy luật `ATC > ATT` và khử `93,2%–98,3%` nhiễu VIP cũng được kiểm chứng lặp lại trên **3/3 (100%) chiến dịch lịch sử (`Campaign 8 · 13 · 18`)** và `Propensity-Adaptive X-Learner OOF DR-OPE` đạt `Qini +9.005,4` (`Top-30% DR Lift +$78,39 > RFM +$72,69`)."*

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

### 10. Câu hỏi 10 — Tỷ lệ báo động giả chung là `3,92%`. Nhóm kiểm tra thế nào để biết có ngành hàng nào thường xuyên vượt ngưỡng `5%`?
- **Giải trình Phân rã từng Chuỗi (Marginal vs. Group-Conditional Conformal) & Minh bạch Giới hạn Toán học:**
  > *"Dạ thưa Quý Ban Giám khảo, câu hỏi này trúng đúng điểm yếu giữa bảo chứng gộp (`marginal`) và bảo chứng theo từng ngành (`group-conditional`) của Conformal Prediction ạ! Nhóm xin giải trình trung thực 3 bước:*
  > *1. **Chống lệch giữa các ngành đã tích hợp trong `forecasting.py` & Tab 1:** Nhóm đo độ đồng đều cấp từng chuỗi `Cụm × Ngành hàng` bằng `series_coverage_std` và nâng cấp từ `Global Conformal (3,92% = 8/204)` lên **`Locally-Adaptive Weighted Conformal` (Barber 2023)** chia phần dư cho `local_sigma` từng ngành + trọng số thời gian `0,90^Δt` → giảm báo giả chung còn **`3,43%` (`7/204`)** và giảm **`27,7%`** độ lệch độ phủ giữa 17 chuỗi (`14,66% → 10,60%`) ạ!*
  > *2. **Hậu kiểm phân rã 17 chuỗi × 12 tuần hiệu chuẩn bằng kiểm định Nhị thức một phía (`H0: p ≤ 5%`, xét đa kiểm định `BH-FDR`):** `14/17` chuỗi báo giả `0%`; `SEAFOOD (1/12, p = 0,46 → về 0% sau Adaptive)` và `FLORAL (2/12, p = 0,12)` chưa đủ cơ sở kết luận vượt `5%`; duy nhất `CLUSTER_2 × GROCERY` vượt rõ (`5/12, p = 0,0002` → `4/12, p = 0,0022`), nhưng soi dữ liệu gốc là **sụt giảm cấu trúc thật (`$433,5 → $257,9 → $233,1/tuần`)** chứ không phải nhiễu giả ạ!*
  > *3. **Minh bạch giới hạn cỡ mẫu `12` tuần & hướng mở rộng:** Với `12` tuần hiệu chuẩn/ngành, về toán học không thể tách phân vị `95%` riêng cho từng ngành (`⌈13×0,95⌉/12 = 13/12 > 1`, cần tối thiểu `19` tuần), nên hiện hệ thống chuẩn hóa `local_sigma` rồi gộp `204` điểm; khi vận hành dài hạn (`≥ 26–52` tuần/ngành), nếu kiểm định định kỳ báo ngành nào vượt `5%` (`p < 0,05`) mà không suy giảm thật thì tách phân vị riêng **Mondrian Conformal** hoặc cập nhật ngưỡng thích ứng theo tuần **ACI** ạ!"*

---

## PHẦN 3 — GIẢI THÍCH NHANH VỀ NÚT “BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2”

1. **Nút ở đâu?** Ở **cuối Tab 3** (theo kịch bản lọc đang xem) và **giữa Tab 5** (ngay trên bảng danh sách khách SME).
2. **Tạo bằng cách nào?** Hàm `generate_monday_action_brief_html` trong `src/causalshield/brief_exporter.py` đọc trực tiếp số thực từ 4 tầng thuật toán trên RAM (**0% LLM ảo giác**), lọc toàn bộ chuỗi đầu vào qua `html.escape()` chống mã độc XSS, rồi đổ vào khuôn HTML5 + CSS `@page { size: A4 portrait }` không phụ thuộc thư viện PDF nặng.
3. **Dùng ra sao?** Chủ shop tải trong 1 giây, mở trên trình duyệt bấm `Ctrl+P` ra ngay **1 trang A4 gồm 3 hành động tuần mới** gửi thẳng vào nhóm Zalo quản lý chi nhánh.
