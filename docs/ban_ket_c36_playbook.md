# ĐỘI C36: CAUSALSHIELD

- **Đội thi:** C36 — Bảng C (Khoa học Dữ liệu), HUTECH IT Got Talent
- **Bộ Slide trình chiếu chính thức (7 slide chính chuẩn `3p15s` + 2 slide Phụ lục Q&A = 9 slide):**
  - Bản Web tương tác trực tiếp (HTML5 v6 giàu hình ảnh, ít chữ): `docs/CausalShield-C36-BanKet-Slides.html`
  - Bản PDF / PowerPoint lưu trữ đối chiếu: `docs/CausalShield-C36-BanKet-Slides.pdf`, `docs/CausalShield-C36-BanKet.pptx`
- **Chuẩn kiểm soát nhịp độ:** **`3 phút 15 giây` Slide (~430 từ)** + **`1 phút 30 giây` Video Demo thao tác Web nói live đè tiếng (4 nhịp · 6 khung khoanh đỏ)** = **về đích chuẩn ở `4 phút 45 giây`**, dư **15 giây** an toàn tuyệt đối!

---

## PHẦN 1 — KỊCH BẢN NÓI CÔ ĐỌNG ĐÃ MỞ NGOẶC GIẢI NGHĨA TỪ VIẾT TẮT (`3P15S` SLIDE + `1P30S` VIDEO = `4P45S`)

> **Quy ước luyện đọc:** Các cụm trong dấu ngoặc *(...)* là giải nghĩa tiếng Việt dễ hiểu để nắm rõ bản chất từng từ viết tắt. Tổng phần lời nói chính đã căn đúng **`3 phút 15 giây` cho 7 Slide ít chữ giàu hình** + **`1 phút 30 giây` nói live đè lên Video Demo** (**30s đầu** nhắc nhẹ xác nhận thuật toán · **60s trọng tâm** nhấn mạnh thao tác & giá trị thực tế cho chủ shop SME) = **`4 phút 45 giây`**!

### 1. NGHIÊN CỨU — BÀI TOÁN, KIẾN TRÚC & THUẬT TOÁN (0:00 – 1:45 · 105 giây)

**[0:00 – 0:15 | Slide 1 — Trang bìa]** *(15 giây)*
> Kính chào Quý Ban Giám khảo, em đại diện đội **C36** trình bày đề tài **CausalShield** — mảnh ghép trí tuệ nhân quả trên dữ liệu **POS** *(phần mềm máy tính tiền bán hàng)* sẵn có, giúp **SME** *(doanh nghiệp vừa và nhỏ)* **cảnh báo sớm sụt giảm có bảo chứng** và **tối ưu khuyến mãi sinh lời thật**.

**[0:15 – 0:50 | Slide 2 — 2 Điểm mù & Khác biệt `Sure Things` vs. `Persuadables`]** *(35 giây)*
> Doanh nghiệp nhỏ đều có dữ liệu bán hàng nhưng vướng hai điểm mù tốn tiền.
> **Thứ nhất**, báo cáo **BI** *(báo cáo kinh doanh truyền thống)* đặt ngưỡng cứng *"giảm 20% mới báo"* khiến hàng mùa vụ báo động giả tới **14,22%**.
> **Thứ hai**, lọc khách bằng **RFM** *(xếp hạng theo độ mới, tần suất, tổng tiền mua)* hay **ML** *(học máy)* dự báo thông thường chỉ tìm nhóm **Sure Things** *(khách quen vốn tự mua)* có sức mua nền cao. Trên 2.500 hộ Dunnhumby, nhóm này tự mua tới **705 đô** nhưng tặng mã chỉ mua thêm **3,99 đô** gây lỗ biên lãi; còn nhóm **Persuadables** *(khách thực sự tăng mua nhờ mã)* tăng thêm tới **23,44 đô — gấp 5,9 lần**. Báo cáo trừ ngang báo ảo **+454,66 đô**, nhưng tác động thật chỉ **+7,51 đô** — lệch **98,3%**.

**[0:50 – 1:15 | Slide 3 — Kiến trúc 4 Tầng & 3 Nguồn Dữ liệu]** *(25 giây)*
> Hệ thống chạy theo kiến trúc **4 tầng liên kết trực tiếp** trên 3 nguồn dữ liệu: **39,6 triệu** bản ghi siêu thị Dunnhumby, **64.000** khách **RCT** *(thử nghiệm chia 2 nhóm ngẫu nhiên có đối chứng)* Hillstrom, và tệp **CSV** *(bảng tính xuất ra)* từ KiotViet / dữ liệu hóa đơn thật **UCI** *(bộ bán lẻ thực tế tại Anh)*. Công cụ **DuckDB** quét trực tiếp 2 GB dữ liệu không tràn RAM, chặn rò rỉ thời gian, dùng chuẩn **ITT** *(Intent-to-Treat — xét theo danh sách được gửi mã thay vì người đã dùng mã)*, giữ trọn **100% cỡ mẫu** bằng nhãn `"Unknown"` cho **68%** hộ thiếu nhân khẩu, ẩn danh số điện thoại bằng **SHA-256** *(mã hóa băm một chiều)* không lộ **PII** *(thông tin cá nhân)*, nén **UI Cache** *(bộ nhớ đệm giao diện)* còn **0,39 MB** và đạt **63/63 bài kiểm thử**.

**[1:15 – 1:45 | Slide 4 — Bản đồ 5 Chặng Thuật toán & Đồ thị DAG]** *(30 giây)*
> Về phương pháp nghiên cứu, nhóm kết hợp các thuật toán theo 5 chặng với **3 quyết định kỹ thuật then chốt**:
> - Một là dùng **Weighted Conformal** *(dự báo khoảng tin cậy có trọng số theo thời gian của Barber 2023)* giúp dải cảnh báo tự co giãn theo mùa vụ.
> - Hai là **chủ động bác bỏ LiNGAM** *(thuật toán khám phá nhân quả tuyến tính)* vì hành động gửi mã là nhị phân có/không, thay bằng khóa thời gian kết hợp **PC và GES BIC** *(kiểm định độc lập và cắt cạnh thừa theo nguyên lý tiết kiệm)* để dựng **DAG** *(đồ thị nhân quả)* giữ **34/103 cạnh** từ dữ liệu.
> - Ba là dùng **X-Learner** *(mô hình nhân quả thích ứng mất cân bằng hai nhóm)* trên miền chồng lấn **Crump** để chặn nổ sai số ở nhóm khách VIP.

---

### 2. KIỂM CHỨNG TOÁN HỌC & THỰC NGHIỆM ĐỐI CHỨNG (1:45 – 3:05 · 80 giây)

**[1:45 – 2:25 | Slide 5 — Kiểm chứng Hợp lệ & Thực nghiệm Đối đầu (3 Biểu đồ)]** *(40 giây)*
> Về **Kiểm chứng toán học**: nhóm kéo **Max SMD** *(độ lệch chuẩn hóa tối đa giữa hai nhóm)* từ **1,50 xuống 0,10** — cân bằng **17/18 biến dưới ngưỡng 0,10** *(riêng 1 biến phụ `age_Other` đạt 0,1006)* như biểu đồ chấm xanh bên trái, vượt trọn **5/5 kiểm định phản chứng kép** trên cả **OLS** *(hồi quy tuyến tính)* lẫn **DML** *(Double Machine Learning — học máy khử nhiễu hai bước)*, và khử **96,2% sai lệch** trên **21.307** khách đối chứng độc lập Hillstrom **RCT**.
> Về **Thực nghiệm so sánh**: ở biểu đồ giữa, cảnh báo sớm đạt **WAPE** *(tỷ lệ sai số tổng doanh số)* **8,06%** tốt hơn mốc cơ sở **8,35%**, độ phủ **88,7%**, giảm **4,1 lần báo giả** xuống còn **3,43%** và phát hiện sớm **5 tuần**. Ở biểu đồ phải, trên **42 kịch bản Hillstrom** có kiểm định **Bootstrap CI** *(khoảng tin cậy lặp mẫu)*, khi chi phí mã từ **1,50 đến 3 đô**, **19/20 cặp mô hình nhân quả** thắng cách tặng VIP có ý nghĩa thống kê (`p < 0,05`) — riêng ở mức **voucher 3 đô cả 5/5 mô hình đều thắng áp đảo `p < 0,001`**, Top-20% đạt lãi thực **+1.409 đô**.

**[2:25 – 3:05 | Slide 6 — Tổng quát hóa 3 Chiến dịch & Chuyển sang Trải nghiệm SME]** *(40 giây)*
> Khi lặp lại trên **3/3 chiến dịch lịch sử** (`Campaign 8, 13 và 18`) của bộ 39,6 triệu bản ghi, cả 3 đều khử từ **93,2% đến 98,3% nhiễu VIP** và nhất quán quy luật: **ATC** *(hiệu ứng trên nhóm khách bị bỏ quên chưa gửi mã)* luôn cao hơn **ATT** *(hiệu ứng trên nhóm cũ đã gửi mã)* — riêng chiến dịch 18 cao gấp **2,34 lần** và bỏ lỡ **69,9%** khách hàng vàng, kèm điểm **OOF DR-OPE** *(đánh giá chính sách ngoại tuyến chéo)* đạt **+9.005**.
> Biểu đồ giữa dùng **Two-Way FE** *(hiệu ứng cố định hai chiều theo cửa hàng và tuần)* phát hiện tỷ lệ tự ăn thịt kệ hàng trung bình **35%** *(riêng Sữa tươi còn lan tỏa Halo dương **+13,13 đô**)*, còn thuật toán **Công bằng 4/5** đạt chuẩn trên mọi nhóm tuổi và thu nhập mà chỉ tốn **1,02%** lợi nhuận.
> Mọi con số lợi nhuận hiện tại đều là **ước tính trước chiến dịch** — sau đây mời Quý Ban Giám khảo xem **Video 1 phút 30 giây** để thấy rõ khi một **chủ cửa hàng nhỏ** trực tiếp dùng Web này thì họ thao tác ra sao và nhận về được giá trị gì ạ!

---

### 3. VIDEO DEMO WEB `1 PHÚT 30 GIÂY` — `30S` NHẮC NHẸ THUẬT TOÁN + `60S` TRỌNG TÂM DOANH NGHIỆP SME (3:05 – 4:35 · 90 giây)

| Nhịp & Giây | Thao tác quay trên Web | Khung KHOANH ĐỎ trên Video | Lời bạn nói LIVE đè lên Video *(đã mở ngoặc từ viết tắt)* |
|---|---|---|---|
| **Nhịp 1 — Nhắc nhẹ Tab 1**<br>`0:00 – 0:15`<br>*(15 giây)* | Mở **Tab 1**, rê nhanh qua KPI và biểu đồ, bấm nút xanh `Mở Tab 3 tối ưu`. | **Khoanh đỏ #1:** Thẻ `WAPE 8,06%` + `Báo giả 3,43%` + nút nối `Mở Tab 3`. | *"Đầu tiên trên **Tab 1**, khung khoanh đỏ xác nhận hệ thống cảnh báo sụt giảm đang chạy thật với sai số **WAPE** *(sai số tổng doanh số)* **8,06%**, báo giả chỉ **3,43%**, chỉ thẳng nguyên nhân bằng **SHAP** *(biểu đồ yếu tố kéo giảm)* và bấm 1 nút chuyển sang cứu doanh số ở Tab 3."* |
| **Nhịp 2 — Nhắc nhẹ Tab 2**<br>`0:15 – 0:30`<br>*(15 giây)* | Cuộn mượt **Tab 2** lướt qua đồ thị nhân quả $\rightarrow$ dải `ATC > ATT` $\rightarrow$ bảng 3 chiến dịch & bảng `p = 0,0000`. | **Khoanh đỏ #2:** Khung `ATC gấp 2,34× ATT` & `5/5 Refutations PASS` + `p = 0,0000`. | *"Sang **Tab 2**, toàn bộ phần kiểm chứng vừa báo cáo đều minh bạch trực tiếp tại đây: từ **DAG** *(đồ thị nhân quả)* 34 cạnh, **ATC** *(nhóm bỏ quên)* gấp **2,34 lần**, đến **5/5 phép thử phản chứng** và kiểm định **Bootstrap** *(kiểm định lặp mẫu)*."* |
| **Nhịp 3 — TRỌNG TÂM SME (1): Thao tác & Lãi cầm tay**<br>`0:30 – 1:00`<br>*(30 giây)* | **Gạt 1 click sang `Doanh nghiệp SME (VNĐ)`** ở thanh trái $\rightarrow$ mở **Tab 5**: trỏ 2 ô tải tệp **CSV** + 3 ô tiền $\rightarrow$ cuộn xuống 2 bảng **NÊN TẶNG** (`75` khách) và **KHÔNG TỐN MÃ** (`112` khách). | **Khoanh đỏ #3:** 2 ô nạp tệp KiotViet/Sapo + 3 ô thông số.<br>**Khoanh đỏ #4:** Thẻ **Lợi nhuận ước tính `+4,30 triệu đ` (lời hơn tặng VIP `+7,52 triệu đ`)** + 2 bảng danh sách. | *"Và đây là điều quan trọng nhất khi một **chủ cửa hàng nhỏ không rành dữ liệu** dùng Web. Chuyển 1 nút sang chế độ **SME** *(doanh nghiệp nhỏ — VNĐ)* ở **Tab 5**: chủ shop chỉ kéo thả đúng **2 tệp CSV** *(bảng tính)* xuất sẵn từ KiotViet hay Sapo — gồm lịch sử hóa đơn và danh sách từng gửi mã cũ — rồi gõ **3 con số quen thuộc** là giá trị mã, biên lãi và ngân sách. Sau vài giây, hệ thống tự mã hóa số điện thoại để bảo mật và trả về ngay **2 danh sách rõ ràng**: **75 khách nên gửi mã** vì sẽ mua thêm, và **112 khách cần loại ra** vì vốn tự mua — giúp chủ shop giữ lại tiền biên lãi với lợi nhuận ước tính **+4,30 triệu đồng**, lời hơn cách tặng **VIP** cũ tới **7,52 triệu đồng**."* |
| **Nhịp 4 — TRỌNG TÂM SME (2): Tin cậy, Pilot 80/20 & Bản tin A4**<br>`1:00 – 1:30`<br>*(30 giây)* | Sang **Tab 3** (VNĐ): trỏ thẻ **“Gửi mã cho khách này có thêm lợi nhuận không?”** + bấm **`An toàn cao (LCB)`** $\rightarrow$ quay về **Tab 5** bấm **`Tách sẵn 20% Nhóm Đối chứng Pilot`** + trỏ nút **`Tải Bản tin Hành động Sáng Thứ 2 (1 trang A4)`**. | **Khoanh đỏ #5:** Thẻ giải thích dễ hiểu từng khách ở Tab 3 + nút **An toàn cao**.<br>**Khoanh đỏ #6:** Khung **Pilot 80/20** (`Nhóm A 80% / Nhóm B 20%`, `|SMD| ≤ 0,01`) & nút **Bản tin A4**. | *"Để chủ shop **thực sự tin** trước khi bỏ tiền, ở **Tab 3** nhóm đã đổi toàn bộ thuật ngữ sang câu hỏi dễ hiểu: **‘Gửi mã cho khách này có thêm lợi nhuận không?’**, cho thấy rõ không mã mua bao nhiêu và có mã mua thêm bao nhiêu, kèm nút **An toàn cao LCB** *(chỉ chọn khách chắc lời nhất)*. Đặc biệt, vì con số này vẫn là **ước tính**, ngay tại **Tab 5** chủ shop bấm **‘Tách sẵn 20% Nhóm Đối chứng Pilot’** *(thử nghiệm nhỏ 2 nhóm lệch `|SMD| ≤ 0,01`)* để xuất 2 tệp: **80% gửi mã** và **20% giữ lại không gửi**, chạy thử trên cửa hàng thật 2 đến 4 tuần đo lãi tiền thật; đồng thời tải **Bản tin Sáng Thứ 2** gọn đúng **1 trang A4** tạo thẳng từ số thực trên RAM — **0% AI/LLM bịa số** — gửi ngay vào nhóm Zalo giao ban ạ!"* |

---

### 4. CHỐT HẠ (4:35 – 4:45 · 10 giây)

**[4:35 – 4:45 | Slide 7 — Cảm ơn]** *(10 giây)*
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

---

## PHẦN 3 — GIẢI THÍCH NHANH VỀ NÚT “BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2”

1. **Nút ở đâu?** Ở **cuối Tab 3** (theo kịch bản lọc đang xem) và **giữa Tab 5** (ngay trên bảng danh sách khách SME).
2. **Tạo bằng cách nào?** Hàm `generate_monday_action_brief_html` trong `src/causalshield/brief_exporter.py` đọc trực tiếp số thực từ 4 tầng thuật toán trên RAM (**0% LLM ảo giác**), lọc toàn bộ chuỗi đầu vào qua `html.escape()` chống mã độc XSS, rồi đổ vào khuôn HTML5 + CSS `@page { size: A4 portrait }` không phụ thuộc thư viện PDF nặng.
3. **Dùng ra sao?** Chủ shop tải trong 1 giây, mở trên trình duyệt bấm `Ctrl+P` ra ngay **1 trang A4 gồm 3 hành động tuần mới** gửi thẳng vào nhóm Zalo quản lý chi nhánh.
