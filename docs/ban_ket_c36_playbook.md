# ĐỘI C36: CAUSALSHIELD

- **Đội thi:** C36 — Bảng C (Khoa học Dữ liệu), HUTECH IT Got Talent
- **Bộ Slide đồng bộ 3 định dạng (9 slide chính + 2 slide Phụ lục Q&A = 11 slide):**
  - Bản Web tương tác: `docs/CausalShield-C36-BanKet-Slides.html`
  - Bản PDF Full-HD: `docs/CausalShield-C36-BanKet-Slides.pdf`
  - Bản PowerPoint có sẵn Speaker Notes: `docs/CausalShield-C36-BanKet.pptx`
- **Chuẩn kiểm soát nhịp độ:** Tổng lời thoại đã gọt gọn đúng **~530 từ** (~3 phút 45 giây nói + ~45 giây thao tác chuyển slide/tab = **về đích chuẩn ở 4 phút 30 giây**, dư 30 giây an toàn, tuyệt đối không bị cắt lời!).

---

## PHẦN 1 — KỊCH BẢN NÓI CÔ ĐỌNG CHUẨN TỪNG GIÂY (~530 TỪ · VỀ ĐÍCH 4P30S)

### 1. KỂ CÂU CHUYỆN ĐỀ TÀI (0:00 – 0:55 · 55 giây)

**[0:00 – 0:15 | Slide 1 — Trang bìa]** *(15 giây)*
> Kính chào Quý Ban Giám khảo, em đại diện đội **C36** trình bày đề tài **CausalShield** — mảnh ghép trí tuệ nhân quả trên dữ liệu POS sẵn có, giúp doanh nghiệp SME **cảnh báo sớm sụt giảm có bảo chứng** và **tối ưu khuyến mãi sinh lời thật**.

**[0:15 – 0:55 | Slide 2 — 2 Điểm mù đắt giá của SME]** *(40 giây)*
> *(Slide 2)* Doanh nghiệp SME đều có POS nhưng vấp hai điểm mù tốn kém.
> **Thứ nhất:** đặt ngưỡng cứng *"giảm 20% mới báo"* khiến hàng mùa vụ báo giả liên tục, còn hàng ổn định lại báo quá muộn.
> **Thứ hai:** lọc khách bằng **RFM hay ML dự báo chi tiêu** vô tình dồn voucher cho nhóm **VIP vốn tự mua (Sure Things)** gây lỗ biên lãi. Trên 2.500 hộ Dunnhumby, BI trừ ngang báo ảo **+454,66 đô/hộ**, nhưng sau khử nhiễu tác động thật chỉ **+7,51 đô/hộ** — chênh **98,3%**! CausalShield giải quyết ngay trên lịch sử POS mà không cần chạy A/B test.

---

### 2. ĐÓNG GÓP KỸ THUẬT: KIẾN TRÚC, THUẬT TOÁN & KẾT QUẢ (0:55 – 2:35 · 100 giây)

**[0:55 – 1:20 | Slide 3 — Kiến trúc 4 Tầng Filter-Coupled]** *(25 giây)*
> *(Slide 3)* Hệ thống gồm **4 tầng** tách rời xử lý offline và trình diễn trên **Tam giác 3 nguồn dữ liệu**: 39,6 triệu bản ghi Dunnhumby, 64.000 khách Hillstrom RCT, và CSV KiotViet / hóa đơn thật `UCI Online Retail`. **DuckDB** quét out-of-core ~2 GB CSV chống rò rỉ thời gian, nối **Filter-Coupled** từ cảnh báo sang tối ưu, nén Cache còn **0,39 MB** và vượt qua **62/62 bài kiểm thử**.

**[1:20 – 1:48 | Slide 4 — Bản đồ 15 Thuật toán Khoa học Dữ liệu]** *(28 giây)*
> *(Slide 4)* Đây là **Bản đồ 15 thuật toán** gắn đúng vào từng vị trí:
> - **Tab 1:** `Normalized LightGBM` + `Locally-Adaptive Split Conformal` + `TreeSHAP` co giãn ngưỡng cảnh báo.
> - **Tab 2:** Khám phá DAG bằng `Bất đối xứng thời gian`, `GES BIC`, `PC Fisher-z` — chủ động **bác bỏ LiNGAM** do biến khuyến mãi là nhị phân; khử nhiễu bằng `LinearDML` & `CausalForestDML`; hậu kiểm bằng `5/5 Refutations`, độ nhạy biến ẩn `Cinelli-Hazlett OVB`, và `Two-Way Fixed Effects` đo tự ăn thịt kệ hàng.
> - **Tab 3–5:** Tối ưu cận dưới `LCB`, điều phối công bằng `4/5 Quota Rebalancer` và xuất `Bản tin Hành động A4`.

**[1:48 – 2:15 | Slide 5 — Bảng Kết quả Thực nghiệm Không Vòng vo]** *(27 giây)*
> *(Slide 5)* Thực nghiệm độc lập chứng minh: trên **21.307 khách Holdout Hillstrom RCT**, mô hình khử **96,2% sai lệch** và đạt **lãi ròng thực tế +1.409 đô (ROI 220,4%)** ở ngân sách 20%, vượt cả RFM và PredictiveML. Đạt **5/5 kiểm định phản chứng**; phát hiện Bánh mì và Phô mai tự ăn thịt trên **80%** còn Sữa tươi lan tỏa **Halo dương**; và cân bằng công bằng chuyển **WARN sang PASS** chỉ đánh đổi **14,12 đô — đúng 1,02% lãi tối đa**.

**[2:15 – 2:35 | Slide 6 — Phát hiện Quản trị ATT vs ATC & Lợi nhuận]** *(20 giây)*
> *(Slide 6)* Phân rã **Potential Outcomes** chỉ rõ chiến dịch cũ lỗ vì nhóm đã gửi `T=1` chỉ đạt **ATT +4,90 đô** dưới hòa vốn, còn nhóm bị bỏ quên `T=0` có **ATC +11,47 đô — gấp 2,34 lần** và chứa **69,9% khách Persuadables**. Lọc đúng nhóm này đảo chiều sang lãi **+1.391 đô** (chế độ `LCB` đẩy ROI lên **76,9%**), và lãi **+4,30 triệu đồng (ROI +143%)** ở chế độ SME!

---

### 3. LIVE DEMO TRỰC TIẾP & "BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2" (2:35 – 4:25 · 110 giây)

*(Lướt Slide 7 nhìn hình Bản tin A4 đúng 3 giây rồi bấm **`Alt + Tab`** sang `http://localhost:8501`!)*

**[2:35 – 2:55 | Tab 1 — Cảnh báo sớm & Nút nối Filter-Coupled]** *(20 giây)*
- **Thao tác:** Chỉ 3 thẻ trên cùng → trỏ dấu `X` đỏ trên đồ thị Conformal (`CLUSTER_1 | FLORAL`) + SHAP → **Bấm nút xanh `Mở Tab 3 tối ưu`**.
- **Lời nói:**
  > Ở **Tab 1**, dải Conformal trọng số 90% (`WAPE 8,06% < Naive 8,35%`, độ phủ `88,73%`) khoanh đỏ cụm sụt giảm với báo giả chỉ **3,43%** kèm SHAP chỉ nguyên nhân. Bấm **Mở Tab 3 tối ưu**, bộ lọc đồng bộ thẳng sang Tab 3 để giải cứu cụm này.

**[2:55 – 3:22 | Tab 2 — Phòng thí nghiệm Nhân quả, OVB & Tự ăn thịt Kệ]** *(27 giây)*
- **Thao tác:** Bấm **Tab 2** → trỏ **Đồ thị DAG (`34/103 cạnh`)** → cuộn qua **Dải `ATE · ATT · ATC`**, **Bảng `5/5 Refutations`**, biểu đồ **`Cinelli-Hazlett OVB` & `Two-Way Fixed Effects`**, chốt ở **Bảng Lãi thực Holdout Hillstrom (`+$1.408,81`)**.
- **Lời nói:**
  > Sang **Tab 2**, đồ thị khám phá giữ **34/103 cạnh**. Cuộn xuống là dải **ATC gấp 2,34 lần ATT** đồng nhất khoảng tin cậy 95%, trọn **5/5 phản chứng**, đường cong biến ẩn **Cinelli-Hazlett**, biểu đồ **Two-Way Fixed Effects** bóc tách tự ăn thịt nhãn hàng, và bảng **Lãi thực không vòng vo** trên tập Holdout RCT.

**[3:22 – 3:50 | Tab 3 & Tab 4 — Khẩu vị `LCB` & Tích chọn Công bằng `WARN → PASS`]** *(28 giây)*
- **Thao tác:** Bấm **Tab 3** (đưa bộ lọc về `ALL`) → bấm thử **`Thận trọng (LCB)`** (chỉ ROI `76,9%`) rồi trả về `Mean CATE` → **tích ô `Bật Ràng buộc Công bằng Quy tắc 4/5`** → bấm sang **Tab 4** chỉ ô **`ĐẠT (PASS)`** và **`Price of Fairness: $14,12 (1,02%)`**.
- **Lời nói:**
  > Ở **Tab 3**, ngoài mô phỏng 2 kịch bản cá nhân $\hat{Y}_1$ vs $\hat{Y}_0$, chủ shop có thể bật **Thận trọng LCB** đẩy ROI lên **76,9%**, hoặc tích ô **Ràng buộc Công bằng 4/5**: mở **Tab 4** thấy ngay trạng thái nhảy từ **WARN sang ĐẠT (PASS)** trên mọi nhóm tuổi và thu nhập mà chỉ tốn **14,12 đô — 1,02% lợi nhuận**!

**[3:50 – 4:25 | Sidebar → Chế độ SME (VNĐ) & Nút Xuất “Bản tin Hành động Sáng Thứ 2”]** *(35 giây)*
- **Thao tác:** Ở Sidebar gạt 1 click sang **`Doanh nghiệp SME (VNĐ)`** → mở **Tab 5** → chỉ ô Upload (nhận cột KiotViet có dấu & hóa đơn thật `UCI Online Retail`), nút xuất CSV 75 khách, và **chỉ thẳng vào nút `Tải Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML / In PDF)`**.
- **Lời nói:**
  > Cuối cùng, chuyển 1 click sang **SME (VNĐ)** ở **Tab 5**, hệ thống tự nhận diện cả file KiotViet tiếng Việt có dấu lẫn hóa đơn thật `UCI Online Retail` và băm SĐT **SHA-256**. Đặc biệt, ở **cuối Tab 3 và giữa Tab 5** có nút **Tải Bản tin Hành động Sáng Thứ 2**: hệ thống trích trực tiếp số thực từ 4 tầng trên RAM — không dùng LLM bịa số — khóa chống XSS rồi xuất ra **1 trang A4 gồm đúng 3 đầu việc tuần mới** để chủ shop bấm `Ctrl+P` gửi nhóm Zalo giao ban trong 5 giây!

---

### 4. CHỐT HẠ (4:25 – 4:35 · 10 giây)

**[4:25 – 4:35 | `Alt + Tab` về Slide 9 — Cảm ơn]** *(10 giây)*
> Với chi phí chỉ khoảng **10–30 đô/tháng** không cần GPU, CausalShield sẵn sàng vận hành ngay hôm nay. Em xin cảm ơn và kính mời Quý Ban Giám khảo đặt câu hỏi phản biện ạ!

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
