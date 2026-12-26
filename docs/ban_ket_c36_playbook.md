# CẨM NANG THỰC CHIẾN BÁN KẾT ONLINE — ĐỘI C36: CAUSALSHIELD

- **Đội thi:** C36 — Bảng C (Khoa học Dữ liệu), HUTECH IT Got Talent
- **Hình thức:** Chấm Online, 1 người trình bày xuyên suốt (giới hạn cứng 300 giây)
- **Bộ Slide đồng bộ 3 định dạng (9 slide chính + 2 slide Phụ lục Q&A = 11 slide):**
  - Bản Web tương tác: `docs/CausalShield-C36-BanKet-Slides.html`
  - Bản PDF Full-HD: `docs/CausalShield-C36-BanKet-Slides.pdf`
  - Bản PowerPoint có sẵn Speaker Notes: `docs/CausalShield-C36-BanKet.pptx`
- **Mục tiêu nhịp nói:** Kết thúc gọn ở **4 phút 45 giây** (dư 15 giây an toàn, không bao giờ bị cắt lời)

---

## PHẦN 1 — KỊCH BẢN NÓI CHUẨN TỪNG GIÂY (4 PHÚT 45 GIÂY · 1 NGƯỜI TRÌNH BÀY)

*(Tốc độ nói tự nhiên ~140 chữ/phút, nhấn giọng vào các từ in đậm.)*

### 1. KỂ CÂU CHUYỆN ĐỀ TÀI (0:00 – 1:03 · 63 giây)

**[0:00 – 0:18 | Slide 1 — Trang bìa]** *(18 giây)*
> Kính chào Quý Hội đồng Giám khảo, em đại diện đội **C36** trình bày đề tài **CausalShield**.
> CausalShield không thay thế phần mềm bán hàng như KiotViet hay Power BI — mà là **mảnh ghép trí tuệ nhân quả** giúp doanh nghiệp SME thu hẹp khoảng cách công nghệ với Uber và Booking.com ngay trên dữ liệu POS sẵn có, giải quyết hai bài toán sống còn: **cảnh báo sớm sụt giảm có bảo chứng** và **tối ưu khuyến mãi sinh lời thật**.

**[0:18 – 1:03 | Slide 2 — 2 Điểm mù đắt giá của SME]** *(45 giây)*
> *(Bấm sang Slide 2)*
> Hiện nay doanh nghiệp SME nào cũng có dữ liệu POS, nhưng vấp hai điểm mù rất tốn tiền.
> **Điểm mù thứ nhất:** đặt ngưỡng cứng *"giảm 20% thì báo"* khiến hàng mùa vụ bị **báo động giả liên tục**, còn hàng chủ lực suy thoái lại **phát hiện quá muộn**.
> **Điểm mù thứ hai:** khi xếp hạng khách theo **RFM hay ML dự báo doanh số** để phát voucher, doanh nghiệp vô tình tặng mã cho nhóm **VIP vốn tự mua (Sure Things)** gây lỗ biên lãi, và làm phiền nhóm nhạy cảm quảng cáo (**Sleeping Dogs**).
> Nhìn bằng chứng thật trên 2.500 hộ Dunnhumby: BI trừ ngang báo ảo **+454,66 đô/hộ**, nhưng khi khử thiên lệch VIP, tác động thật chỉ là **+7,51 đô/hộ** — chênh tới **98,3%**! CausalShield đưa công nghệ Uplift của Uber/Booking về chạy ngay trên lịch sử POS mà **SME không cần chạy A/B test tốn kém**.

---

### 2. ĐÓNG GÓP KỸ THUẬT: KIẾN TRÚC, BẢN ĐỒ THUẬT TOÁN & KẾT QUẢ (1:03 – 2:53 · 110 giây)

**[1:03 – 1:30 | Slide 3 — Sơ đồ Kiến trúc 4 Tầng Filter-Coupled]** *(27 giây)*
> *(Bấm sang Slide 3)*
> Hệ thống gồm **4 tầng** tách rời xử lý offline và trình diễn trên **Tam giác 3 nguồn dữ liệu** (*39,6 triệu bản ghi Dunnhumby, 64.000 khách Hillstrom RCT, và CSV KiotViet / hóa đơn thật UCI Online Retail*).
> **Tầng 1** dùng **DuckDB** quét out-of-core ~2 GB CSV chống rò rỉ thời gian tuyệt đối; **Tầng 2** cảnh báo sụt giảm; **Tầng 3** khám phá đồ thị, khử nhiễu nhân quả và đo tự ăn thịt kệ hàng; **Tầng 4** nối thẳng **Filter-Coupled** sang tối ưu ngân sách, cân bằng công bằng và nén toàn bộ Cache chỉ còn **0,37 MB** đạt **53/53 bài kiểm thử tự động**.

**[1:30 – 1:58 | Slide 4 — Bản đồ Thuật toán Khoa học Dữ liệu]** *(28 giây)*
> *(Bấm sang Slide 4)*
> Đây là **Bản đồ 15 thuật toán Khoa học Dữ liệu** nhóm đã nghiên cứu và đặt đúng vị trí:
> 1. **Tab 1 (Tầng 2):** Dùng **Normalized LightGBM + Locally-Adaptive Split Conformal + TreeSHAP** tạo dải an toàn tự co giãn.
> 2. **Tab 2 (Tầng 3.0):** Khám phá DAG bằng **Bất đối xứng thời gian `Z→T→Y`, GES BIC và PC Fisher-z** — chủ động **bác bỏ LiNGAM** vì biến chiến dịch là nhị phân.
> 3. **Tab 2–3 (Tầng 3A):** Khử nhiễu bằng **Spline Propensity Overlap, LinearDML và CausalForestDML** phân rã đủ `ATE, ATT, ATC, ITE`.
> 4. **Tab 2 (Tầng 3B–C):** Kiểm chứng kép **5/5 Refutations**, độ nhạy biến ẩn **Cinelli-Hazlett OVB**, và kinh tế lượng **Two-Way Fixed Effects** đo ăn mòn chéo giữa các nhãn hàng.
> 5. **Tab 3–5 (Tầng 4):** Tối ưu cận dưới **LCB**, tự cân bằng công bằng **Lyapunov 4/5** và xuất **Bản tin Hành động Sáng Thứ 2**.

**[1:58 – 2:28 | Slide 5 — Bảng Kết quả Thực nghiệm Không Vòng vo]** *(30 giây)*
> *(Bấm sang Slide 5)*
> Toàn bộ 15 thuật toán đều được kiểm chứng thực nghiệm không vòng vo:
> - Trên **21.307 khách Holdout độc lập** của Hillstrom RCT, CausalShield không chỉ **khử 96,2% sai lệch ATE** mà tính trực tiếp trên doanh thu thật `Y_hold` ở ngân sách 20% đạt **lãi ròng +1.409 đô (ROI 220,4%)**, vượt cả RFM và PredictiveML.
> - Vượt qua trọn **5/5 kiểm định phản chứng** trên cả OLS lẫn LinearDML; mô hình **Two-Way Fixed Effects** phát hiện ngành Bánh mì và Phô mai bị tự ăn thịt trên **80%**, trong khi Sữa tươi tạo hiệu ứng **Halo lan tỏa dương**.
> - Đặc biệt, thuật toán cân bằng công bằng chuyển toàn bộ cảnh báo **WARN sang PASS** theo quy tắc 4/5 mà **chỉ đánh đổi đúng 14,12 đô — tức 1,02% lợi nhuận tối đa**!

**[2:28 – 2:53 | Slide 6 — Phát hiện Quản trị ATT vs ATC & Lợi nhuận Ròng]** *(25 giây)*
> *(Bấm sang Slide 6)*
> Phân rã **Potential Outcomes** chỉ ra nguyên nhân cốt lõi khiến chiến dịch cũ lỗ: nhóm đã gửi `T=1` chỉ đạt **ATT +4,90 đô**, dưới hòa vốn **16,67 đô** vì gửi nhiều cho VIP tự mua; ngược lại nhóm bị bỏ quên `T=0` có **ATC +11,47 đô — gấp 2,34 lần** và chứa **69,9% khách Persuadables**!
> Nhờ lọc đúng nhóm này, CausalShield đảo chiều sang lãi **+1.391 đô** (nếu bật chế độ thận trọng **LCB**, ROI vọt lên **76,9%**), và đạt **+4,30 triệu đồng (ROI +143%)** trên bộ chuẩn SME Việt Nam!

---

### 3. LIVE DEMO TRỰC TIẾP & "BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2" (2:53 – 4:33 · 100 giây)

*(Lướt Slide 7 đúng 2 giây rồi bấm **`Alt + Tab`** chuyển ngay sang trình duyệt đang mở sẵn `http://localhost:8501`!)*

**[2:53 – 3:13 | Tab 1 — Cảnh báo sớm & Nút nối Filter-Coupled]** *(20 giây)*
- **Thao tác:** Chỉ 3 thẻ Executive Strip → trỏ 3 dấu `X` đỏ trên đồ thị Conformal (`CLUSTER_1 | FLORAL`) + SHAP → **Bấm nút xanh `Mở Tab 3 tối ưu (CLUSTER_1 · FLORAL)`**.
- **Lời nói:**
  > Trên ứng dụng thực tế, **Tab 1** khoanh đỏ chính xác điểm sụt giảm của cụm `CLUSTER_1 | FLORAL` với báo động giả chỉ **3,92%** kèm SHAP giải thích gốc rễ. Bấm nút xanh **Mở Tab 3 tối ưu**, bộ lọc được đồng bộ thẳng sang Tab 3 để giải cứu đúng cụm này.

**[3:13 – 3:38 | Tab 2 — Phòng thí nghiệm Nhân quả, OVB & Tự ăn thịt Kệ hàng]** *(25 giây)*
- **Thao tác:** Bấm **Tab 2** → chỉ **Đồ thị DAG (`34/103 cạnh`)** → cuộn qua **Dải `ATE · ATT · ATC`**, **Bảng `5/5 Refutations PASS`**, biểu đồ **Độ nhạy Biến ẩn `Cinelli-Hazlett` & `Two-Way Fixed Effects Cannibalization`**, và chốt ở **Bảng Lợi nhuận Thực tế Holdout Hillstrom RCT (`+$1.408,81`)**.
- **Lời nói:**
  > Sang **Tab 2**, đồ thị tự khám phá giữ đúng **34/103 cạnh**. Cuộn xuống ta thấy phân rã **ATC gấp 2,34 lần ATT**, trọn **5/5 phản chứng đạt chuẩn**, dải độ nhạy biến ẩn **Cinelli-Hazlett**, biểu đồ **Two-Way Fixed Effects** bóc tách tự ăn thịt giữa các nhãn hàng, và bảng **Lãi ròng thực tế không vòng vo** trên 21.307 khách Holdout RCT.

**[3:38 – 4:03 | Tab 3 & Tab 4 — Khẩu vị Rủi ro `LCB` & Tích chọn Công bằng `WARN → PASS`]** *(25 giây)*
- **Thao tác:** Bấm **Tab 3** (đưa bộ lọc về `ALL`) → thử bấm **`Thận trọng (LCB)`** (thấy ROI nhảy lên `76,9%`) rồi trả về `Mean CATE` → **tích chọn ô `Bật Ràng buộc Công bằng Quy tắc 4/5`** → bấm sang **Tab 4** chỉ ô trạng thái **`ĐẠT (PASS)`** và **`Price of Fairness: $14,12 (1,02%)`**.
- **Lời nói:**
  > Ở **Tab 3**, ngoài mô phỏng 2 kịch bản cá nhân $\hat{Y}_1$ vs $\hat{Y}_0$, chủ doanh nghiệp có thể chọn chế độ **Thận trọng LCB** đẩy ROI lên **76,9%**, hoặc tích ô **Ràng buộc Công bằng 4/5**: bấm sang **Tab 4** thấy ngay trạng thái chuyển từ **WARN sang ĐẠT (PASS)** trên mọi nhóm tuổi và thu nhập mà chỉ đánh đổi đúng **14,12 đô — tức 1,02% lợi nhuận**!

**[4:03 – 4:33 | Sidebar → Chế độ SME (VNĐ) & Nút Xuất “Bản tin Hành động Sáng Thứ 2”]** *(30 giây)*
- **Thao tác:** Ở Sidebar gạt 1 click sang **`Doanh nghiệp SME (VNĐ)`** → mở **Tab 5** → chỉ 2 ô Upload (tự nhận diện cột KiotViet có dấu lẫn hóa đơn thật `UCI Online Retail`), nút xuất CSV 75 khách Persuadables, và **chỉ thẳng vào nút `Tải Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML / In PDF)`** ngay trên bảng danh sách khách hàng (bấm tải mở thử 2 giây nếu còn dư giờ!).
- **Lời nói (Đoạn ăn điểm "Bản tin Hành động"):**
  > Cuối cùng, ở **Tab 5**, hệ thống tự nhận diện cả file KiotViet tiếng Việt có dấu lẫn hóa đơn quốc tế `UCI Online Retail`, ẩn danh SĐT **SHA-256** và xuất CSV khách nên tặng mã. Đặc biệt, vì chủ shop SME không biết đọc biểu đồ ML, ở **cuối Tab 3 và giữa Tab 5** em thiết kế nút **“Tải Bản tin Hành động Sáng Thứ 2”**: hệ thống trích trực tiếp con số thực từ 4 tầng thuật toán trên RAM — không dùng AI sinh chữ bịa số — khóa bảo mật chống XSS rồi xuất ra **1 trang A4 gồm đúng 3 đầu việc tuần mới** để chủ shop bấm `Ctrl+P` gửi thẳng nhóm Zalo quản lý chi nhánh trong 5 giây!

---

### 4. CHỐT HẠ (4:33 – 4:45 · 12 giây)

**[4:33 – 4:45 | `Alt + Tab` về Slide 8 & Slide 9 — Cảm ơn]** *(12 giây)*
> Với chi phí vận hành chỉ khoảng **10–30 đô/tháng** không cần GPU, CausalShield sẵn sàng đi vào thực tế ngay hôm nay. Em xin kết thúc phần trình bày của đội **C36**, kính mời Quý Hội đồng Giám khảo đặt câu hỏi và yêu cầu thao tác trực tiếp trên hệ thống ạ!

---

## PHẦN 2 — GIẢI THÍCH ĐƠN GIẢN NHƯNG CHÍNH XÁC VỀ NÚT “BẢN TIN HÀNH ĐỘNG SÁNG THỨ 2” (ĐỂ TRẢ LỜI BGK)

Nếu BGK hỏi: *"Nút Bản tin Hành động Sáng Thứ 2 nằm ở đâu, hoạt động ra sao và em lập trình tạo ra nó như thế nào?"*, bạn trả lời rành mạch 3 ý sau:

1. **Nút bấm nằm ở đâu trên Web?**
   - Đặt ở **2 vị trí chốt quyết định**:
     - **Vị trí 1 (Cuối Tab 3 — Tối ưu ngân sách):** Ngay bên dưới bảng so sánh 4 chiến lược (`dl_tab3_monday_brief`) — xuất bản tin theo đúng bộ lọc Chi nhánh, Ngành hàng, khẩu vị `LCB` và ràng buộc công bằng đang chọn.
     - **Vị trí 2 (Giữa Tab 5 — Dữ liệu Doanh nghiệp):** Ngay phía trên 2 bảng danh sách khách *Nên tặng / Không nên tốn mã* (`dl_sme_monday_brief`) — dành riêng cho chủ shop SME ngay sau khi nạp file CSV.

2. **Nó hoạt động như thế nào đối với người dùng?**
   - Chủ doanh nghiệp bấm 1 click tải về file `.html` siêu nhẹ (~4 KB), mở trực tiếp trên mọi trình duyệt điện thoại/máy tính mà không cần mạng hay phần mềm phụ; khi bấm **`Ctrl + P`** (In / Lưu PDF), CSS `@page { size: A4 portrait }` tự động dàn trang vừa khít **1 tờ A4 duy nhất** gồm **3 khung hành động rõ ràng**:
     - **Hành động 1 (Từ Tab 1):** Điểm nóng chi nhánh × ngành hàng đang thủng ngưỡng Conformal + nguyên nhân SHAP số 1 để kiểm tra kệ hàng.
     - **Hành động 2 (Từ Tab 2 & 3):** Ngân sách tối ưu, số khách *Persuadables* cần phát voucher (đi kèm file CSV nạp Zalo OA) và số khách VIP tự mua cần chặn để giữ biên lãi.
     - **Hành động 3 (Từ Tab 2 & 4):** Cảnh báo tỷ lệ tự ăn thịt kệ hàng (`Two-Way Fixed Effects`), trạng thái đạt chuẩn công bằng 4/5 và xác nhận ẩn danh SĐT `SHA-256` theo Nghị định 13/2023/NĐ-CP.

3. **Em lập trình tạo ra nó như thế nào (Đơn giản nhưng chuẩn Kỹ thuật Phần mềm)?**
   - Được xây dựng trong mô-đun độc lập `src/causalshield/brief_exporter.py` (hàm `generate_monday_action_brief_html`):
     - **100% Deterministic (Không dùng LLM sinh văn bản tự do):** Mọi con số đều truyền trực tiếp từ đầu ra thực của `forecast_metrics`, `shap_drivers`, `optimize_promotion_budget`, `cannibalization_summary` và `run_fairness_audit` trên RAM — đảm bảo **0% ảo giác số liệu (Zero Hallucination)**.
     - **Khóa an toàn bảo mật XSS (`html.escape`):** Mọi tên doanh nghiệp, tên chi nhánh, tên ngành hàng từ file CSV người dùng tải lên đều đi qua `html.escape()` trước khi ghép vào template (đã có unit test kiểm thử chống chèn `<script>` trong `tests/test_cannibalization_and_brief.py`).
     - **Zero Heavy Dependencies:** Dùng chuẩn HTML5 + CSS `@media print` nội tuyến thay vì cài thư viện render PDF nặng (như wkhtmltopdf/WeasyPrint hay lỗi font tiếng Việt trên Cloud), giúp chạy tức thì 1 mili-giây trên Streamlit Cloud!

---

## PHẦN 3 — CHECKLIST KỸ THUẬT "0 GIÂY CHẾT" & BỘ CSV HÓA ĐƠN THẬT UCI

1. **Khởi động bản Local làm tuyến chính (`0,2 giây` phản hồi):**
   ```powershell
   Set-Location "c:\Doanchuyennganh\test\causalshield"
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.headless true --server.port 8501
   ```
2. **Pre-Warm Chế độ SME trước giờ thi 15 phút:**
   - Mở `http://localhost:8501` → vào **Tab 5** bấm 1 lần **`Chạy thử Synthetic Benchmark SME (300 khách · VNĐ)`** → gạt Sidebar về lại **`Benchmark Quốc tế ($)`** và đứng sẵn ở **Tab 1**.
3. **Sẵn sàng cặp file Hóa đơn SME Thật `UCI Online Retail` để biểu diễn nếu BGK yêu cầu Upload file thật:**
   - Thư mục đã tạo sẵn: `c:\Doanchuyennganh\test\causalshield\data\sample_real_uci_sme\` gồm:
     - File 1: `uci_online_retail_invoices.csv` (**1.443 giỏ hóa đơn thật 100%** từ bộ chuẩn học thuật **UCI Online Retail — DOI: `10.24432/C5BW33`**, giữ nguyên `InvoiceNo, CustomerID, InvoiceDate, Description, Category, Quantity, UnitPrice, UnitPrice_GBP, Country`).
     - File 2: `uci_campaign_recipients.csv` (`170` khách `T=1`, hệ thống tự tách `190` khách vào Nhóm đối chứng tự nhiên `T=0`).
   - Khi kéo thả 2 file này vào **Tab 5**, bộ `normalize_sme_columns` tự động nhận diện cột tiếng Anh UCI (`Quantity × UnitPrice`), bóc trần ngay ảo giác BI trừ ngang `+103.016 đ/khách` xuống mức nền thực tế và chặn lãng phí **214 khách VIP tự mua & Sleeping Dogs** chỉ trong ~4 giây!

---

## PHẦN 4 — BẢN ĐỒ THAO TÁC TRỰC TIẾP 3 GIÂY KHI BGK HỎI XOÁY

| Câu hỏi / Yêu cầu trực tiếp của BGK | Thao tác 3 giây trên Web / Slide | Câu trả lời ăn điểm |
|---|---|---|
| *"Tab 4 đang báo WARN công bằng kìa, hệ thống chỉ báo thôi hay sửa được không?"* | **Tab 3** → Tích ô **`Bật Ràng buộc Công bằng Quy tắc 4/5`** → bấm sang **Tab 4** | "Dạ không chỉ cảnh báo! Thuật toán cân bằng Lyapunov tự động điều phối lại hạn ngạch đưa toàn bộ các nhóm Tuổi & Thu nhập sang **ĐẠT (PASS)** với **Chi phí đánh đổi công bằng (Price of Fairness) chỉ tốn $14,12 — đúng 1,02% lợi nhuận tối đa**!" |
| *"Khoảng tin cậy ATE/CATE rộng thế này, nhỡ dự đoán vọt lố thì sao?"* | **Tab 3** → Chọn **`Thận trọng (LCB Cận dưới khoảng tin cậy)`** | "Em đã trang bị chế độ **Lower-Confidence-Bound (LCB)**: hệ thống trừ đi biên bất định của từng hộ, thu gọn từ 684 hộ xuống **48 hộ chắc chắn sinh lời ngay cả ở kịch bản xấu nhất**, đẩy **ROI từ 40,7% vọt lên 76,9%**." |
| *"Làm sao em chắc chắn cách chấm điểm lợi nhuận ở Tab 3 không bị tự biên tự diễn (vòng vo)?"* | **Tab 2** → Cuộn xuống cuối chỉ **Bảng Lợi nhuận Thực tế Không Vòng vo trên Holdout Hillstrom (`n = 21.307`)** | "Trên tập Holdout ngẫu nhiên độc lập 21.307 khách, em tính lợi nhuận 100% từ chênh lệch chi tiêu thực tế `Y_hold[T=1] − Y_hold[T=0]`. Ở ngân sách 20%, **CausalShield thu lãi thật +$1.408,81 (ROI 220,4%)**, thắng cả RFM (+$1.304) lẫn PredictiveML (+$825)." |
| *"Khuyến mãi nhãn này có làm giảm doanh số nhãn khác cùng kệ không (Cannibalization)?"* | **Tab 2** → Mục 6 chỉ biểu đồ **`Two-Way Fixed Effects (Store + Week FE)`** | "Nhóm đã quét 39,6M dòng bằng DuckDB và khử hiệu ứng cố định Cửa hàng + Tuần trên 3.526 store-weeks/ngành: phát hiện Bánh mì (`82,1%`) và Phô mai (`81,9%`) tự ăn thịt rất nặng, Nước ngọt ăn mòn một phần (`39,4%`), còn Sữa tươi tạo hiệu ứng **Halo kéo tăng cả kệ**." |
| *"Nếu có đối thủ bên cạnh giảm giá sốc ngoài dữ liệu POS thì sao?"* | **Tab 2** → Mục 5 chỉ đồ thị **`Cinelli-Hazlett Partial-R² OVB`** | "Không mô hình nội bộ nào biết trước biến ngoại sinh chưa ghi nhận, nên nhóm dùng chuẩn **Cinelli & Hazlett (2020)** đo trực tiếp đường cong biên sai lệch khi có biến ẩn mạnh bằng `0,25×` đến `2,0×` biến `pre_monetary` để doanh nghiệp biết ngưỡng an toàn." |
| *"Em có file hóa đơn thật nào upload thử ngay vào Tab 5 không?"* | **Tab 5** → Kéo thả 2 file trong `data/sample_real_uci_sme/` | "Dạ đây là 1.443 giỏ hóa đơn bán lẻ thật 100% từ kho học thuật **UCI Online Retail** (`CustomerID, InvoiceDate, Quantity, UnitPrice`). Hệ thống tự ánh xạ cột tiếng Anh, ẩn danh `SHA-256` và chạy xong cả 5 Tab trong 4 giây!" |
