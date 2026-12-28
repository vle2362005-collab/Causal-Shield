# Cẩm nang Thuyết trình & Phản biện BGK — CausalShield

Tài liệu này giúp bạn **làm chủ 100% kiến thức, công thức và cách trả lời câu hỏi xoáy của BGK (HCA, Mạng lưới AI, Doanh nghiệp, Giảng viên)** trong vòng Bán kết & Chung kết Bảng C (Khoa học Dữ liệu).

---

## 1. Thông điệp mở màn 30 giây (Elevator Pitch)

> *"CausalShield không thay thế phần mềm bán hàng như KiotViet hay Power BI, và cũng không hứa giải quyết 100% mọi biến động bên ngoài. Chúng em xây dựng **mảnh ghép trí tuệ nhân quả** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn như Uber, Booking.com ngay trên dữ liệu bán hàng POS sẵn có — giải quyết đúng 2 nỗi đau: **cảnh báo sớm sụt giảm doanh số có bảo chứng xác suất** và **đầu tư ngân sách khuyến mãi đúng khách hàng sinh lời thật mà không cần chạy A/B testing tốn kém**."*

---

## 2. Giải thích siêu dễ hiểu 4 tầng kỹ thuật (để thuyết trình mượt)

### Tầng 1 — Tích hợp Big Data & Kỷ luật chống rò rỉ dữ liệu (`etl.py`)
- **Làm gì:** Nối 8 bảng dữ liệu bán lẻ công khai **Dunnhumby Complete Journey** (~2,60 triệu giao dịch + ~36,79 triệu dòng trưng bày/tờ rơi `causal_data` + 6 bảng phụ = **39.609.514 bản ghi**) bằng **DuckDB** (xử lý out-of-core trực tiếp trên máy cá nhân mà không tràn RAM).
- **3 điểm chặt chẽ nhất phải khoe với BGK:**
  1. **Chống rò rỉ thời gian:** Mọi đặc trưng gây nhiễu $Z$ (RFM, lịch sử dùng mã, trưng bày) chỉ tính ở `DAY < START_DAY` (trước khi chiến dịch bắt đầu).
  2. **Chuẩn Intent-to-Treat (ITT):** Biến can thiệp $T$ lấy từ `campaign_table` (*có được gửi chiến dịch hay không*), **tuyệt đối không lấy** `coupon_redempt` (*có dùng mã hay không*) vì ai đằng nào cũng đi siêu thị mới rút mã ra dùng → sai lệch tự chọn cực nặng.
  3. **Trung thực dữ liệu:** Giữ nguyên mã **Cụm Cửa hàng (`STORE_CLUSTER`)** và **chu kỳ tuần (`WEEK_NO % 52`)** của dữ liệu thay vì bịa đặt tỉnh thành/ngày lễ; công khai tỷ lệ thiếu ~68% ở bảng nhân khẩu học (`hh_demographic`).

### Tầng 2 — Cảnh báo sớm Sụt giảm có Bảo chứng (`forecasting.py`)
- **Vấn đề của BI thường:** Đặt ngưỡng cứng *"giảm 20% thì báo động"* → sản phẩm biến động mạnh bị báo động giả liên tục, sản phẩm ổn định giảm 15% đã nguy hiểm nhưng lại im lặng.
- **Giải pháp:** Loại bỏ tuần biên không trọn vẹn (`< 7` ngày lịch), dự báo bằng **Seasonal-Residual L1 LightGBM** (`WAPE 8,06% < Seasonal Naive 8,35%`, `sMAPE 17,28% < 18,57%`) + **Recency-Weighted Locally-Adaptive Conformal Prediction** (*Barber et al. 2023*, chia tập theo thời gian: Train → Calibration → Test) để vẽ dải tin cậy có bảo chứng toán học: độ phủ thực nghiệm đạt **`88,73%`** (sát mục tiêu `90%`), khóa tỷ lệ báo động giả ở **`3,43% ≤ 5,0%`** (giảm `4,1×` so với ngưỡng cứng BI `-20%` báo giả `14,22%`). Khi doanh số thực rơi thủng cận dưới → bật cảnh báo sớm trung bình **`5,0 tuần`** kèm **TreeSHAP** chỉ ra yếu tố nào đang kéo giảm.

### Tầng 3 — Khám phá Nhân quả (Causal Discovery) + 3 Món quà Suy luận Nhân quả & Uplift (`causal_discovery.py`, `causal_core.py`, `hillstrom_bench.py`)
- **Bước Tiền đề — Giải bài toán ngược bằng Khám phá Nhân quả có Ràng buộc Thời gian (`Temporal-Constrained Causal Discovery`):**
  - Trước khi ước lượng tác động, hệ thống giải **bài toán ngược (Inverse Problem)** trực tiếp từ dữ liệu thay vì vẽ đồ thị DAG theo cảm tính, kết hợp **3 Mẹo khám phá nhân quả**:
    1. **Mẹo 3 — Bất đối xứng Thời gian (`Time Asymmetry`):** Khóa cứng 3 tầng `Quá khứ (Z)` $\to$ `Can thiệp (T)` $\to$ `Tương lai (Y)`, chặn tuyệt đối mũi tên đi ngược thời gian.
    2. **Mẹo 2 — Tìm kiếm Tham lam theo điểm BIC (`Greedy Equivalence Search / GES` + Nguyên lý Occam):** Tối thiểu hóa Logistic BIC (cho $T$) và Gaussian BIC (cho $Y$ & $Z$), cắt bỏ gần **2/3 cạnh dư thừa** (`34 / 103` cạnh trên Dunnhumby 2.500 hộ) đồng thời giải quyết hiện tượng đa cộng tuyến nhân tính $\ln(\text{Monetary}) \approx \ln(\text{Frequency}) + \ln(\text{Avg\_Basket})$.
    3. **Mẹo 1 — Kiểm định Độc lập có Điều kiện (`PC Fisher-z`, $p < 0.05$):** Phân loại rõ từng biến thành **True Confounder** (`pre_monetary`, `pre_avg_basket`, `has_demographics`), **Outcome Driver** (`pre_recency_days`, `pre_frequency`, `pre_coupon_redemptions`...), **Selection-only** (`pre_prior_campaigns`) và **Biến bị cắt cạnh**.
  - **Vì sao chủ động bác bỏ `LiNGAM` tuyến tính thuần túy:** Biến can thiệp `treated` là nhị phân ($0/1$) và doanh số lệch phải có nhiều điểm 0, vi phạm giả định nhiễu cộng liên tục tuyến tính của LiNGAM (dễ sinh mũi tên ngược `outcome_sales` $\to$ `treated`).
- **Món quà 1 — Toán tử `do(T)` & Back-door DAG (`DoWhy`):** Biểu diễn nguyên nhân – kết quả bằng đồ thị DAG, cắt mũi tên từ yếu tố gây nhiễu $Z$ vào chiến dịch $T$ để trả lời câu hỏi can thiệp $P(Y \mid \text{do}(T))$ thay vì xác suất quan sát bị nhiễu $P(Y \mid T)$.
- **Món quà 2 — Khử nhiễu đa chiều (`Deconfounding`):** Dùng Propensity Score (`IPW`) + **Double Machine Learning (`DML`)** cân bằng hàng chục biến gây nhiễu cùng lúc (kiểm tra bằng **Covariate Balance SMD < 0.10** và cắt tỉa vùng thiếu đối chứng **Overlap/Positivity**).
- **Món quà 3 — Khung Kết quả Tiềm năng (`Potential Outcomes`: `ATE / ATT / ATC` & `ITE ≈ CATE` bằng `EconML`):** Không chỉ trả lời *"vì sao"*, hệ thống lượng hóa *"tác động bao nhiêu"* trên cả 3 cấp độ:
  - **ATE ($E[Y(1) - Y(0)]$):** Tác động kỳ vọng toàn miền chồng lấn (`+$7,51/hộ` trên Dunnhumby).
  - **ATT ($E[Y(1) - Y(0) \mid T=1]$ — Hậu kiểm chiến dịch cũ):** Chỉ đạt **`+$4,90/hộ`**, thấp hơn điểm hòa vốn `\$16,67` vì chiến dịch cũ tặng nhiều cho VIP vốn tự mua.
  - **ATC ($E[Y(1) - Y(0) \mid T=0]$ — Cơ hội bị bỏ quên):** Đạt **`+$11,47/hộ`** (**cao gấp 2,34 lần ATT**) và chứa tới **478 / 684 (69,9%)** khách vàng *Persuadables* chưa từng nhận mã.
  - **CATE $\tau(x) \approx \text{ITE}$ cá nhân:** Mô phỏng trực tiếp **Kịch bản 1 (Nếu gửi mã $\hat{Y}_i(1)$)** đối chiếu **Kịch bản 2 (Giả định không gửi $\hat{Y}_i(0)$)** trên từng khách hàng tại Tab 3 để phân loại 4 nhóm:
    - **Persuadables ($\tau(x) >$ hòa vốn):** Chỉ mua thêm *nhờ* khuyến mãi → **Đầu tư mạnh!**
    - **Sure Things ($\tau(x) \approx 0$, mua nền cao):** Không giảm giá vẫn mua → **Không tặng mã để tiết kiệm tiền!**
    - **Lost Causes ($\tau(x) \approx 0$, mua nền thấp):** Tặng mã cũng không mua → **Không lãng phí!**
    - **Sleeping Dogs ($\tau(x) < 0$):** Càng gửi tin/ưu đãi càng khó chịu hoặc mua ít đi → **Tuyệt đối tránh!**

### Tầng 4 — Liên kết Giải cứu (Filter-Coupled), Tối ưu LCB, Công bằng 4/5 & Bản tin A4 (`optimizer.py`, `fairness.py`, `brief_exporter.py`)
- **Liên kết mượt Tab 1 → Tab 3 & Khẩu vị rủi ro `LCB`:** Khi Tab 1 báo động Cụm Cửa hàng / Ngành hàng đang tụt doanh số, sang Tab 3 lọc đúng các hộ gia đình của cụm/ngành hàng đó → kéo thanh ngân sách để chọn đúng những hộ có lợi nhuận biên ròng dương (hỗ trợ cả kỳ vọng `Mean CATE` lẫn chế độ thận trọng cận dưới `Lower-Confidence-Bound LCB` đẩy ROI lên `76,9%`) và so sánh thẳng tiền lãi với **BI/RFM** và **Predictive ML**.
- **Đạo đức Dữ liệu & Điều phối Công bằng (`4/5 Fairness Quota Rebalancer`):** Dùng quy tắc 4/5 (*Disparate Impact Ratio* $\ge 0.80$) kiểm toán tỷ lệ nhận ưu đãi trên phân tập ~801 hộ có nhân khẩu học đầy đủ, đồng thời tích hợp bộ tối ưu thế hai tầng $(\Phi, \Psi)$ tự động cân bằng hạn ngạch từ `WARN` sang `PASS` với chi phí đánh đổi (*Price of Fairness*) chỉ `\$14,12` (`1,02%` lợi nhuận tối đa).
- **Bản tin Hành động Sáng Thứ 2 (`brief_exporter.py`):** Nút xuất 1 trang HTML/PDF khổ A4 ngay tại Tab 3 & Tab 5, đọc trực tiếp số thực từ 4 tầng trên RAM (0% LLM ảo giác, khóa chống XSS).

---

## 3. Top 12 Câu hỏi Xoáy của BGK & Cách Trả lời Đanh thép

1. **"Không chạy A/B test thì làm sao các em chắc chắn kết quả nhân quả này đúng?"**
   - *Trả lời:* Thưa thầy/cô, về mặt khoa học không mô hình quan sát nào khẳng định tuyệt đối 100%, nên nhóm em thiết kế **hệ thống kiểm chứng đa tầng không vòng vo**: (1) Trên tập Holdout độc lập (`n = 21.307`) của bộ A/B thật **Hillstrom RCT**, mô hình khử `96,2%` sai lệch ATE và thu về **lãi ròng thực tế `+$1.408,81` (ROI `220,4%`)** ở ngân sách 20% — tính trực tiếp từ đáp án $Y_{\text{hold}}[T=1] - Y_{\text{hold}}[T=0]$; (2) Kiểm tra **Overlap** (`1.649/2.500` hộ) và **Max SMD giảm từ `1,50` xuống `0,10`**; (3) Vượt qua trọn **5/5 kiểm định phản chứng kép** (*Placebo*, *Random Common Cause*, *80% Subset*) trên cả `DoWhy OLS` lẫn `Orthogonal LinearDML` (`p > 0,45`); và (4) Công khai đường cong độ nhạy biến ẩn **Cinelli-Hazlett OVB** cùng **Doubly Robust Off-Policy Evaluation (DR-OPE)**.
2. **"Tại sao doanh nghiệp không dùng luôn Power BI hay KiotViet cho nhanh?"**
   - *Trả lời:* Power BI và KiotViet rất mạnh ở việc *báo cáo quá khứ*, nhưng chúng xếp hạng khách theo **RFM / doanh số cao nhất** — vô tình tặng mã cho nhóm *Sure Things* (vốn đằng nào cũng mua). CausalShield **cắm lên trên dữ liệu của KiotViet/POS** để bổ sung đúng tầng quyết định nhân quả mà BI chưa có.
3. **"Tại sao dùng `campaign_table` mà không dùng `coupon_redempt` làm biến chiến dịch?"**
   - *Trả lời:* Vì trong thực tế doanh nghiệp chỉ kiểm soát được việc *gửi hay không gửi* (**Intent-to-Treat**). Nếu dùng `coupon_redempt` (khách đã dùng mã) thì chỉ những người vốn đã có ý định ra siêu thị mới dùng → gây thiên lệch tự chọn rất lớn.
4. **"Bảng nhân khẩu học Dunnhumby thiếu tới 68% dữ liệu, kiểm toán công bằng vậy có đáng tin không?"**
   - *Trả lời:* Chính vì nhận ra thực tế này nên nhóm **không bỏ 68% hộ thiếu dữ liệu** khi chạy CATE (gán nhãn `Unknown` để giữ cỡ mẫu), đồng thời **chỉ chạy Fairness Audit trên đúng ~801 hộ có nhân khẩu học**, gắn nhãn `INSUFFICIENT_DATA` cho nhóm < 5 hộ và **công bố minh bạch giới hạn chọn mẫu ngay trên Tab 4 & Model Card**.
5. **"Nếu ngoài bảng dữ liệu còn biến ẩn như đối thủ bên cạnh giảm giá 50% thì sao?"**
   - *Trả lời:* Đó là giới hạn bản chất của dữ liệu nội bộ nên nhóm đã tích hợp trực tiếp **đường cong kiểm định độ nhạy biến ẩn `Cinelli-Hazlett Partial-R² OVB`** ngay trên Tab 2 (lấy biến mạnh nhất `pre_monetary` làm mốc chuẩn thực nghiệm), đồng thời trang bị chế độ **Thận trọng cận dưới `LCB`** ở Tab 3 để chỉ chọn khách hàng có khoảng tin cậy CATE dương chắc chắn (đẩy ROI từ `40,7%` lên `76,9%`).
6. **"Tầng 2 dự báo theo Cửa hàng × Ngành hàng, Tầng 3 làm theo Hộ gia đình — hai tầng có rời rạc nhau không?"**
   - *Trả lời:* Không ạ, hai tầng liên kết theo kiến trúc **Filter-Coupled**: Tầng 2 đóng vai trò *radar* phát hiện sớm cụm cửa hàng/ngành hàng đang sụt giảm, rồi lọc sang tập hộ gia đình hoạt động tại chính cụm/ngành hàng đó để Tầng 3–4 tính toán chiến dịch giải cứu tối ưu ngân sách.
7. **"Tại sao dùng DuckDB thay vì Pandas bình thường?"**
   - *Trả lời:* Riêng bảng `causal_data.csv` có khoảng **36,8 triệu dòng** (~2 GB chưa nén). Dùng Pandas đọc thẳng dễ tràn RAM máy cá nhân, còn **DuckDB** tổng hợp out-of-core chỉ trong vài giây và xuất ra file Parquet gọn nhẹ (< 50 MB) cho toàn bộ pipeline.
8. **"Mô hình có chạy nhanh khi demo hay triển khai thật không?"**
   - *Trả lời:* Toàn bộ phần huấn luyện chạy offline 1 lệnh (`run_pipeline.py`) và xuất cache Parquet/JSON gọn dưới 50 MB; Dashboard Streamlit chỉ đọc cache và chạy thuật toán tối ưu ngân sách theo thời gian thực trong vài chục mili-giây nên không bao giờ bị treo khi thuyết trình hay chạy trên cloud 1 GB RAM.
9. **"Ngoài bán lẻ siêu thị, doanh nghiệp Việt Nam nào áp dụng được ngay?"**
   - *Trả lời:* Chuỗi siêu thị mini/nhà thuốc có tích điểm SĐT, chuỗi F&B (cà phê/trà sữa dùng iPOS/KiotViet), shop D2C/TMĐT gửi tin remarketing Zalo ZNS/Email, và dịch vụ định kỳ (Gym, Spa, trung tâm ngoại ngữ) — chỉ cần 4 bảng cơ bản là Hóa đơn, Sản phẩm, Chi nhánh và Lịch sử gửi ưu đãi.
10. **"Hướng phát triển tiếp theo sau khi đã hoàn thiện Cannibalization, Fairness Rebalancer & Bản tin A4 là gì?"**
    - *Trả lời:* Hệ thống hiện đã hoàn thiện trọn vẹn mô hình kinh tế lượng **Two-Way Fixed Effects (`Store + Week FE`)** đo tự ăn thịt kệ hàng, bộ **4/5 Fairness Quota Rebalancer** (`WARN → PASS` với chi phí chỉ `1,02%`) và **Bản tin Hành động Sáng Thứ 2 khổ A4**. Bước tiếp theo để thương mại hóa thực tế là đóng gói **Webhook Connector** đồng bộ tự động hằng đêm với KiotViet/Sapo/Haravan & Zalo ZNS, đồng thời mở rộng biến công cụ (*Instrumental Variables*) cho các chiến dịch xả kho động và tối ưu mệnh giá khuyến mãi đa bậc (*Multi-Treatment Uplift*).
11. **"Làm sao nhóm biết đồ thị DAG ở Tab 2 là đúng chứ không phải tự vẽ tay? Tại sao không chạy thẳng thuật toán LiNGAM?"**
    - *Trả lời:* Thưa thầy/cô, đây là bài toán ngược (*Inverse Problem — Causal Discovery*): từ phân phối dữ liệu suy ngược lại cấu trúc nhân quả. Nếu dùng **LiNGAM** mù quáng trên dữ liệu bán lẻ có biến `treated` là **nhị phân ($0/1$)** và chi tiêu lệch phải nhiều điểm 0, giả định tuyến tính nhiễu liên tục của LiNGAM bị vi phạm và dễ đảo ngược mũi tên vô lý (`outcome_sales` $\to$ `treated`). Vì vậy, nhóm em xây dựng mô-đun **Temporal-Constrained Causal Discovery (`causal_discovery.py`)** kết hợp cả 3 nguyên lý: **(1) Bất đối xứng thời gian** khóa chặt `Z (quá khứ) → T (chiến dịch) → Y (sau 1 tháng)`, **(2) Tìm kiếm tham lam tối ưu BIC (GES / Occam's Razor)** và **(3) Kiểm định độc lập có điều kiện PC (Fisher-$z$, $p < 0.05$)**. Trên 2.500 hộ Dunnhumby, thuật toán tự động cắt giảm từ 103 cạnh khả dĩ xuống **34 cạnh thực chất**, chỉ đích danh 3 thủ phạm gây nhiễu thật (`pre_monetary`, `pre_avg_basket`, `has_demographics`), và kiểm chứng độ nhạy cho thấy ước lượng nhân quả trên tập biến tự khám phá khử hơn 98% ảo giác BI (+$454,66) hoàn toàn nhất quán trong khoảng tin cậy 95% với tập Back-door bảo thủ đầy đủ (+$7,51)!
12. **"Sự khác nhau giữa ITE, CATE, ATE, ATT, ATC là gì? Làm sao các em tính được Kịch bản 2 (giả định không gửi mã) cho một khách hàng khi kịch bản đó không hề xảy ra ngoài thực tế?"**
    - *Trả lời:* Thưa thầy/cô, đây chính là **Bài toán nền tảng của Suy luận Nhân quả (Fundamental Problem of Causal Inference)** trong khung *Potential Outcomes*: tại một thời điểm, ta chỉ quan sát được $Y_i(1)$ *hoặc* $Y_i(0)$ của cùng một khách hàng $i$, nên không thể đo trực tiếp **$\text{ITE}_i = Y_i(1) - Y_i(0)$**. Để giải quyết một cách chặt chẽ, CausalShield dùng **CausalForestDML** học hàm phản ứng có điều kiện **$\text{CATE}(x) = E[Y(1) - Y(0) \mid X = x]$** từ những khách hàng tương đồng về toàn bộ hồ sơ tiền can thiệp $X$ (đã cân bằng `SMD < 0,10` và cắt tỉa `Overlap`), rồi lấy $\hat{\text{CATE}}(x_i)$ làm ước lượng không thiên lệch cho $\text{ITE}_i$ kèm khoảng tin cậy 90% và hiển thị trực tiếp **Kịch bản 1 ($\hat{Y}_i(1)$)** vs **Kịch bản 2 ($\hat{Y}_i(0)$)** ngay trên Tab 3.
    - Quan trọng hơn, việc phân rã từ **ATE** ra **ATT** và **ATC** ngay trên Tab 2 tạo ra một phát hiện quản trị cực kỳ sắc nét trên cả hai bộ dữ liệu thật:

    | Chỉ số Hiệu ứng Nhân quả | Ý nghĩa Quản trị | Dunnhumby (2.500 hộ, hòa vốn \$16,67) | Mẫu SME Việt Nam (300 khách, hòa vốn 114.286 đ) |
    |---|---|---|---|
    | **ATE** ($E[\tau(X)]$) | Tác động kỳ vọng nếu phát đại trà toàn tệp | **+\$7,51/hộ** (n = 1.649) | **+120.758 đ/khách** (n = 296) |
    | **ATT** ($E[\tau(X) \mid T=1]$) | Hậu kiểm hiệu quả chiến dịch cũ đã gửi | **+\$4,90/hộ** *(dưới hòa vốn → lỗ biên lãi)* | **+77.149 đ/khách** *(dưới hòa vốn)* |
    | **ATC** ($E[\tau(X) \mid T=0]$) | Cơ hội bị bỏ quên ở nhóm chưa từng gửi | **+\$11,47/hộ** *(gấp **2,34x ATT**, chứa **69,9%** Persuadables)* | **+160.969 đ/khách** *(gấp **2,09x ATT**, vượt xa hòa vốn)* |

    - Nhờ bảng phân rã này, chủ doanh nghiệp thấy ngay *chiến dịch cũ kém hiệu quả không phải vì khuyến mãi vô ích, mà vì đã phát nhầm cho VIP tự mua (`ATT` thấp) và bỏ quên gần 70% khách hàng vàng (`ATC` cao gấp >2 lần)* — quy luật `ATC > ATT` này lặp lại nhất quán trên cả **3/3 (100%) chiến dịch lịch sử (`Campaign 8 · 13 · 18`)** của Dunnhumby!
13. **"Nhóm có thể giải thích sự khác nhau giữa khách hàng có khả năng mua cao và khách hàng thực sự tăng khả năng mua nhờ nhận voucher không?"**
    - *Trả lời:* Thưa thầy/cô, đây chính là ranh giới cốt lõi giữa **ML dự báo truyền thống** ($\mathbb{E}[Y \mid X = x]$) và **Suy luận Nhân quả** ($\text{CATE}(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$):
      - **Khách có khả năng mua cao (*Sure Things* — `782` hộ trên Dunnhumby):** Có chi tiêu nền không cần mã $\hat{Y}(0)$ rất lớn (**`\$704,88/tháng`**), nhưng tặng voucher chỉ tăng thêm **`+\$3,99/hộ`** — thấp xa ngưỡng hòa vốn `\$16,67` (voucher `\$5`, biên lãi `30%`), nên phát mã cho nhóm này bị **lỗ ròng `-\$3,80/hộ`** do tự cắt biên lãi trên đơn hàng khách vốn đã tự mua.
      - **Khách thực sự tăng mua nhờ voucher (*Persuadables* — `684` hộ):** Chi tiêu nền không mã $\hat{Y}(0)$ chỉ **`\$305,06/tháng`**, nhưng nhờ nhận voucher tăng thêm **`+\$23,44/hộ` (cao gấp `5,9 lần` Sure Things)**, vượt xa hòa vốn `\$16,67` và sinh lãi ròng thật **`+\$2,03/hộ`**. Nhờ bóc tách rạch ròi $\hat{Y}(0)$ với $\hat{Y}(1) - \hat{Y}(0)$ (và loại bỏ cả `234` hộ *Sleeping Dogs* có nền `\$1.005,42` nhưng `CATE -\$16,55`), CausalShield tránh khoản lỗ `-\$4.010` của RFM và đạt lãi ròng **`+\$1.390,72`**.
14. **"Một chủ cửa hàng nhỏ không rành về dữ liệu cần chuẩn bị những gì để dùng CausalShield, và họ dựa vào đâu để tin danh sách khách nên phát voucher?"**
    - *Trả lời:* Chủ shop chỉ cần xuất **2 file CSV/Excel sẵn có** từ KiotViet/Sapo/Haravan (*Hóa đơn gồm Mã khách/SĐT, Ngày mua, Thành tiền* + *Danh sách khách từng gửi mã đợt trước*) rồi nhập 3 con số quen thuộc (*chi phí 1 voucher, biên lãi gộp, ngân sách*) — hệ thống tự nhận cột tiếng Việt có dấu và mã hóa SĐT `SHA-256`. Để chủ shop tin tưởng danh sách đề xuất, CausalShield cung cấp 3 lớp bảo chứng bằng ngôn ngữ dễ hiểu (**“Gửi mã cho nhóm này có thêm lợi nhuận không?”**): (1) xem trực tiếp 2 kịch bản không gửi vs. có gửi cho từng khách trên Tab 3; (2) tự chạy 5/5 kiểm định phản chứng + chế độ An toàn cao `LCB`; và (3) gắn nhãn minh bạch mọi con số trước chiến dịch là **ước tính**, tích hợp nút **“Tách sẵn 20% Nhóm Đối chứng Pilot”** để thử nhỏ trên 1 cửa hàng thật (80% gửi mã vs. 20% không gửi đối chứng) trong 2–4 tuần đo lãi tiền thật trước khi nhân rộng.
