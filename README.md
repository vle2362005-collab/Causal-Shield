# CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME

> **CausalShield: Accessible Causal Intelligence for SME Promotion Optimization and Sales Early-Warning**  
> **Đội C36** · Cuộc thi **HUTECH IT Got Talent — Bảng C: Khoa học Dữ liệu (Data Science)**

[![Live Demo](https://img.shields.io/badge/Live_Web_App-causalshield.streamlit.app-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://causalshield.streamlit.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-1E293B?style=for-the-badge&logo=python&logoColor=white)](#6-hướng-dẫn-cài-đặt--chạy-nhanh)
[![Causal Stack](https://img.shields.io/badge/Causal_ML-DuckDB_%C2%B7_DoWhy_%C2%B7_EconML_%C2%B7_LightGBM-0D9488?style=for-the-badge)](#3-bản-đồ-15-thuật-toán-khoa-học-dữ-liệu--kinh-tế-lượng)
[![Automated Tests](https://img.shields.io/badge/Pytest-64%2F64_PASSED-15803D?style=for-the-badge&logo=pytest&logoColor=white)](#6-hướng-dẫn-cài-đặt--chạy-nhanh)

**Liên kết nhanh:** [Trải nghiệm Web Live 24/7](https://causalshield.streamlit.app) · [Kiến trúc 4 Tầng](#2-kiến-trúc-hệ-thống-4-tầng-filter-coupled--tam-giác-3-nguồn-dữ-liệu) · [Bản đồ 15 Thuật toán](#3-bản-đồ-15-thuật-toán-khoa-học-dữ-liệu--kinh-tế-lượng) · [Kết quả Thực nghiệm](#4-trực-quan-hóa-hệ-thống--kết-quả-thực-nghiệm-kiểm-chứng) · [Cài đặt & Chạy nhanh](#6-hướng-dẫn-cài-đặt--chạy-nhanh) · [Slide & Hồ sơ](#7-bộ-slide-thuyết-trình--hồ-sơ-tài-liệu-kỹ-thuật)

---

![Giao diện Tổng quan CausalShield — Cảnh báo sớm Conformal 90% & Giải thích SHAP](docs/assets/01_overview_conformal_shap.png)

---

## 1. Bài toán Thực tiễn & Định vị Cốt lõi

> **Định vị khoa học:** *CausalShield không thay thế phần mềm bán hàng (POS/CRM) hay hứa giải quyết 100% mọi biến động ngoại sinh — mà là **mảnh ghép trí tuệ nhân quả (Causal Intelligence Layer)** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn lớn (Uber, Booking.com, Wayfair) ngay trên dữ liệu POS sẵn có, tối ưu ngân sách khuyến mãi và cảnh báo sớm sụt giảm doanh số có kiểm chứng toán học.*

Hầu hết doanh nghiệp SME Việt Nam hiện đã có dữ liệu hóa đơn từ *KiotViet, Sapo, Haravan*, nhưng các báo cáo BI và mô hình ML dự báo thông thường vẫn vấp phải **2 điểm mù đắt giá**:

| Điểm mù trên POS / BI truyền thống | Hệ quả kinh tế thực tế | Cách CausalShield giải quyết |
|---|---|---|
| **1. Cảnh báo sụt giảm bằng ngưỡng cứng** (*"giảm 20% thì báo"*) | Ngành hàng biến động mùa vụ bị **báo động giả liên tục** (`14,22%`), trong khi ngành hàng thiết yếu giảm 12–15% đã nguy hiểm lại bị bỏ lọt. | **Seasonal-Residual LightGBM + Weighted Locally-Adaptive Conformal 90% + TreeSHAP**: Đạt **`WAPE 8,06% < Seasonal Naive 8,35%`**, độ phủ **`88,73%`**, khóa báo giả ở **`3,43% ≤ 5,0%`** và phát hiện sớm **`5,0 tuần`**. |
| **2. Tặng khuyến mãi theo RFM / ML dự báo chi tiêu** | Dồn ngân sách voucher cho nhóm **VIP vốn tự mua (*Sure Things*)** → mất biên lợi nhuận oan, đồng thời bỏ quên nhóm khách nhạy giá thật sự (*Persuadables*). | **Khám phá Đồ thị Nhân quả (`Temporal PC + GES BIC`) + Double ML (`LinearDML`, `CausalForestDML`)**: Khử thiên lệch chọn mẫu trên dữ liệu lịch sử mà **không cần chạy A/B testing tốn kém**. |

Trên **39.609.514 bản ghi** bán lẻ thực tế (*Dunnhumby Complete Journey*, 2.500 hộ gia đình), phép trừ ngang của báo cáo BI thông thường báo hiệu ứng ảo **`+$454,66/hộ`** (do ưu tiên gửi mã cho khách VIP), trong khi tác động nhân quả thật toàn cục (`ATE`) sau khử nhiễu chỉ đạt **`+$7,51/hộ`** — bóc trần **`98,3%` sai lệch chọn mẫu**.

---

## 2. Kiến trúc Hệ thống 4 Tầng *Filter-Coupled* & Tam giác 3 Nguồn Dữ liệu

Hệ thống được thiết kế theo kiến trúc **Decoupled Offline Analytics + Lightweight Interactive Serving**: tách rời hoàn toàn luồng xử lý Big Data / huấn luyện mô hình offline khỏi tầng trình diễn Web đọc bộ nhớ đệm tĩnh (`artifacts/ui_cache/` chỉ **`0,39 MB`**), cho phép xử lý gần 40 triệu dòng dữ liệu trên laptop cá nhân và phản hồi tức thì dưới 50 ms trên Cloud miễn phí không cần GPU.

![Kiến trúc 4 Tầng Filter-Coupled và Tam giác 3 Nguồn Dữ liệu Kiểm chứng](docs/assets/02_architecture_4layers.png)

1. **Tầng 1 — Big Data Out-of-Core ETL & Chống rò rỉ (`src/causalshield/etl.py`):**
   - Dùng **DuckDB** quét trực tiếp ~2 GB CSV gốc (**39.609.514 dòng** từ 8 bảng *Dunnhumby*) không tràn RAM.
   - Khóa chặt kỷ luật thời gian: toàn bộ hiệp biến quá khứ `Z` chỉ tính nghiêm ngặt ở `DAY < START_DAY` và `WEEK_NO < start_week`; định nghĩa biến can thiệp `T` theo chuẩn **Intent-to-Treat (`campaign_table`)** thay vì hành vi rút mã dùng (`coupon_redempt`) để loại bỏ thiên lệch tự chọn; bảo toàn 100% cỡ mẫu bằng mã hóa minh bạch `"Unknown"` cho 68% hộ thiếu nhân khẩu học.
2. **Tầng 2 — Dự báo Phần dư Mùa vụ & Cảnh báo sớm Conformal Trọng số + SHAP (`src/causalshield/forecasting.py`):**
   - Loại bỏ tuần biên không trọn vẹn (`< 7` ngày lịch thực tế), bảo toàn lịch sử `lag_52`, dự báo bằng **Seasonal-Residual L1 LightGBM** (**`WAPE 8,06% < Seasonal Naive 8,35%`**, **`sMAPE 17,28% < Naive 18,57%`**), tính ngưỡng sàn **Recency-Weighted Locally-Adaptive Conformal** (*Barber et al. 2023*, độ phủ thực nghiệm **`88,73%`**, báo giả **`3,43% ≤ 5,0%`** so với ngưỡng cứng BI `14,22%`) và giải thích yếu tố kéo tụt doanh số bằng **TreeSHAP**.
3. **Tầng 3 — Khám phá Đồ thị DAG, Suy luận Nhân quả Đa Chiến dịch & Kinh tế lượng Kệ hàng (`causal_discovery.py`, `causal_core.py`, `hillstrom_bench.py`, `cannibalization.py`):**
   - Tự động khám phá cấu trúc DAG từ dữ liệu (`34/103` cạnh), ước lượng `ATE / ATT / ATC` & `CATE(x) ≈ ITE` bằng **DoWhy + EconML**, hậu kiểm bằng **5/5 Refutations**, đường cong biến ẩn **Cinelli-Hazlett OVB**, **Out-of-Fold DR-OPE** với **Propensity-Adaptive `X-Learner`** trên vùng chồng lấn `Crump [0,10; 0,90]` (`Qini +9.005,4`, `Top-30% DR Lift +$78,39 > RFM +$72,69`), lặp lại tổng quát trên **3/3 chiến dịch lịch sử (`Campaign 8 · 13 · 18`)**, ma trận **Ablation 5 Mô hình Nhân quả × 2 Nhánh RCT × 3 Bậc Chi phí kèm Paired Bootstrap 95% CI** trên **Hillstrom 64K RCT** và mô hình **Two-Way Fixed Effects (`Store + Week FE`)** bóc tách ăn mòn kệ hàng.
4. **Tầng 4 — Quyết định *Filter-Coupled*, Điều phối Công bằng 4/5 & Bản tin A4 (`optimizer.py`, `fairness.py`, `brief_exporter.py`, `sme_adapter.py`):**
   - Nối trực tiếp cụm cửa hàng/ngành hàng bị báo động từ **Tab 1 → Tab 3**, tối ưu phân bổ voucher theo kỳ vọng (`Mean CATE`) hoặc cận dưới bảo thủ (`LCB`), tự động cân bằng hạn ngạch công bằng **Quy tắc 4/5 (`Disparate Impact ≥ 0,80`)**, nạp CSV POS thực tế ở **Tab 5** và xuất **Bản tin Hành động Sáng Thứ 2 (1 Trang A4)**.

---

## 3. Bản đồ 15 Thuật toán Khoa học Dữ liệu & Kinh tế lượng

Mỗi thuật toán trong **CausalShield** được lựa chọn để giải quyết một nút thắt thống kê cụ thể, đặt đúng vào từng module mã nguồn và từng Tab giao diện:

![Bản đồ 15 Thuật toán Khoa học Dữ liệu trong CausalShield](docs/assets/03_algorithm_map_15.png)

| Nhóm bài toán | Thuật toán / Kỹ thuật áp dụng | Module mã nguồn | Vị trí UI | Bảo chứng định lượng |
|---|---|---|---|---|
| **01. Chuỗi thời gian & Bất thường** | `Seasonal-Residual L1 LightGBM` · `Recency-Weighted Locally-Adaptive Conformal` · `TreeSHAP` | `src/causalshield/forecasting.py` | **Tab 1** | `WAPE` **`8,06% < 8,35%`** · Báo giả **`3,43% ≤ 5%`** · Sớm **`5,0 tuần`** |
| **02. Khám phá Đồ thị Nhân quả** | `Time Asymmetry (Z→T→Y)` · `GES (Occam BIC)` · `PC Fisher-z` *(chủ động bác bỏ `LiNGAM` tuyến tính)* | `src/causalshield/causal_discovery.py` | **Tab 2** | Tinh gọn **`34 / 103` cạnh** (`ΔBIC -3356,7`) · 3 *True Confounders* |
| **03. Khử nhiễu & Hiệu ứng Dị biệt** | `Spline Logit Overlap` · `Hájek IPW` · `Orthogonal LinearDML` · `CausalForestDML` | `src/causalshield/causal_core.py` | **Tab 2 – 3** | `Max SMD` **`1,50 → 0,10`** · Phân rã `ATE · ATT · ATC · ITE` |
| **04. Hậu kiểm & Kinh tế lượng Kệ** | `5/5 DoWhy OLS + DML Refuters` · `Cinelli-Hazlett Partial-R² OVB` · `Two-Way Fixed Effects (Store+Week FE)` | `causal_core.py` · `hillstrom_bench.py` · `cannibalization.py` | **Tab 2** | **`5/5 PASS`** (`p > 0,45`) · Lãi thực RCT **`+$1.408,81`** · Tách ăn mòn vs *Halo* |
| **05. Tối ưu, Đạo đức & Hành động** | `LCB Lower-Bound Policy` · `4/5 Fairness Quota Rebalancer (Φ, Ψ)` · `SHA-256 + A4 Brief Engine` | `optimizer.py` · `fairness.py` · `brief_exporter.py` · `sme_adapter.py` | **Tab 3 – 5** | `WARN → PASS` (**`1,02%`** *Price of Fairness*) · `ROI LCB` **`76,9%`** · 0 PII |

---

## 4. Trực quan hóa Hệ thống & Kết quả Thực nghiệm Kiểm chứng

### 4.1. Giải bài toán ngược bằng Khám phá Nhân quả có Ràng buộc Thời gian (`Temporal PC + GES BIC`)

Thay vì áp đặt đồ thị DAG chủ quan hay dùng mù quáng thuật toán `LiNGAM` (dễ đảo ngược chiều mũi tên vô lý `outcome_sales → treated` khi biến can thiệp `treated` là nhị phân `0/1` và chi tiêu bán lẻ lệch phải có nhiều điểm 0), **Tab 2** kết hợp khóa 3 tầng thời gian `Z (Quá khứ) → T (Chiến dịch) → Y (Doanh số tương lai)` với kiểm định độc lập có điều kiện `PC Fisher-z` và tìm kiếm tham lam tối ưu `BIC (GES)`, cắt bỏ gần 2/3 cạnh tương quan giả và chỉ đích danh 3 biến gây nhiễu thật (`pre_monetary`, `pre_avg_basket`, `has_demographics`).

![Khám phá Đồ thị Nhân quả từ Dữ liệu Temporal PC + GES BIC trên Tab 2](docs/assets/04_causal_discovery_dag.png)

---

### 4.2. Kiểm chứng Đa tầng Không Vòng vo: Holdout RCT, Tự ăn thịt Kệ hàng & Công bằng 4/5

Để chứng minh mô hình nhân quả không đánh giá vòng vo (*non-circular evaluation*), hệ thống đối chiếu độc lập trên tập Holdout thực nghiệm ngẫu nhiên có đối chứng **Hillstrom RCT (`n = 21.307` khách chưa từng chạm lúc huấn luyện)**, kết hợp phân tích **Two-Way Fixed Effects** trên `3.526` quan sát `Cửa hàng × Tuần` cho từng ngành hàng siêu thị và kiểm toán công bằng đa thuộc tính:

![Kết quả Kiểm chứng Lãi thực Holdout Hillstrom RCT, Tự ăn thịt Kệ hàng Two-Way FE và Công bằng 4/5](docs/assets/05_validation_rct_cannibalization_ovb.png)

| Hạng mục Thực nghiệm | Đối chứng / Baseline | Kết quả của CausalShield | Ý nghĩa Khoa học & Quản trị |
|---|---|---|---|
| **1. Tích hợp Big Data & UI Cache** | `39.609.514` dòng CSV gốc (~2 GB) | Nén còn **`0,39 MB`** Parquet/JSON | Phản hồi `< 50 ms` trên Cloud 1 GB RAM, 0 live-training lag |
| **2. Cảnh báo Sớm Conformal (Ablation 3 bậc)** | Ngưỡng cứng BI `-20%` báo giả **`14,22%`** (`Naive WAPE 8,35%`) | **`WAPE 8,06%`** · Độ phủ **`88,73%`** · Báo giả **`3,43%`** | Giảm `4,1×` báo giả, thu hẹp `27,7%` phương sai độ phủ so với Global Conformal |
| **3. Khôi phục ATE & Ablation 5 Mô hình RCT** | Holdout `+$0,8875` (`Mens`) & `+$0,4022` (`Womens`) × 3 mức chi phí | `LinearDML` **`+$0,8783`** (`96,2%` khử nhiễu); ở mã `$1,50–$3,00`, **`19/20` cặp nhân quả vượt RFM (`p < 0,05`; riêng `$3,00` cả `5/5` đạt `p < 0,001`)** | Paired Bootstrap 95% CI chứng minh ưu thế vượt trội khi chi phí voucher tăng (`+$2.327` đến `+$14.446` so với RFM) |
| **4. Lãi ròng Thực tế Holdout RCT (`Y(1)-Y(0)`)** | Top 20% Ngân sách: `RFM +$1.304` · `ML +$825` | **`+$1.408,81`** (**ROI thực tế `220,42%`**) | Đo trực tiếp trên kết quả thực tế RCT (Mốc 50%: **`+$2.998`** vs `RFM +$2.688`) |
| **5. Kiểm chứng Đa Chiến dịch & OOF DR-OPE** | 3 chiến dịch `TypeA` (`Campaign 8 · 13 · 18`) & vùng `Crump [0,10; 0,90]` | Khử **`93,2%–98,3%`** nhiễu VIP; **`ATC > ATT` đạt `3/3 (100%)`**; `OOF DR Qini +9.005,4` | `Propensity-Adaptive X-Learner` đạt `Top-30% DR Lift +$78,39` vượt `RFM +$72,69` |
| **6. Kiểm định Phản chứng Kép (5/5 Refuters)** | `Placebo` · `Random Common Cause` · `80% Subset` | **`5 / 5 PASSED`** (`p-value > 0,45`) | Vượt qua đồng thời trên cả `DoWhy OLS` lẫn `Orthogonal LinearDML` |
| **7. Tự ăn thịt Kệ hàng (`Two-Way Fixed Effects`)** | Hồi quy gộp chưa khử `Store FE + Week FE` | Ăn mòn chéo trung bình **`35,0%`** | Bánh mì (`82,1%`) & Phô mai (`81,9%`) tự ăn thịt nặng; Sữa tươi lan tỏa **Halo `+$13,13`** |
| **8. Điều phối Công bằng Quy tắc 4/5 (`DI ≥ 0,80`)** | Tối ưu thường bị `WARN` (`Min DI = 0,383`) | Chuyển toàn bộ **`WARN → PASS`** (`Min DI ≥ 0,802`) | *Price of Fairness* chỉ **`$14,12`** (**`1,02%`** lãi tối đa), giữ nguyên lãi **`+$1.376,60`** |

---

### 4.3. Phân rã Khung Kết quả Tiềm năng (`ATE · ATT · ATC`) & Đảo chiều Lợi nhuận Ròng

Phân rã hiệu ứng theo khung **Potential Outcomes (Rubin)** làm sáng tỏ nguyên nhân vì sao các đợt phát mã đại trà trước đây của doanh nghiệp kém hiệu quả:
- **Nhóm đã nhận chiến dịch cũ (`ATT`, `T = 1`):** Chỉ tạo sức bật **`+$4,90/hộ`**, nằm sâu dưới ngưỡng hòa vốn **`$16,67/hộ`** (với voucher `$5`, biên lãi gộp `30%`) vì phần lớn mã rơi vào nhóm khách VIP vốn tự mua.
- **Nhóm khách bị bỏ quên (`ATC`, `T = 0`):** Đạt sức bật **`+$11,47/hộ`** (**cao gấp `2,34 lần ATT`**) và nắm giữ tới **`478 / 684` (`69,9%`)** khách hàng vàng *Persuadables* chưa từng được tiếp cận.
- Khi chỉ phân bổ ngân sách vào đúng nhóm có lợi nhuận biên ròng dương, **CausalShield** đảo chiều khoản lỗ nặng của `RFM (-$4.010)` và `PredictiveML (-$3.808)` thành lãi ròng **`+$1.390,72` (ROI `+40,7%`, hoặc đẩy ROI vọt lên `+76,9%` ở chế độ thận trọng cận dưới `LCB`)** trên Benchmark quốc tế, và lãi ròng **`+4,30 triệu VNĐ` (ROI `+143%`)** trên bộ mô phỏng chuẩn POS SME Việt Nam.

![Phân rã ATE ATT ATC và Đảo chiều Lợi nhuận Ròng trên USD & SME VNĐ](docs/assets/06_att_atc_profit_reversal.png)

---

### 4.4. Trạm Nạp CSV POS Doanh nghiệp SME & "Bản tin Hành động Sáng Thứ 2" (1 Trang A4)

Để một chủ cửa hàng hoặc nhân viên Marketing SME vận hành được ngay mà **không cần đội ngũ Data Scientist**, **Tab 5 (`Dữ liệu Doanh nghiệp`)** cung cấp quy trình khép kín trong 5 giây:
1. **Tự động nhận diện cột song ngữ Việt – Anh:** Đọc trực tiếp file xuất từ **KiotViet / Sapo / Haravan** (kể cả tiêu đề tiếng Việt có dấu) lẫn chuẩn hóa đơn bán lẻ thực tế quốc tế **UCI Online Retail (`CustomerID, InvoiceDate, Quantity × UnitPrice`)** đi kèm sẵn trong thư mục [`data/sample_real_uci_sme/`](data/sample_real_uci_sme/README.md).
2. **Tự động tách Nhóm đối chứng tự nhiên (`T = 0`) & Băm ẩn danh `SHA-256`:** Khách hàng chưa nhận mã ở đợt cũ trở thành nhóm đối chứng tự nhiên để khử nhiễu; mọi SĐT/mã khách hàng được băm một chiều `SHA-256` ngay trên RAM (0 PII).
3. **Đồng bộ xuyên suốt Tab 1 → Tab 5, Tách sẵn 20% Nhóm Đối chứng Pilot & Xuất Bản tin Sáng Thứ 2 (1 Trang A4):** Bên cạnh file CSV danh sách khách *Nên Tặng Voucher* và *Cần Loại trừ*, cả **Tab 3 và Tab 5** đều tích hợp nút **Tách sẵn 20% Nhóm Đối chứng Pilot** (*Morgan-Rubin Stratified Block Rerandomization* theo `Chi nhánh × Mức chi tiêu cũ`, giữ độ lệch chuẩn hóa `|SMD| < 0,05`) xuất thẳng 2 file **Nhóm A gửi mã (80%)** và **Nhóm B đối chứng giữ lại (20%)** để chuỗi cửa hàng nhỏ đo ROI tiền thật sau 2–4 tuần, cùng nút **Tải Bản tin Hành động Sáng Thứ 2** (0% LLM ảo giác, khóa chống XSS) thành 1 trang A4 gồm đúng **3 đầu việc tuần mới**.

![Trạm Nạp Dữ liệu CSV POS Doanh nghiệp SME và Tối ưu Ngân sách VNĐ trên Tab 5](docs/assets/07_sme_pos_csv_station.png)

<p align="center">
  <img src="docs/assets/08_monday_action_brief_a4.png" alt="Bản tin Hành động Sáng Thứ 2 — 1 Trang A4 xuất trực tiếp từ CausalShield" width="760">
</p>

---

## 5. Cấu trúc Thư mục Kho Mã nguồn

```text
Causal-Shield/
├── README.md                          # Tổng quan dự án, ảnh minh họa hệ thống, bảng thực nghiệm & hướng dẫn chạy nhanh
├── pyproject.toml                     # Cấu hình package causalshield (src-layout) & pytest
├── requirements.txt                   # Danh sách thư viện Python 3.12 tương thích Streamlit Community Cloud
│
├── app/
│   └── streamlit_app.py               # Giao diện Web Clean Light Editorial 5 Tab (đọc cache 0,39 MB tức thì)
│
├── src/causalshield/                  # Lõi Khoa học Dữ liệu, Nhân quả & Kinh tế lượng (14 modules)
│   ├── config.py                      # Cấu hình tham số chiến dịch, mức ý nghĩa Conformal α, biên lãi & chi phí
│   ├── data_check.py                  # Kiểm tra schema 8 bảng CSV Dunnhumby & tự động tải Hillstrom RCT
│   ├── etl.py                         # [Tầng 1] DuckDB Out-of-Core ETL (39,61M dòng) & khóa chống rò rỉ thời gian
│   ├── forecasting.py                 # [Tầng 2] LightGBM chuẩn hóa + Locally-Adaptive Split Conformal + TreeSHAP
│   ├── causal_discovery.py            # [Tầng 3.0] Khám phá DAG có ràng buộc thời gian (Time Asymmetry + PC + GES BIC)
│   ├── causal_core.py                 # [Tầng 3A] DoWhy/EconML DML, ATE/ATT/ATC, 5/5 Refuters, Cinelli-Hazlett OVB
│   ├── hillstrom_bench.py             # [Tầng 3B] Khôi phục thiên lệch & Lãi thực Holdout trên Hillstrom 64K RCT
│   ├── cannibalization.py             # [Tầng 3C] Mô hình Two-Way Fixed Effects (Store + Week FE) đo tự ăn thịt kệ
│   ├── optimizer.py                   # [Tầng 4A] Tối ưu ngân sách Filter-Coupled (Mean/LCB) + 4/5 Fairness Rebalancer
│   ├── fairness.py                    # [Tầng 4B] Kiểm toán đạo đức dữ liệu Disparate Impact (Quy tắc 4/5 >= 0.80)
│   ├── brief_exporter.py              # [Tầng 4C] Kết xuất Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML/PDF, chống XSS)
│   ├── sme_adapter.py                 # Bộ nhận diện cột POS (KiotViet/Sapo & UCI Online Retail) + ẩn danh SHA-256
│   ├── ui_theme.py                    # Hệ thống thiết kế Clean Light Editorial & bảng màu đồ thị Plotly
│   └── cache_builder.py               # Điều phối toàn tuyến Tầng 1 -> 4 & đóng gói artifacts/ui_cache/
│
├── artifacts/ui_cache/                # Bộ nhớ đệm Parquet + JSON đóng gói sẵn (0,39 MB) để chạy Web ngay lập tức
├── data/sample_real_cafe_vn/          # Cặp CSV hóa đơn Quán Cafe Việt Nam thật (32.178 đơn · SHA-256 · 0% PII)
├── data/sample_real_uci_sme/          # Cặp CSV hóa đơn bán lẻ SME thực tế trích từ UCI Online Retail (CC BY 4.0)
├── scripts/                           # CLI tải dữ liệu (fetch_datasets.py) & chạy full pipeline (run_pipeline.py)
├── tests/                             # Bộ 64 bài kiểm thử tự động (11 module pytest + Streamlit AppTest)
└── docs/                              # Bộ Slide thuyết trình (PPTX / PDF / HTML), Hồ sơ Word & Tài liệu kỹ thuật
    ├── assets/                        # Bộ 8 ảnh minh họa HD hiển thị trên README
    ├── CausalShield-C36-BanKet.pptx   # Slide PowerPoint chính thức (7 slide chính 3p15s + 2 Phụ lục Q&A kèm Speaker Notes)
    ├── CausalShield-C36-BanKet-Slides.pdf   # Bản xuất PDF Full-HD của bộ Slide
    ├── CausalShield-C36-BanKet-Slides.html  # Bản Slide HTML5 trình chiếu trực tiếp trên trình duyệt
    ├── CausalShield-MoTaDeTai-v2-CausalDiscovery.docx # Hồ sơ thuyết minh chi tiết đề tài (Word)
    ├── project_overview.md            # Tài liệu đặc tả kiến trúc hệ thống & phương pháp luận
    ├── defense_guide.md               # Cẩm nang 12 câu hỏi chuyên sâu & giải trình khoa học
    └── ban_ket_c36_playbook.md        # Kịch bản trình bày 5 phút & Hỏi đáp kỹ thuật Đội C36
```

---

## 6. Hướng dẫn Cài đặt & Chạy Nhanh

### Cách 1 — Chạy ngay lập tức từ UI Cache đóng gói sẵn (`30 giây`, không cần tải 2 GB dữ liệu thô)

Kho mã nguồn đã đóng gói sẵn bộ nhớ đệm chuẩn xác thực từ 39,61 triệu bản ghi trong `artifacts/ui_cache/` (`0,39 MB`) cùng bộ hóa đơn SME thật trong `data/sample_real_uci_sme/`. Thành viên nhóm và Quý Giám khảo có thể khởi chạy ứng dụng ngay:

```powershell
# 1. Clone kho mã nguồn và đi vào thư mục dự án
git clone https://github.com/vle2362005-collab/Causal-Shield.git
cd Causal-Shield

# 2. Tạo môi trường ảo Python 3.12 và cài đặt thư viện
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e .

# 3. Chạy kiểm chứng toàn bộ 64/64 bài kiểm thử tự động
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 4. Khởi chạy Web Dashboard 5 Tab tại http://localhost:8501
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

> **Mẹo kiểm thử nhanh với hóa đơn SME thật:** Sau khi mở ứng dụng (hoặc truy cập trực tiếp [causalshield.streamlit.app](https://causalshield.streamlit.app)), vào **Tab 5 (`Dữ liệu Doanh nghiệp`)** và kéo-thả 2 file trong thư mục [`data/sample_real_uci_sme/`](data/sample_real_uci_sme/README.md) (`uci_online_retail_invoices.csv` và `uci_campaign_recipients.csv`) để xem hệ thống tự nhận diện cột, khử nhiễu nhân quả và xuất Bản tin A4 theo thời gian thực.

### Cách 2 — Tái lập toàn bộ Pipeline Offline từ Dữ liệu Thô Gốc (`~39,61 triệu bản ghi`)

Nếu muốn chạy lại toàn bộ quá trình ETL out-of-core và huấn luyện mô hình từ đầu:
1. Tải bộ dữ liệu công khai **Dunnhumby – The Complete Journey** (8 file CSV, ~2 GB) từ [Kaggle](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey) và đặt vào thư mục `data/raw/dunnhumby/`.
2. Chạy 2 lệnh CLI dưới đây (bộ dữ liệu **Kevin Hillstrom 64K RCT** sẽ được tải tự động về `data/raw/hillstrom.csv`):

```powershell
.\.venv\Scripts\python.exe scripts/fetch_datasets.py
.\.venv\Scripts\python.exe scripts/run_pipeline.py
```

---

## 7. Bộ Slide Thuyết trình & Hồ sơ Tài liệu Kỹ thuật

Toàn bộ tài liệu học thuật, hồ sơ thuyết minh và bộ Slide thuyết trình của **Đội C36** được lưu trữ đầy đủ, đồng bộ trong thư mục [`docs/`](docs/):

| Tài liệu | Định dạng | Mô tả nội dung |
|---|---|---|
| [**Slide Thuyết trình Chính thức (PowerPoint)**](docs/CausalShield-C36-BanKet.pptx) | `.pptx` | Bộ 9 Slide (7 slide chính chuẩn `3p15s` + 2 slide Phụ lục Q&A) kèm *Speaker Notes* & kịch bản Video `1p30s` |
| [**Slide Thuyết trình Bản in Full-HD (PDF)**](docs/CausalShield-C36-BanKet-Slides.pdf) | `.pdf` | Bản PDF độ phân giải cao `1920×1080` tương thích mọi thiết bị xem trực tiếp trên GitHub |
| [**Slide Thuyết trình Tương tác (HTML5)**](docs/CausalShield-C36-BanKet-Slides.html) | `.html` | Bản trình chiếu Web độc lập không phụ thuộc mạng ngoài (điều hướng phím mũi tên) |
| [**Hồ sơ Thuyết minh Đề tài**](docs/CausalShield-MoTaDeTai-v2-CausalDiscovery.docx) | `.docx` | Báo cáo Word trình bày đầy đủ cơ sở lý thuyết, kiến trúc và thực nghiệm |
| [**Tài liệu Trả lời & Giải trình Hội đồng Giám khảo**](docs/CausalShield-C36-TraLoi-BGK.docx) | `.docx` | Tổng hợp bản trả lời ngắn gọn & giải trình kỹ thuật trực tiếp các câu hỏi phản biện của BGK |
| [**Đặc tả Tổng thể & Kiến trúc Hệ thống**](docs/project_overview.md) | `.md` | Phân tích chi tiết kiến trúc 4 tầng, lựa chọn công nghệ `DuckDB + Parquet` & lộ trình mở rộng |
| [**Cẩm nang Giải trình Khoa học & Phản biện**](docs/defense_guide.md) | `.md` | Giải thích trực quan phương pháp luận & 12 câu hỏi chuyên sâu về Suy luận Nhân quả |
| [**Kịch bản Trình bày 5 Phút & Q&A Kỹ thuật**](docs/ban_ket_c36_playbook.md) | `.md` | Phân bổ thời lượng từng giây, kịch bản thao tác Live Demo & giải trình Kinh tế lượng |
| [**Hướng dẫn Bộ Hóa đơn Thật Quán Cafe VN (SHA-256)**](data/sample_real_cafe_vn/README.md) | `.md` | 32.178 hóa đơn thật tại Việt Nam (2,02 tỷ đ · 42 tuần · 0% PII) & hướng dẫn Demo Tab 5 |
| [**Hướng dẫn Bộ Hóa đơn Thật UCI Online Retail**](data/sample_real_uci_sme/README.md) | `.md` | Nguồn gốc học thuật (`DOI: 10.24432/C5BW33`, CC BY 4.0) & hướng dẫn nạp thử tại Tab 5 |

---

## Nguồn Dữ liệu Học thuật & Tuân thủ Đạo đức Dữ liệu

- **Dunnhumby – *The Complete Journey*:** Dữ liệu giao dịch siêu thị & chiến dịch tiếp thị ẩn danh công khai (~39,61 triệu bản ghi, 2.500 hộ gia đình trong 2 năm).
- **Kevin Hillstrom – *MineThatData E-Mail Analytics And Data Mining Challenge*:** Dữ liệu thử nghiệm đối chứng ngẫu nhiên (RCT) chuẩn quốc tế gồm 64.000 khách hàng.
- **UCI Machine Learning Repository – *Online Retail Dataset* (`DOI: 10.24432/C5BW33`, CC BY 4.0):** Dữ liệu hóa đơn bán lẻ SME thực tế tại Vương quốc Anh.
- **Bảo mật & Quyền riêng tư (0% PII):** Hệ thống không thu thập hay lưu trữ thông tin định danh cá nhân; toàn bộ mã khách hàng/số điện thoại khi nạp qua Tab 5 đều được băm một chiều **SHA-256** ngay trên bộ nhớ tạm.
