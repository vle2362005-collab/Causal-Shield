# Tài liệu Mô tả Tổng thể Bài thi & Kiến trúc Hệ thống — CausalShield

---

## 1. Thông tin chung về bài thi

- **Tên đề tài (Tiếng Việt):** **CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME**
- **Tên đề tài (Tiếng Anh):** *CausalShield: Accessible Causal Intelligence for SME Promotion Optimization and Sales Early-Warning*
- **Cuộc thi:** HUTECH IT Got Talent — **Bảng C: Khoa học Dữ liệu (Data Science) · Đội C36**
- **Ứng dụng Live Cloud (24/7):** https://causalshield.streamlit.app
- **Mã nguồn GitHub:** https://github.com/vle2362005-collab/Causal-Shield.git
- **Định vị cốt lõi:**  
  > *CausalShield không thay thế phần mềm bán hàng (POS/CRM) hay hứa giải quyết 100% mọi biến động bên ngoài — mà là **mảnh ghép trí tuệ nhân quả (Causal Intelligence Layer)** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn lớn (Uber, Booking.com, Wayfair, Meituan) ngay trên dữ liệu bán hàng POS sẵn có, tối ưu ngân sách khuyến mãi và cảnh báo sớm sụt giảm doanh số có kiểm chứng khoa học.*

### Độ khớp với Thể lệ Bảng C (Khoa học Dữ liệu)
| Tiêu chí Bảng C | Cách CausalShield đáp ứng |
|---|---|
| **Làm sạch & tích hợp Big Data** | Xử lý out-of-core **39.609.514 bản ghi** liên kết 8 bảng (*Dunnhumby Complete Journey*) bằng DuckDB thành UI Cache gọn nhẹ (`0,39 MB`). |
| **Phân tích thống kê, hành vi & xu hướng** | Ứng dụng trọn bộ **Khám phá Nhân quả (Temporal PC + GES BIC)**, **Khung Kết quả Tiềm năng (`ATE / ATT / ATC` & mô phỏng cá nhân `ITE ≈ CATE`)**, **Suy luận Nhân quả (`do-calculus`, `Double ML`)** và **Kinh tế lượng `Two-Way Fixed Effects`** bóc tách tự ăn thịt kệ hàng (*Cannibalization vs. Halo*). |
| **Mô hình dự báo & Phát hiện bất thường** | **Seasonal-Residual L1 LightGBM** (`WAPE 8,06% < Seasonal Naive 8,35%`, `sMAPE 17,28% < 18,57%`) + **Recency-Weighted Locally-Adaptive Conformal Prediction** (độ phủ thực nghiệm `88,73%`, báo giả `3,43% ≤ 5%` so với ngưỡng cứng BI `14,22%`) phát hiện sớm sụt giảm `5,0 tuần` kèm TreeSHAP nguyên nhân gốc. |
| **Tối ưu hóa vận hành & Hỗ trợ ra quyết định** | Bộ tối ưu phân bổ ngân sách có ràng buộc (*Filter-Coupled What-If Profit Optimizer*), hỗ trợ khẩu vị rủi ro cận dưới **LCB (`ROI 76,9%`)**, **Ràng buộc Công bằng 4/5 (`WARN → PASS`, chi phí đánh đổi chỉ `1,02%`)** và xuất **Bản tin Hành động Sáng Thứ 2 (1 Trang A4)**. |
| **Trực quan hóa phục vụ quản trị** | Giao diện **Clean Light Editorial 5 Tab** bằng Streamlit + Plotly, tích hợp trạm nạp CSV KiotViet/Sapo & hóa đơn thật **UCI Online Retail** đồng bộ trực tiếp toàn bộ Tab 1–5. |
| **Phương pháp luận chặt, minh bạch & Đạo đức dữ liệu** | Kiểm chứng đa tầng không vòng vo (**Ablation 5 Mô hình × 2 Nhánh RCT × 3 Mức chi phí kèm Paired Bootstrap 95% CI** trên Hillstrom RCT, Lãi thực Holdout `+$1.408,81`, **Tổng quát hóa 3/3 Chiến dịch `Campaign 8 · 13 · 18`**, Overlap/SMD `< 0,10`, **5/5 Refutation Tests**, **Cinelli-Hazlett OVB**, **Propensity-Adaptive X-Learner OOF DR-OPE `Qini +9.005,4`**), ẩn danh `SHA-256` (0 PII) và *Model Card*. |

---

## 2. Bài toán, Khoảng trống thị trường & Dẫn chứng thực tế

### Vấn đề doanh nghiệp SME đang gặp phải
Trong bối cảnh hành vi khách hàng thay đổi nhanh và cạnh tranh khốc liệt, doanh nghiệp cần biết sản phẩm nào đang tụt sức mua, nguyên nhân đến từ đâu và nên dồn ngân sách khuyến mãi vào nhóm khách hàng nào. Tuy nhiên, thị trường hiện có một **khoảng trống lớn**:
1. **POS & BI truyền thống** (*KiotViet, Sapo, Haravan, Power BI*): Chỉ mô tả quá khứ và cảnh báo bằng ngưỡng cứng (nhiều báo động giả). Xếp hạng khách hàng theo **RFM / doanh số cũ cao nhất** vô tình đổ voucher vào nhóm **Sure Things** (khách vốn tự mua → lãng phí ngân sách) và **Sleeping Dogs** (khách khó chịu khi bị nhắn tin quảng cáo).
2. **Nền tảng A/B Testing & Causal của Big Tech** (*Uber, Booking.com, Wayfair, Meituan*): Đã chứng minh hiệu quả vượt trội nhưng đòi hỏi hạ tầng A/B testing ngẫu nhiên hàng triệu người dùng và đội ngũ Data Scientist chuyên sâu — vượt xa khả năng của 99% doanh nghiệp SME.

### Dẫn chứng thực tế từ các công trình & doanh nghiệp quốc tế
- **Booking.com** (*KDSM — Knowledge Distillation & Sample Matching*): Uplift Modeling giúp **giảm 6,5% chi phí cho mỗi đêm phòng tăng thêm**.
- **Uber** (*Multi-Treatment Uplift with Cost Optimization*, mã nguồn mở `CausalML`): Chuyển từ dự đoán phản hồi sang tối ưu lợi nhuận ròng có ràng buộc chi phí khuyến mãi.
- **Wayfair** (`pylift`) & **Meituan** (*ECUP*): Phân bổ quảng cáo/coupon theo Uplift để tránh bào mòn biên lợi nhuận vào nhóm *Sure Things*.
- **Benchmark Criteo Uplift:** Phát khuyến mãi đại trà thường cho ROI ròng âm sâu, trong khi chọn lọc nhóm *Persuadables* giúp đảo chiều sang ROI ròng dương hai đến ba chữ số.

---

## 3. Phương pháp luận Khoa học Dữ liệu (Kiến trúc 4 Tầng)

```mermaid
flowchart TD
    A["Dunnhumby 8 Bảng (39,61M bản ghi)"] --> B["Tầng 1: DuckDB Out-of-Core ETL\nChống rò rỉ DAY < START_DAY & WEEK < start_week\nIntent-to-Treat + Mã hóa Unknown"]
    U["KiotViet / UCI Online Retail CSV"] --> B
    H["Hillstrom RCT (64K bản ghi)"] --> G["Tầng 3B: Benchmark Khôi phục Thiên lệch\n& Lãi thực Không vòng vo trên 21.307 Holdout"]
    B --> C["Tầng 2: LightGBM Chuẩn hóa\n+ Locally-Adaptive Conformal 90%\n+ TreeSHAP Nguyên nhân gốc"]
    B --> D["Tầng 3.0 - 3C: Khám phá DAG (PC + GES BIC)\nEconML LinearDML & CausalForestDML\n5/5 Refutations + Cinelli-Hazlett OVB\nTwo-Way Fixed Effects Cannibalization"]
    C -- "Filter-Coupled:\nCụm CH / Ngành hàng báo động" --> E["Tầng 4: What-If Optimizer (Mean & LCB)\n+ 4/5 Fairness Quota Rebalancer\n+ Bản tin Hành động Sáng Thứ 2 (A4)"]
    D --> E
    E --> F["UI Cache Gọn (0,39 MB Parquet/JSON)\n-> Streamlit Cloud Dashboard 5 Tab"]
    G --> F
```

### Tóm tắt 4 tầng xử lý
1. **Tầng 1 — Big Data ETL & Chống rò rỉ (`etl.py`):**
   - Quét trực tiếp 8 CSV (~2,59M `transaction_data` + ~36,8M `causal_data` = ~39,4M dòng) bằng DuckDB không nạp toàn bộ vào RAM.
   - Đảm bảo **tính chặt chẽ thời gian**: mọi biến gây nhiễu $Z$ tính nghiêm ngặt trước `START_DAY`; mức độ tiếp xúc trưng bày/tờ rơi chặn chặt `WEEK_NO < start_week` để không rò rỉ tuần ra mắt chiến dịch.
   - Biến can thiệp $T$ chuẩn **Intent-to-Treat (ITT)** từ `campaign_table` (không dùng `coupon_redempt` để tránh thiên lệch tự chọn); kiểm soát chiến dịch trước đó (`pre_prior_campaigns`).
   - Giữ trung thực 100% cấu trúc dữ liệu: **Cụm Cửa hàng (`CLUSTER_1..K`)** và **Chu kỳ tuần (`WEEK_NO % 52`)**; giữ đủ 2.500 hộ bằng cách mã hóa `"Unknown"` cho ~68% hộ thiếu nhân khẩu học.
2. **Tầng 2 — Conformal Early-Warning & SHAP (`forecasting.py`):**
   - Điền đủ lưới tuần liên tục (không bỏ sót tuần doanh số = 0).
   - Chia tuyến tính `Train → Calibration → Test`, dự báo tỷ lệ chuẩn hóa theo nền (`sales_value / series_train_mean`) bằng **LightGBM** (so sánh với **Seasonal Naive `lag_52`**).
   - Tính khoảng tin cậy **Split Conformal Prediction** (mục tiêu độ phủ $1 - \alpha = 90\%$) để cảnh báo sớm điểm rơi thủng cận dưới và dùng **TreeSHAP** giải thích trực tiếp yếu tố kéo tụt nhu cầu so với nền.
3. **Tầng 3 — Khám phá Nhân quả (Causal Discovery) + Lõi Suy luận Nhân quả & Kiểm chứng (`causal_discovery.py`, `causal_core.py`, `hillstrom_bench.py`):**
   - **Giải bài toán ngược (Temporal-Constrained Causal Discovery):** Kết hợp **Bất đối xứng Thời gian (`Z → T → Y`)**, **Tìm kiếm Tham lam tối ưu BIC (`GES` / Nguyên lý Occam)** và **Kiểm định Độc lập có Điều kiện (`PC Fisher-z`, $p < 0.05$)** để tự động tinh gọn cấu trúc đồ thị từ dữ liệu (giữ `34 / 103` cạnh thực chất trên Dunnhumby, chỉ rõ 3 `True Confounders` là `pre_monetary`, `pre_avg_basket`, `has_demographics`), đồng thời tránh bẫy đảo ngược mũi tên của **LiNGAM** trên biến can thiệp nhị phân `treated`.
   - Áp dụng trọn vẹn **3 món quà của Suy luận Nhân quả & Khung Kết quả Tiềm năng (Potential Outcomes)**: (1) Toán tử `do(T)` & `DoWhy` Back-door DAG; (2) Khử yếu tố gây nhiễu đa chiều (`IPW`, `Double Machine Learning` kèm kiểm tra *Overlap/Positivity* và *Covariate Balance SMD < 0.10*); (3) Ước lượng đầy đủ **3 loại hiệu ứng nhân quả** gồm **ATE** toàn tệp (`+$7,51/hộ`), **ATT** hậu kiểm nhóm đã gửi mã `T=1` (`+$4,90/hộ` — dưới ngưỡng hòa vốn `\$16,67`), **ATC** cơ hội ở nhóm bị bỏ quên `T=0` (`+$11,47/hộ` — cao gấp **2,34 lần ATT**, nắm giữ **69,9%** khách *Persuadables*), và **CATE $\tau(x) \approx \text{ITE}$** (`LinearDML`, `CausalForestDML` từ `EconML`) đối chiếu trực tiếp 2 kịch bản giả định cá nhân ($\hat{Y}_i(1)$ vs. $\hat{Y}_i(0)$) để phân loại 4 nhóm hành vi (*Persuadables, Sure Things, Lost Causes, Sleeping Dogs*).
   - **Hệ thống kiểm chứng đa tầng chống đánh giá vòng vo:**
     1. Chứng minh khôi phục đáp án thật (*Ground-Truth ATE khử `96,2%` sai lệch & Lãi ròng thực tế không vòng vo `+$1.408,81` / ROI `220,4%` ở ngân sách 20%*) trên tập Holdout độc lập (`n = 21.307`) của **Hillstrom RCT**.
     2. Kiểm tra điều kiện toán học *Overlap* (`1.649 / 2.500` hộ) & *Covariate Balance* (`Max SMD: 1,50 → 0,10`).
     3. Chạy **5/5 kiểm định phản chứng kép** (*Placebo Treatment*, *Random Common Cause*, *80% Data Subset* trên cả `DoWhy Back-door OLS` lẫn `Orthogonal LinearDML`, toàn bộ `PASSED` với `p > 0,45`) kèm đường cong độ nhạy biến ẩn **Cinelli-Hazlett Partial-$R^2$ OVB**.
     4. Đánh giá bằng **Out-of-Fold Doubly Robust Off-Policy Evaluation (DR-OPE)** và mô hình kinh tế lượng **Two-Way Fixed Effects (`Store FE + Week FE`)** bóc tách hiện tượng tự ăn thịt kệ hàng (*Promo Cannibalization*: Bánh mì `82,1%`, Phô mai `81,9%`) so với lan tỏa tích cực (*Halo*: Sữa tươi `+$13,13`).
4. **Tầng 4 — Tối ưu Ngân sách (Mean & LCB), Cân bằng Công bằng 4/5 & Bản tin A4 (`optimizer.py`, `fairness.py`, `brief_exporter.py`):**
   - **Liên kết Filter-Coupled, Khẩu vị LCB & Mô phỏng 2 Kịch bản Cá nhân (`Potential Outcomes Inspector`):** Chọn Cụm Cửa hàng / Ngành hàng đang báo động từ Tab 1 → lọc đúng tập hộ gia đình tương ứng sang Tab 3 để tính ngân sách giải cứu tối ưu (hỗ trợ cả kỳ vọng `Mean CATE` lẫn cận dưới bảo thủ `Lower-Confidence-Bound LCB` đẩy ROI lên `76,9%`), đồng thời đối chiếu trực tiếp **Kịch bản 1 (Nếu gửi mã $\hat{Y}_i(1)$)** và **Kịch bản 2 (Giả định không gửi $\hat{Y}_i(0)$)**.
   - **Kiểm toán & Điều phối Công bằng (`4/5 Fairness Quota Rebalancer`):** Đánh giá *Disparate Impact Ratio* ($\ge 0,80$, quy tắc 4/5) trên phân tập có nhân khẩu học đầy đủ (~801 hộ) và tích hợp bộ tối ưu thế hai tầng $(\Phi, \Psi)$ tự động chuyển trạng thái từ `WARN` sang `PASS` trên mọi nhóm Tuổi & Thu nhập với chi phí đánh đổi (*Price of Fairness*) chỉ `\$14,12` (`1,02%` lợi nhuận tối đa).
   - **Xuất Bản tin Hành động Sáng Thứ 2 (`brief_exporter.py`):** Kết xuất tức thì 1 trang HTML/PDF khổ A4 (0% LLM ảo giác, chống XSS qua `html.escape`) tóm lược đúng 3 hành động tuần mới từ kết quả thực trên RAM.

---

## 4. Kiến trúc Công nghệ: Frontend, Backend, Database & ML Stack

Hệ thống được thiết kế theo mô hình **Decoupled Offline Analytics + Lightweight Interactive Serving** (tách hẳn lớp huấn luyện/ETL chạy offline khỏi lớp giao diện đọc cache) để vừa xử lý được gần 40 triệu bản ghi trên laptop phổ thông, vừa demo cực mượt và tiết kiệm chi phí vận hành cho SME.

### 4.1. Tổng hợp Công nghệ theo từng tầng

| Tầng hệ thống | Đã triển khai & Kiểm chứng trong Hệ thống Hiện tại | Định hướng mở rộng Thương mại hóa SaaS / Enterprise |
|---|---|---|
| **Frontend (Giao diện người dùng)** | **Streamlit `1.68.0`** + **Plotly `7.2.0`** (Web app **5 tab** Clean Light Editorial, đồng bộ `st.session_state` giữa Tab 1 → Tab 5, kết xuất **Bản tin Hành động Sáng Thứ 2 khổ A4**, triển khai 24/7 trên Streamlit Community Cloud). | Giữ Streamlit cho bản SME gọn nhẹ, hoặc bổ sung cổng **Next.js + Tailwind CSS** cho chuỗi bán lẻ đa chi nhánh phân quyền theo vai trò. |
| **Backend & API / Pipeline Orchestration** | **Python `3.12`** dạng gói module chuẩn (`src/causalshield/` gồm 14 module) + CLI điều phối 1 lệnh (`scripts/run_pipeline.py`, `scripts/fetch_datasets.py`) + bộ nhận diện cột tự động tiếng Việt KiotViet/Sapo & tiếng Anh `UCI Online Retail`. | Tách dịch vụ **FastAPI** (REST API & Webhook nối trực tiếp KiotViet/Sapo/Haravan/Zalo OA) + lịch chạy batch hằng tuần (**APScheduler / Cron**) trong **1 Docker container** (RAM 8–16 GB, không cần GPU). |
| **Database & Storage (Lưu trữ & OLAP)** | **Embedded Analytical Lakehouse:**<br>• **DuckDB `2.0.1`:** OLAP nhúng xử lý SQL out-of-core trên **39.609.514 dòng CSV** không tràn RAM.<br>• **Apache Parquet (`PyArrow`, nén Snappy):** Đóng gói **UI Cache tĩnh chỉ `0,39 MB`** (`artifacts/ui_cache/`).<br>• **SHA-256 Anonymization:** Băm một chiều mã/SĐT khách hàng ngay cổng nạp CSV. | **DuckDB + Object Storage (S3 / MinIO)** phân tách dữ liệu multi-tenant theo doanh nghiệp, kết hợp **PostgreSQL** lưu nhật ký chiến dịch và lịch sử cảnh báo. |
| **Data Science & Causal ML Engine** | • **Dự báo & Giải thích:** `LightGBM`, `TreeSHAP`, Locally-Adaptive Split Conformal.<br>• **Khám phá & Suy luận Nhân quả:** `Temporal PC + GES BIC`, `DoWhy` + `EconML` (`LinearDML`, `CausalForestDML`), **5/5 Refutations**, **Cinelli-Hazlett OVB**, **Two-Way Fixed Effects Cannibalization**.<br>• **Tối ưu & Công bằng:** `Mean / LCB Policy` + `4/5 Fairness Quota Rebalancer`. | Bổ sung biến công cụ (**Instrumental Variables**) cho các đợt xả hàng tồn kho động và mô hình hóa khuyến mãi đa mức mệnh giá (**Multi-Valued Continuous Treatment**). |
| **Testing & Quality Assurance** | **Pytest `9.2.0`** + `streamlit.testing.v1.AppTest` — **63/63 bài kiểm thử tự động PASS** bao phủ toàn bộ 4 tầng, tính tất định 100% ETL đa chiến dịch, Ablation Conformal 3 bậc, Causal Discovery, 5/5 Refutations, Đa chiến dịch `8 · 13 · 18`, Ablation Hillstrom 5 mô hình × 2 nhánh × 3 chi phí Bootstrap CI, Two-Way FE Cannibalization, 4/5 Fairness Rebalancer, chống XSS Bản tin A4 và smoke test 5 tab USD/VNĐ. | Bổ sung GitHub Actions CI/CD chạy tự động bộ 63 bài kiểm thử trên mỗi Pull Request. |

### 4.2. Vì sao chọn **DuckDB + Parquet** thay vì MySQL / PostgreSQL truyền thống?
- MySQL/PostgreSQL là cơ sở dữ liệu giao dịch theo hàng (**OLTP**): nạp và `JOIN`/`GROUP BY` 36,8 triệu dòng `causal_data.csv` với 2,59 triệu giao dịch rất chậm, nặng ổ cứng và đòi hỏi cài đặt dịch vụ DB riêng.
- **DuckDB + Parquet** là kiến trúc phân tích theo cột (**OLAP**) chuẩn hiện đại của ngành Data Science: chạy **zero-setup** ngay trong Python, xử lý song song đa luồng, đọc/nén out-of-core ~39,4 triệu dòng thành file Parquet chỉ vài MB trong vài giây trên máy cá nhân, đồng thời đẩy chi phí cloud cho SME xuống cực thấp (~10–30 USD/tháng).

---

## 5. Cấu trúc thư mục Project chi tiết

```text
causalshield/
├── README.md                          # Tổng quan dự án, ảnh minh họa trực quan, bảng thực nghiệm & hướng dẫn chạy nhanh
├── pyproject.toml                     # Khai báo package causalshield (src layout) và cấu hình pytest
├── requirements.txt                   # Danh sách thư viện Python 3.12 (tương thích Streamlit Community Cloud)
├── .gitignore                         # Loại trừ .venv/, dữ liệu thô ~2GB và file tạm khỏi Git
│
├── app/                               # [FRONTEND DASHBOARD — 5 TAB]
│   └── streamlit_app.py               # Giao diện Clean Light Editorial 5 Tab đọc UI cache 0,39 MB tức thì
│
├── src/causalshield/                  # [BACKEND & DATA SCIENCE CORE — 14 MODULES]
│   ├── __init__.py                    # Khởi tạo package & phiên bản
│   ├── config.py                      # ProjectConfig: đường dẫn, chiến dịch mục tiêu, alpha, biên lãi/chi phí
│   ├── data_check.py                  # Kiểm tra schema 8 CSV Dunnhumby (all_varchar=true) & tải Hillstrom RCT
│   ├── etl.py                         # [Tầng 1] DuckDB out-of-core ETL (39,61M bản ghi) -> Parquet chống rò rỉ
│   ├── forecasting.py                 # [Tầng 2] LightGBM chuẩn hóa + Locally-Adaptive Split Conformal + TreeSHAP
│   ├── causal_discovery.py            # [Tầng 3.0] Khám phá nhân quả có ràng buộc thời gian (Time Asymmetry + PC + GES BIC)
│   ├── causal_core.py                 # [Tầng 3A] DoWhy/EconML DML, ATE/ATT/ATC, 5/5 Refutations, Cinelli-Hazlett OVB
│   ├── hillstrom_bench.py             # [Tầng 3B] Khôi phục thiên lệch & Lãi thực không vòng vo trên Hillstrom RCT (64K)
│   ├── cannibalization.py             # [Tầng 3C] Kinh tế lượng Two-Way Fixed Effects (Store + Week FE) đo tự ăn thịt kệ
│   ├── optimizer.py                   # [Tầng 4A] Tối ưu ngân sách Filter-Coupled (Mean & LCB) + 4/5 Fairness Rebalancer
│   ├── fairness.py                    # [Tầng 4B] Kiểm toán công bằng Disparate Impact (>= 0.80) trên phân nhóm nhân khẩu
│   ├── brief_exporter.py              # [Tầng 4C] Kết xuất Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML/PDF, chống XSS)
│   ├── sme_adapter.py                 # Bộ chuyển đổi CSV POS (KiotViet/Sapo & UCI Online Retail) + ẩn danh SHA-256
│   ├── ui_theme.py                    # Hệ thống thiết kế Clean Light Editorial & Plotly theme đồng nhất
│   └── cache_builder.py               # Điều phối pipeline end-to-end & đóng gói UI cache Parquet/JSON (0,39 MB)
│
├── artifacts/ui_cache/                # [PRECOMPUTED UI CACHE — 0,39 MB] Chạy Dashboard ngay không cần tải 2GB CSV thô
├── data/sample_real_uci_sme/          # [DỮ LIỆU HÓA ĐƠN SME THẬT] Cặp CSV trích xuất từ UCI Online Retail (CC BY 4.0)
├── scripts/                           # [CLI VẬN HÀNH OFFLINE] fetch_datasets.py & run_pipeline.py
├── tests/                             # [KIỂM THỬ TỰ ĐỘNG — 63/63 PASS] 11 module pytest bao phủ toàn diện hệ thống
└── docs/                              # [TÀI LIỆU KỸ THUẬT, SLIDE THUYẾT TRÌNH & ẢNH MINH HỌA]
    ├── assets/                        # Bộ 8 ảnh minh họa HD phục vụ README.md
    ├── CausalShield-C36-BanKet.pptx   # Bộ Slide PowerPoint chính thức (11 slide kèm Speaker Notes)
    ├── CausalShield-C36-BanKet-Slides.pdf   # Bản xuất PDF Full-HD của bộ Slide
    ├── CausalShield-C36-BanKet-Slides.html  # Bản Slide HTML5 tương tác trực tiếp trên trình duyệt
    ├── CausalShield-MoTaDeTai-v2-CausalDiscovery.docx # Hồ sơ thuyết minh chi tiết đề tài (Word)
    ├── project_overview.md            # Tài liệu mô tả tổng thể kiến trúc & phương pháp luận
    ├── defense_guide.md               # Cẩm nang 12 câu hỏi chuyên sâu & giải trình khoa học
    └── ban_ket_c36_playbook.md        # Kịch bản trình bày 5 phút & Hỏi đáp kỹ thuật Đội C36
```

---

## 6. Cách vận hành thực tế cho Doanh nghiệp SME & Lộ trình phát triển

### 3 mô hình vận hành cho SME Việt Nam (không cần Data Scientist)
1. **SME nhỏ / Dùng thử (Upload CSV):** Xuất 2 bảng tối thiểu (*Hóa đơn bán hàng* + *Lịch sử khuyến mãi*) từ KiotViet/Sapo/Haravan → kéo-thả lên web chọn mẫu ngành sẵn có → nhận cảnh báo sụt giảm & danh sách SĐT mã hóa nhóm `Persuadables` để gửi ưu đãi.
2. **Chuỗi SME 5–50 chi nhánh (Weekly Batch API):** Nối API/Webhook 1 lần với POS & Zalo OA → tối Chủ nhật hệ thống chạy tự động, sáng Thứ 2 gửi cảnh báo Conformal cho quản lý, trưa Thứ 2 Marketing kéo ngân sách trên Tab 3 xuất danh sách giải cứu.
3. **Doanh nghiệp vừa nhạy cảm dữ liệu (On-Premise Docker):** Chạy 1 Docker container nội bộ trên máy chủ 8–16 GB RAM (không cần GPU), dữ liệu không rời khỏi doanh nghiệp.

### Trạng thái hoàn thiện & Lộ trình mở rộng
- **Đã hoàn thành & Kiểm chứng 100% (63/63 Test PASS):** Toàn bộ kiến trúc 4 tầng trên **39.609.514 bản ghi Dunnhumby** (`Campaign 8, 13, 18`), **64.000 khách Hillstrom RCT** (lãi thực Holdout không vòng vo & ma trận Ablation 5 mô hình × 2 nhánh × 3 bậc chi phí kèm Paired Bootstrap 95% CI), cặp hóa đơn thật **UCI Online Retail (`DOI: 10.24432/C5BW33`)**, **5/5 Refutations**, **Cinelli-Hazlett OVB**, **Two-Way Fixed Effects Cannibalization**, **4/5 Fairness Quota Rebalancer (`WARN → PASS`)**, **Bản tin Hành động Sáng Thứ 2 (1 Trang A4)** và ứng dụng Web 5 Tab chạy 24/7 tại `https://causalshield.streamlit.app`.
- **Định hướng mở rộng sau cuộc thi:** Đóng gói Connector API / Webhook tự động đồng bộ hằng đêm với KiotViet, Sapo, Haravan & Zalo ZNS; mở rộng mô hình biến công cụ (*Instrumental Variables*) cho các đợt thanh lý hàng tồn kho động và tối ưu khuyến mãi đa bậc mệnh giá.
