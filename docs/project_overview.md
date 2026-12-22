# Tài liệu Mô tả Tổng thể Bài thi & Kiến trúc Hệ thống — CausalShield

---

## 1. Thông tin chung về bài thi

- **Tên đề tài (Tiếng Việt):** **CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME**
- **Tên đề tài (Tiếng Anh):** *CausalShield: Accessible Causal Intelligence for SME Promotion Optimization and Sales Early-Warning*
- **Cuộc thi:** IT Got Talent — **Bảng C: Khoa học Dữ liệu (Data Science)**
- **Mã nguồn GitHub:** https://github.com/vle2362005-collab/Causal-Shield.git
- **Định vị cốt lõi:**  
  > *CausalShield không thay thế phần mềm bán hàng (POS/CRM) hay hứa giải quyết 100% mọi biến động bên ngoài — mà là **mảnh ghép trí tuệ nhân quả (Causal Intelligence Layer)** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn lớn (Uber, Booking.com, Wayfair, Meituan) ngay trên dữ liệu bán hàng POS sẵn có, tối ưu ngân sách khuyến mãi và cảnh báo sớm sụt giảm doanh số có kiểm chứng khoa học.*

### Độ khớp với Thể lệ Bảng C (Khoa học Dữ liệu)
| Tiêu chí Bảng C | Cách CausalShield đáp ứng |
|---|---|
| **Làm sạch & tích hợp Big Data** | Xử lý out-of-core >39,4 triệu bản ghi liên kết 8 bảng (*Dunnhumby Complete Journey*) bằng DuckDB thành Parquet gọn nhẹ. |
| **Phân tích thống kê, hành vi & xu hướng** | Ứng dụng trọn bộ **Khám phá Nhân quả (Temporal PC + GES BIC)**, **Khung Kết quả Tiềm năng (`ATE / ATT / ATC` & mô phỏng cá nhân `ITE ≈ CATE`)** và **Suy luận Nhân quả (`do-calculus`, `Deconfounding`)** phân loại 4 nhóm hành vi (*Persuadables, Sure Things, Lost Causes, Sleeping Dogs*). |
| **Mô hình dự báo & Phát hiện bất thường** | LightGBM chuẩn hóa theo nền + **Split Conformal Prediction** (bảo chứng độ phủ $1-\alpha$) phát hiện sớm sụt giảm kèm SHAP nguyên nhân gốc. |
| **Tối ưu hóa vận hành & Hỗ trợ ra quyết định** | Bộ tối ưu phân bổ ngân sách khuyến mãi có ràng buộc (*Filter-Coupled What-If Profit Optimizer*) quy đổi thẳng ra lợi nhuận ròng & ROI. |
| **Trực quan hóa phục vụ quản trị** | Giao diện **Clean Light Editorial 5 Tab** bằng Streamlit + Plotly, tích hợp trạm nạp CSV KiotViet/Sapo (VNĐ) đồng bộ trực tiếp toàn bộ Tab 1–5. |
| **Phương pháp luận chặt, minh bạch & Đạo đức dữ liệu** | Hệ thống kiểm chứng 4 tầng (Hillstrom RCT ground truth, Overlap/SMD < 0.1, 3 Refutation Tests, OOF DR-OPE), 100% không PII, tích hợp *Fairness Audit (Disparate Impact $\ge 0.80$)* và *Model Card*. |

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
    A["Dunnhumby 8 Bảng (~39,4M bản ghi)"] --> B["Tầng 1: DuckDB Out-of-Core ETL\nChống rò rỉ DAY < START_DAY & WEEK < start_week\nIntent-to-Treat + Mã hóa Unknown"]
    H["Hillstrom RCT (64K bản ghi)"] --> G["Tầng 3B: Benchmark Khôi phục Thiên lệch\nCố ý gây selection bias -> Đối chiếu RCT thật"]
    B --> C["Tầng 2: LightGBM Chuẩn hóa\n+ Split Conformal Early-Warning\n+ SHAP Nguyên nhân gốc"]
    B --> D["Tầng 3A: Lõi Suy luận Nhân quả\nDoWhy Back-door DAG + Overlap/SMD < 0.1\nEconML LinearDML & CausalForestDML\n3 Refutation Tests + Out-of-Fold DR-OPE"]
    C -- "Filter-Coupled:\nCụm CH / Ngành hàng báo động" --> E["Tầng 4: What-If Profit Optimizer\n+ Fairness Audit (Disparate Impact >= 0.80)"]
    D --> E
    E --> F["UI Cache Gọn (< 50 MB Parquet/JSON)\n-> Streamlit Dashboard 4 Tab"]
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
   - **Hệ thống kiểm chứng 4 tầng chống đánh giá vòng vo:**
     1. Chứng minh khôi phục đáp án thật (*Ground-Truth ATE & Qini*) trên **Hillstrom RCT** sau khi cố ý tiêm thiên lệch chọn mẫu.
     2. Kiểm tra điều kiện toán học *Overlap* & *Covariate Balance* (`SMD < 0.10`).
     3. Chạy 3 kiểm định phản chứng **DoWhy** (*Placebo Treatment*, *Random Common Cause*, *Data Subset*) với ngưỡng chặt (`p_value > 0.05` + biên độ + cấm đảo dấu).
     4. Đánh giá hiệu quả trên dữ liệu quan sát Dunnhumby bằng **Out-of-Fold Cross-Fitted Doubly Robust Off-Policy Evaluation (DR-OPE)**.
4. **Tầng 4 — Tối ưu Ngân sách What-If & Kiểm toán Đạo đức (`optimizer.py`, `fairness.py`):**
   - **Liên kết Filter-Coupled & Mô phỏng 2 Kịch bản Cá nhân (`Potential Outcomes Inspector`):** Chọn Cụm Cửa hàng / Ngành hàng đang báo động từ Tab 1 → lọc đúng tập hộ gia đình tương ứng sang Tab 3 để tính ngân sách giải cứu tối ưu: $\max \sum_i (\hat{\tau}(x_i)\cdot m - c)\cdot a_i$ thỏa $\sum_i c\cdot a_i \le B$ (tự động dừng khi lợi nhuận biên âm — không lãng phí ngân sách), đồng thời cho phép bấm chọn từng khách hàng cụ thể ở 4 nhóm để kiểm chứng trực tiếp **Kịch bản 1 (Nếu gửi mã $\hat{Y}_i(1)$)** đối đầu **Kịch bản 2 (Giả định không gửi $\hat{Y}_i(0)$)**.
   - **Kiểm toán Công bằng (`Fairness Audit`):** Đánh giá *Disparate Impact Ratio* ($\ge 0.80$, quy tắc 4/5) trên phân tập có nhân khẩu học đầy đủ (~801 hộ), gắn nhãn `INSUFFICIENT_DATA` cho nhóm nhỏ (< 5 hộ) và công khai tỷ lệ thiếu dữ liệu (~68%).

---

## 4. Kiến trúc Công nghệ: Frontend, Backend, Database & ML Stack

Hệ thống được thiết kế theo mô hình **Decoupled Offline Analytics + Lightweight Interactive Serving** (tách hẳn lớp huấn luyện/ETL chạy offline khỏi lớp giao diện đọc cache) để vừa xử lý được gần 40 triệu bản ghi trên laptop phổ thông, vừa demo cực mượt và tiết kiệm chi phí vận hành cho SME.

### 4.1. Tổng hợp Công nghệ theo từng tầng

| Tầng hệ thống | Hiện dùng trong MVP Bán kết (đã triển khai) | Định hướng mở rộng cho Production SME (Mốc 2 / Thực tế) |
|---|---|---|
| **Frontend (Giao diện người dùng)** | **Streamlit `1.68.0`** + **Plotly `7.2.0`** (Web app 4 tab tương tác, đồ thị động, đồng bộ `st.session_state` giữa Tab 1 → Tab 3, triển khai 1-click lên Streamlit Community Cloud hoặc chạy local offline). | Có thể giữ Streamlit cho bản SME gọn nhẹ, hoặc nâng cấp sang **Next.js + Tailwind CSS + Plotly/ECharts** nếu thương mại hóa dạng SaaS đa khách hàng. |
| **Backend & API / Pipeline Orchestration** | **Python `3.12`** dạng gói module sạch (`src/causalshield/`) + CLI điều phối 1 lệnh (`scripts/run_pipeline.py`, `scripts/fetch_datasets.py`) + **Streamlit Server** thực thi tính toán What-If & Fairness thời gian thực trên bộ nhớ cache. | Tách dịch vụ **FastAPI** (REST API & Webhook nhận dữ liệu từ KiotViet/Sapo/Haravan/Zalo OA) + lịch chạy batch hằng tuần (**APScheduler / Airflow / Cron**) đóng gói trong **1 Docker container** (chạy tốt trên RAM 8–16 GB, không cần GPU). |
| **Database & Storage (Lưu trữ & OLAP)** | **Embedded Analytical Lakehouse:**<br>• **DuckDB `2.0.1`:** Cơ sở dữ liệu phân tích cột (OLAP) nhúng trực tiếp trong tiến trình Python, xử lý SQL out-of-core trên ~39,4 triệu dòng CSV mà không cần cài server DB riêng.<br>• **Apache Parquet (`PyArrow 26.0.1`, nén Snappy):** Lưu dữ liệu đã xử lý (`data/processed/`) và tầng **UI Cache tĩnh (`artifacts/ui_cache/`, giới hạn cứng `< 50 MB`)**.<br>• **JSON (`manifest.json`):** Lưu metadata, bộ chỉ số đánh giá và kiểm soát phiên bản cache. | **DuckDB + Object Storage (S3 / MinIO)** cho lưu trữ Parquet theo từng doanh nghiệp (multi-tenant), kết hợp **PostgreSQL** lưu cấu hình tài khoản/chiến dịch và nhật ký cảnh báo; mã hóa SĐT bằng **SHA-256** ngay cổng vào. |
| **Data Science & Causal ML Engine** | • **Dự báo & Giải thích:** `LightGBM 4.7.0`, `SHAP 0.54.1`, Split Conformal Prediction (`NumPy 2.4.6`, `SciPy 1.15.3`).<br>• **Suy luận Nhân quả & Uplift:** `DoWhy 0.14` (DAG, Back-door, 3 Refuters), `EconML 0.17.1` (`LinearDML`, `CausalForestDML`), `scikit-learn 1.9.1` (cross-fitted Propensity & Ridge).<br>• **Xử lý bảng:** `Pandas 3.1.2`. | Bổ sung phân tích **Promo Cannibalization** (tự ăn thịt sản phẩm cùng nhóm hàng), **Ablation Study** (X-Learner/DR-Learner), **Sensitivity Analysis** biến ẩn và **Fairness-Constrained Optimizer** (tối ưu ngân sách có ràng buộc công bằng trực tiếp). |
| **Testing & Quality Assurance** | **Pytest `9.2.0`** + `streamlit.testing.v1.AppTest` — **46/46 bài kiểm thử tự động pass** bao phủ toàn bộ 4 tầng (chống rò rỉ thời gian, Causal Discovery PC+GES, phân rã `ATE/ATT/ATC` & `treated_spend_pred`, cực trị positivity, zero-budget, nhóm thưa fairness, Clean Light UI và smoke test 5 tab USD/VNĐ). | Bổ sung GitHub Actions CI chạy `pytest` tự động trên mỗi lần push/PR và kiểm tra hồi quy chỉ số trên dữ liệu thật. |

### 4.2. Vì sao chọn **DuckDB + Parquet** thay vì MySQL / PostgreSQL truyền thống?
- MySQL/PostgreSQL là cơ sở dữ liệu giao dịch theo hàng (**OLTP**): nạp và `JOIN`/`GROUP BY` 36,8 triệu dòng `causal_data.csv` với 2,59 triệu giao dịch rất chậm, nặng ổ cứng và đòi hỏi cài đặt dịch vụ DB riêng.
- **DuckDB + Parquet** là kiến trúc phân tích theo cột (**OLAP**) chuẩn hiện đại của ngành Data Science: chạy **zero-setup** ngay trong Python, xử lý song song đa luồng, đọc/nén out-of-core ~39,4 triệu dòng thành file Parquet chỉ vài MB trong vài giây trên máy cá nhân, đồng thời đẩy chi phí cloud cho SME xuống cực thấp (~10–30 USD/tháng).

---

## 5. Cấu trúc thư mục Project chi tiết

```text
causalshield/
├── README.md                          # Tổng quan dự án và hướng dẫn cài đặt, chạy nhanh
├── pyproject.toml                     # Khai báo package causalshield (src layout) và cấu hình pytest
├── requirements.txt                   # Danh sách thư viện Python 3.12 (tương thích Streamlit Cloud)
├── .gitignore                         # Loại trừ .venv/, dữ liệu thô ~2GB và cache tạm khỏi Git
│
├── src/causalshield/                  # [BACKEND & DATA SCIENCE CORE]
│   ├── __init__.py                    # Khởi tạo package & phiên bản
│   ├── config.py                      # ProjectConfig: đường dẫn, chiến dịch mục tiêu, alpha, biên lãi/chi phí
│   ├── data_check.py                  # Kiểm tra schema 8 CSV Dunnhumby (all_varchar=true) & tải Hillstrom RCT
│   ├── etl.py                         # [Tầng 1] DuckDB out-of-core ETL -> weekly_panel & household_panel Parquet
│   ├── forecasting.py                 # [Tầng 2] LightGBM chuẩn hóa + Split Conformal Early-Warning + SHAP
│   ├── causal_discovery.py            # [Tầng 3.0] Khám phá nhân quả có ràng buộc thời gian (Time Asymmetry + PC + GES BIC)
│   ├── causal_core.py                 # [Tầng 3A] DoWhy DAG, Overlap/SMD, EconML DML/CausalForest, Refutation, OOF DR-OPE
│   ├── hillstrom_bench.py             # [Tầng 3B] Thực nghiệm khôi phục thiên lệch trên Hillstrom RCT (64K dòng)
│   ├── optimizer.py                   # [Tầng 4A] Bộ tối ưu ngân sách What-If (Filter-Coupled: Causal vs RFM/ML/Random)
│   ├── fairness.py                    # [Tầng 4B] Kiểm toán công bằng Disparate Impact (>= 0.80) trên nhóm có nhân khẩu học
│   ├── sme_adapter.py                 # Bộ chuyển đổi CSV POS/CRM (KiotViet/Sapo VNĐ), tách đối chứng tự nhiên & ẩn danh SHA-256
│   ├── ui_theme.py                    # Hệ thống thiết kế Clean Light Editorial (CSS, Montserrat/Be Vietnam Pro, Plotly theme)
│   └── cache_builder.py               # Điều phối pipeline end-to-end & đóng gói UI cache Parquet/JSON (< 50 MB)
│
├── scripts/                           # [CLI VẬN HÀNH OFFLINE]
│   ├── fetch_datasets.py              # Tự động tải Hillstrom RCT & xác minh 8 file CSV Dunnhumby
│   └── run_pipeline.py                # Chạy trọn bộ Tầng 1 -> 4 chỉ bằng 1 lệnh và xuất artifacts/ui_cache/
│
├── app/                               # [FRONTEND DASHBOARD]
│   └── streamlit_app.py               # Giao diện tương tác 4 tab đọc cache tức thì (0 live training)
│
├── tests/                             # [KIỂM THỬ TỰ ĐỘNG — 22/22 PASS]
│   ├── conftest.py                    # Dữ liệu fixture thu nhỏ đúng schema Dunnhumby 8 bảng & Hillstrom
│   ├── test_etl.py                    # Kiểm thử schema, all_varchar, chống rò rỉ ngày/tuần ra mắt chiến dịch
│   ├── test_forecasting.py            # Kiểm thử Conformal coverage, phát hiện sụt giảm 0-sales, SHAP chuẩn hóa
│   ├── test_causal_core.py            # Kiểm thử khử nhiễu, biến hạng mục Unknown, OOF DR-OPE, Refutation, Positivity
│   ├── test_hillstrom_bench.py        # Kiểm thử khôi phục ATE trên RCT bị làm nhiễu & tương thích thư viện
│   ├── test_optimizer_fairness.py     # Kiểm thử Filter-Coupling, dừng ở lãi âm/ngân sách 0, nhóm thưa INSUFFICIENT_DATA
│   ├── test_pipeline.py               # Kiểm thử tích hợp toàn tuyến từ CSV -> UI cache < 50 MB
│   └── test_app_smoke.py              # Smoke test AppTest cho 4 tab, fallback thiếu cache & nút nối Tab 1 -> Tab 3
│
├── docs/                              # [TÀI LIỆU DỰ THI & PHẢN BIỆN]
│   ├── project_overview.md            # Tài liệu mô tả tổng thể bài thi & kiến trúc công nghệ (tài liệu này)
│   ├── defense_guide.md               # Cẩm nang thuyết trình & 10 câu hỏi phản biện BGK
│   ├── specs/                         # Bản thiết kế kỹ thuật gốc đã qua Builder Check
│   └── plans/                         # Kế hoạch triển khai MVP từng bước theo chuẩn TDD
│
├── data/                              # (Gitignored — lưu cục bộ)
│   ├── raw/dunnhumby/                 # Chứa 8 file CSV gốc của Dunnhumby (~2 GB)
│   ├── raw/hillstrom.csv              # File CSV Hillstrom RCT (tự tải bởi fetch_datasets.py)
│   └── processed/                     # Bảng Parquet chuẩn hóa đầu ra của Tầng 1
│
└── artifacts/ui_cache/                # Cache gọn < 50 MB (Parquet + JSON + manifest.json) phục vụ Dashboard
```

---

## 6. Cách vận hành thực tế cho Doanh nghiệp SME & Lộ trình phát triển

### 3 mô hình vận hành cho SME Việt Nam (không cần Data Scientist)
1. **SME nhỏ / Dùng thử (Upload CSV):** Xuất 2 bảng tối thiểu (*Hóa đơn bán hàng* + *Lịch sử khuyến mãi*) từ KiotViet/Sapo/Haravan → kéo-thả lên web chọn mẫu ngành sẵn có → nhận cảnh báo sụt giảm & danh sách SĐT mã hóa nhóm `Persuadables` để gửi ưu đãi.
2. **Chuỗi SME 5–50 chi nhánh (Weekly Batch API):** Nối API/Webhook 1 lần với POS & Zalo OA → tối Chủ nhật hệ thống chạy tự động, sáng Thứ 2 gửi cảnh báo Conformal cho quản lý, trưa Thứ 2 Marketing kéo ngân sách trên Tab 3 xuất danh sách giải cứu.
3. **Doanh nghiệp vừa nhạy cảm dữ liệu (On-Premise Docker):** Chạy 1 Docker container nội bộ trên máy chủ 8–16 GB RAM (không cần GPU), dữ liệu không rời khỏi doanh nghiệp.

### Lộ trình hoàn thiện cho cuộc thi
- **Mốc 0 (22/12/2026 — Đã xong):** Chốt tên đề tài, thiết kế kỹ thuật, hồ sơ đăng ký và đẩy mã nguồn MVP lên GitHub.
- **Mốc 1 (22–25/12/2026 — Đã hoàn thành code & 22/22 test, sẵn sàng chạy dữ liệu thật):** Tải 8 file Dunnhumby vào `data/raw/dunnhumby/`, chạy `run_pipeline.py`, kiểm tra kết quả số liệu thực tế trên 4 tab Dashboard cho vòng Bán kết (25–31/12).
- **Mốc 2 (26/12/2026–07/01/2027 — Nâng cấp cho Chung kết 08/01/2027):** Bổ sung tính năng *SME CSV Upload & Column Mapper* demo trực tiếp trên sân khấu, mở rộng *Ablation Study*, phân tích *Promo Cannibalization* từ `causal_data`, *Fairness-Constrained Optimizer*, *Datasheet/Model Card* hoàn chỉnh và luyện phản biện BGK.
