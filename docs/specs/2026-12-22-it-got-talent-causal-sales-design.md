# Bản Thiết kế Đề tài Dự thi IT Got Talent — Bảng C (Khoa học Dữ liệu)

**Ngày tạo:** 2026-12-22  
**Trạng thái:** Đã qua rà soát kỹ thuật (Builder Check) — Chờ duyệt để lập kế hoạch triển khai  
**Tên dự án:** **CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME**  
**Tiếng Anh:** *CausalShield: Accessible Causal Intelligence for SME Promotion Optimization and Sales Early-Warning*  
**Định vị cốt lõi:** *CausalShield không thay thế phần mềm bán hàng hay hứa giải quyết 100% mọi biến động bên ngoài — mà là mảnh ghép trí tuệ nhân quả giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn lớn ngay trên dữ liệu POS sẵn có, tối ưu ngân sách khuyến mãi và cảnh báo sớm sụt giảm có kiểm chứng.*

---

## 1. Mục tiêu & Lý do chọn hướng đi (Intent & The Why)

- **Bối cảnh cuộc thi:** Tham dự **IT Got Talent — Bảng C: Khoa học Dữ liệu / Data Science**, với Ban Giám khảo gồm giảng viên học thuật, Hiệp hội Tin học TP.HCM (HCA), Mạng lưới AI và các Doanh nghiệp tuyển dụng; định hướng bồi dưỡng thí sinh thi tiếp cấp Thành phố / Quốc gia.
- **Nỗi đau thực tế của doanh nghiệp:** Hành vi khách hàng thay đổi nhanh, thị trường cạnh tranh khốc liệt. Doanh nghiệp cần nắm sản phẩm bán chạy theo chu kỳ mùa vụ/cụm cửa hàng, phát hiện sớm sụt giảm doanh số trước khi quá muộn, đầu tư đúng nhóm khách hàng tiềm năng và đo đúng hiệu quả thật của chiến dịch marketing.
- **Khoảng trống thị trường chưa có lời giải trọn vẹn cho doanh nghiệp vừa & nhỏ (SME):**
  1. Công cụ BI truyền thống (Power BI, Sapo, KiotViet) chỉ **mô tả quá khứ** và báo động cảm tính (nhiều báo động giả).
  2. Các mô hình ML dự đoán thông thường (phân khúc RFM, dự đoán rời bỏ/chi tiêu) chỉ học **tương quan (correlation)** trên dữ liệu quan sát bị thiên lệch (doanh nghiệp thường tung khuyến mãi vào đỉnh chu kỳ mua sắm hoặc gửi mã cho khách quen) → dẫn đến **ảo giác hiệu quả chiến dịch** và đốt ngân sách vào nhóm khách *không giảm giá vẫn mua*.
  3. Các nền tảng Uplift/Causal của tập đoàn lớn đòi hỏi **chạy A/B testing ngẫu nhiên (RCT) quy mô lớn**, điều bất khả thi về chi phí và hạ tầng với đa số SME.
- **Giải pháp cốt lõi:** Xây dựng khung Khoa học Dữ liệu khép kín cho phép doanh nghiệp **phát hiện sớm sụt giảm doanh số có bảo chứng xác suất (Conformal Early-Warning)**, **khử yếu tố gây nhiễu từ dữ liệu quan sát bằng Suy luận Nhân quả (`do-calculus`, `Deconfounding`, `CATE/Uplift`) để đo tác động thật mà không cần A/B test**, và **mô phỏng tối ưu phân bổ ngân sách có kiểm toán đạo đức dữ liệu (Fairness Audit)**.

---

## 2. Mục tiêu, Phi mục tiêu & Điều cần tránh (Goals, Non-Goals, Anti-Goals)

### Goals (Mục tiêu bắt buộc đạt)
1. **Đăng ký đúng hạn (hết ngày 22/12/2026):** Hoàn thiện tên đề tài, tóm tắt bài toán, điểm mới, phương pháp luận và nguồn dữ liệu trung thực tuyệt đối để nộp BTC.
2. **Đạt chuẩn Bảng C và lọt Bán kết → Chung kết:** Thể hiện đầy đủ 4 trụ cột Data Science: *Tích hợp Big Data đa bảng (~39+ triệu bản ghi) → Dự báo & Phát hiện bất thường có bảo chứng → Suy luận nhân quả & Tối ưu hóa → Trực quan hóa & Đạo đức dữ liệu*.
3. **Bản chạy thực tế (Working MVP) trước vòng Bán kết (25–31/12):** Toàn bộ pipeline chạy tự động, tái lập được, có số liệu đối chứng không vòng vo với baseline (kèm kiểm chứng trên bộ A/B ground truth) và giao diện web demo tương tác tức thì (chạy mượt cả offline lẫn cloud).
4. **Nâng cấp chiều sâu & Làm chủ phản biện cho Chung kết (08/01/2027):** Đầy đủ Ablation Study, phân tích Promo Cannibalization, Sensitivity Analysis, Datasheet/Model Card và tài liệu giải thích từng công thức/biểu đồ dễ hiểu để người thi tự tin bảo vệ trước BGK dù mới làm quen Python/ML/Causal Inference.

### Non-Goals (Không làm để tránh dàn trải)
- Không xây dựng phần mềm quản lý bán hàng (POS/ERP/CRM) hay hệ thống gửi email/SMS tự động.
- Không tự cào (scrape) dữ liệu sàn TMĐT chứa thông tin cá nhân hoặc vi phạm điều khoản nền tảng.
- Không làm bài toán *đánh giá KPI từng nhân viên bán hàng cụ thể* (do không có dữ liệu nội bộ minh bạch; tập trung vào **hiệu quả chiến dịch/khuyến mãi và phân bổ ngân sách**).
- Không dùng LLM/Chatbot làm lõi dự án (giữ thuần chất Khoa học Dữ liệu để khớp tuyệt đối Bảng C).

### Anti-Goals (Những thất bại cần tránh dù code vẫn chạy)
- **Trông giống bài tập Power BI:** Chỉ vẽ biểu đồ doanh số + RFM mà không chứng minh được giá trị gia tăng của Suy luận Nhân quả và Conformal Prediction.
- **Tuyên bố sai sự thật về dữ liệu hoặc thị trường:** Không nói "chưa ai từng làm phân tích bán hàng", và **không bịa đặt "tỉnh thành địa lý" hay "ngày lễ lịch dương"** khi dữ liệu Dunnhumby chỉ có mã cửa hàng (`STORE_ID`) và tuần tương đối (`WEEK_NO`).
- **Đánh giá Qini/Uplift vòng vo trên dữ liệu nhiễu:** Không dùng Qini thông thường (vốn chỉ đúng trên dữ liệu RCT) để tự chấm điểm trên dữ liệu quan sát bị nhiễu Dunnhumby.
- **Rò rỉ dữ liệu thời gian (Data Leakage / Post-Treatment Bias):** Không dùng đặc trưng phát sinh *sau* thời điểm chiến dịch làm biến gây nhiễu $Z$ và không chia tập ngẫu nhiên cho dữ liệu chuỗi thời gian.
- **Demo bị treo/chậm khi thuyết trình:** Không train model trực tiếp khi bấm nút trên dashboard; tách hẳn bước huấn luyện offline và lớp cache nhẹ cho UI.

---

## 3. Ràng buộc (Constraints)

- **Tiến độ:**
  - Hết **22/12/2026**: Hạn chót đăng ký dự thi.
  - **25–31/12/2026**: Vòng Bán kết.
  - **08/01/2027**: Vòng Chung kết.
- **Bối cảnh thực hiện:** Chủ dự án rảnh thời gian và **trực tiếp đồng hành cùng agent để hoàn thiện toàn bộ sản phẩm**; vì chủ dự án **chưa quen với Python / LightGBM / Streamlit / `DoWhy` / `EconML`**, mọi mã nguồn phải được tổ chức cực kỳ gọn, có script chạy 1 lệnh, có chú thích rõ ràng và kèm tài liệu giải thích trực giác/công thức để phục vụ thuyết trình & phản biện.
- **Dữ liệu:** Chưa có dữ liệu doanh nghiệp nội bộ → sử dụng **100% dữ liệu mở công khai chuẩn nghiên cứu**, minh bạch nguồn, không PII, tái lập hoàn toàn.
- **Tài nguyên tính toán & triển khai:** Xử lý bảng lớn `causal_data` (~36,8 triệu dòng) **out-of-core bằng DuckDB** để chạy được trên máy cá nhân phổ thông; tách riêng lớp tính toán offline và lớp cache gọn (< 50 MB Parquet/JSON) giúp dashboard chạy mượt cả **offline trên laptop** lẫn **public URL trên Streamlit Community Cloud (giới hạn ~1 GB RAM)**.

---

## 4. Các phương án đã cân nhắc & Lý do chọn (Approaches)

| Phương án | Ý tưởng chính | Đánh đổi / Lý do loại hoặc chọn |
|---|---|---|
| **Dashboard BI tổng hợp (Đã loại)** | Làm 4 báo cáo bán hàng + RFM trên Superstore/Olist | Quá giống BI phổ thông (Power BI/Sapo), thiếu đóng góp thuật toán DS, rất dễ bị loại từ sơ loại. |
| **Khai phá TMĐT VN tự cào (Đã loại)** | Scrape sàn TMĐT VN + NLP đánh giá | Rủi ro pháp lý/đạo đức dữ liệu và tốn quá nhiều công làm sạch trước mốc 25/12. |
| **Phương án B — Zero-History & Drift Forecasting (Đã loại)** | Dự báo Cold-Start SKU + Online Concept Drift | Mạnh về dự báo nhưng yếu ở vế tối ưu đầu tư khách hàng & đo hiệu quả chiến dịch. |
| **Phương án A — CausalShield (ĐÃ CHỌN)** | **Conformal Early-Warning + Causal Inference (`do-calculus`, `Deconfounding`, `CATE/Uplift` không cần A/B test) + What-If Profit Optimizer + Fairness Audit** | Bao phủ đồng thời cảnh báo sụt giảm lẫn tối ưu đầu tư khách hàng & chiến dịch; khớp 7/8 nhánh và 5/5 tiêu chí Bảng C; khác biệt hoàn toàn với 12 đội Chung kết 2025; tích hợp tốt 3 món quà Causal Inference. |

---

## 5. Thiết kế kỹ thuật chi tiết & Các quyết định kiến trúc (Technical Design)

> **Ghi chú minh bạch:** Các mục đánh dấu `[Quyết định đề xuất]` là những quyết định kỹ thuật đã được chốt sau bước rà soát (Builder Check) để khắc phục các bẫy dữ liệu thực tế; bạn có thể điều chỉnh nếu muốn.

### 5.1. Chiến lược Dữ liệu Kép (Dual-Dataset Strategy — Minh bạch & Trung thực tuyệt đối)

1. **Bộ dữ liệu ứng dụng chính (Observational Retail Big Data):**
   - **Dunnhumby — "The Complete Journey"** (công khai trên Kaggle / nguồn học thuật):
     - Quy mô thực tế: **~2,59 triệu dòng giao dịch** (`transaction_data`) + **~36,8 triệu dòng trưng bày/tờ rơi khuyến mãi** (`causal_data`) → **tổng > 39 triệu bản ghi** (chứng minh rõ năng lực xử lý Big Data bằng DuckDB out-of-core), liên kết **8 bảng quan hệ** qua 102 tuần (`WEEK_NO` 1–102 / `DAY` 1–711), 2.500 hộ gia đình, 92.353 SKU, ~580 mã cửa hàng (`STORE_ID`).
     - **`[Quyết định đề xuất — Khắc phục giới hạn địa lý & ngày lễ]`:** Do Dunnhumby **không chứa tên tỉnh/khu vực địa lý** và **không chứa ngày lịch dương/ngày lễ thật**, toàn bộ hệ thống và hồ sơ đăng ký sẽ dùng ngôn ngữ trung thực 100% với dữ liệu: **"Cụm Cửa hàng / Top Cửa hàng (`STORE_ID` / Store Clusters)"** và **"Tính mùa vụ theo chu kỳ tuần (`WEEK_NO % 52`, đỉnh/đáy chu kỳ mua sắm) kết hợp tín hiệu trưng bày & tờ rơi (`causal_data`)"**. Tuyệt đối không gán ghép tỉnh thành hay ngày lễ giả tạo.
     - **`[Quyết định đề xuất — Xử lý 68% thiếu nhân khẩu học]`:** Bảng `hh_demographic` thực tế chỉ phủ **801 / 2.500 hộ gia đình (~32%, tập con không ngẫu nhiên)**. Do đó:
       - Tầng 3 (`CATE/Uplift`) và Tầng 4 (Bộ tối ưu ngân sách) chạy trên **toàn bộ 2.500 hộ gia đình** (mã hóa nhóm thiếu nhân khẩu học thành `"Unknown"` để bảo toàn cỡ mẫu cho `CausalForestDML` và kiểm tra tính dương *positivity*).
       - Mô-đun **Kiểm toán Công bằng (Fairness Audit)** đánh giá `Disparate Impact` theo nhóm tuổi/thu nhập **trên phân tập 801 hộ có nhân khẩu học đầy đủ**, đồng thời ghi nhận minh bạch tỷ lệ thiếu 68% và rủi ro chọn mẫu của `hh_demographic` trong **Datasheet & Model Card** (biến hạn chế dữ liệu thành điểm cộng lớn về *đạo đức & minh bạch dữ liệu*!).
2. **Bộ dữ liệu kiểm chứng toán học (Randomized A/B Ground-Truth Benchmark):**
   - **Kevin Hillstrom MineThatData E-Mail Analytics** (64.000 khách hàng với phân nhóm đối chứng ngẫu nhiên RCT sạch, 1 file CSV gọn nhẹ).
   - **`[Quyết định đề xuất — Đưa Hillstrom vào ngay Mốc 1 (Bán kết)]`:** Vì Hillstrom rất gọn (chạy mất < 1 phút) và đánh giá Qini thuần túy trên dữ liệu nhiễu Dunnhumby có thể bị BGK học thuật bắt lỗi "đánh giá vòng vo", ta kéo thực nghiệm **Hillstrom RCT + tạo thiên lệch chọn mẫu nhân tạo (Induced Selection Bias)** vào **ngay vòng Bán kết**. Cách làm: tạo tập dữ liệu nhiễu có chủ đích (ưu tiên gửi email cho khách chi tiêu cao) → chứng minh định lượng pipeline khử nhiễu nhân quả khôi phục được *Ground-Truth ATE/CATE* và *Qini/Profit* chính xác vượt trội so với Naive ML & RFM!

### 5.2. Kiến trúc 4 Tầng & Cơ chế Liên kết (Filter-Coupled Pipeline)

> **`[Quyết định đề xuất — Liên kết Tầng 2 & Tầng 3–4]`:** Tầng 2 vận hành ở đơn vị `Tuần × Cụm Cửa hàng × Ngành hàng`, còn Tầng 3–4 vận hành ở đơn vị `Hộ gia đình × Chiến dịch`. Để tránh bị chê "hai bài rời rạc" mà vẫn không bị thiếu cỡ mẫu, hai tầng liên kết theo cơ chế **Filter-Coupled**: Tầng 2 phát hiện sớm các **Cụm Cửa hàng / Ngành hàng đang có nguy cơ sụt giảm** → người dùng chọn cụm/ngành hàng báo động trên Dashboard → hệ thống tự lọc tập **Hộ gia đình đang mua sắm tại cụm/ngành hàng đó** để Tầng 3–4 ước lượng CATE và tính ngay **ngân sách giải cứu tối ưu** cho nhóm khách bị ảnh hưởng.

```text
[Dunnhumby 8 bảng (~39.4M dòng)]                [Hillstrom RCT (64K dòng)]
             │                                               │
             ▼                                               ▼
┌────────────────────────────────────┐        ┌─────────────────────────────────┐
│ TẦNG 1: ETL Big Data (DuckDB)      │        │ BENCHMARK KHỬ THIÊN LỆCH (RCT)  │
│ - Nối 8 bảng out-of-core -> Parquet│        │ - Cố ý gây selection bias       │
│ - Tách chặt Pre-treatment Z        │        │ - Chứng minh khôi phục đúng     │
│ - Tổng hợp Tuần × Cụm CH × Ngành   │        │   Ground-Truth ATE / Qini / ROI │
└─────────────────┬──────────────────┘        └────────────────┬────────────────┘
                  │                                            │
        ┌─────────┴──────────┐                                 │
        ▼                    ▼                                 │
┌────────────────────┐ ┌──────────────────────────────┐        │
│ TẦNG 2: Conformal  │ │ TẦNG 3: Causal & Uplift Core │        │
│ Early-Warning      │ │ - Causal DAG (Z->T,Z->Y,T->Y)│        │
│ - LightGBM dự báo  │ │ - Gift 1: DoWhy Back-door    │        │
│   theo chu kỳ tuần │ │ - Gift 2: Deconfounding      │        │
│   & Cụm CH × Ngành │ │   (IPW / Double ML) + Overlap│        │
│ - Split/Adaptive   │ │ - Gift 3: ATE -> CATE τ(x)   │        │
│   Conformal (α)    │ │   (LinearDML/CausalForestDML)│        │
│ - Cảnh báo sụt giảm│ │ - 4 nhóm: Persuadables / Sure│        │
│   + SHAP nguyên    │ │   / Lost / Sleeping Dogs     │        │
│   nhân gốc         │ │ - Refutation Suite (Placebo, │        │
└─────────┬──────────┘ │   Random Cause, Subset)      │        │
          │ Filter     └──────────────┬───────────────┘        │
          │ hộ gia đình               │                        │
          └──────────────┬────────────┴────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ TẦNG 4: Tối ưu Quyết định What-If, Trực quan hóa & Đạo đức Dữ liệu       │
│ - Budget-Constrained Profit Optimizer: max Σ (τ(x_i)*m_i - c_i)*a_i      │
│   (đánh giá bằng Doubly Robust Off-Policy Evaluation trên Dunnhumby)     │
│ - Interactive Streamlit Dashboard (đọc cache Parquet/JSON < 50MB)        │
│ - Fairness Audit (Disparate Impact trên 801 hộ có nhân khẩu học đầy đủ)  │
│ - Datasheet for Dataset, Model Card & Cẩm nang Phản biện BGK             │
└──────────────────────────────────────────────────────────────────────────┘
```

### 5.3. Ánh xạ "3 Món quà của Suy luận Nhân quả" vào Lõi Thuật toán

1. **Món quà 1 — Toán tử `do(T)` & Phép tính `do-calculus`:**
   - Khai báo rõ **Đồ thị nhân quả (Causal DAG)** bằng `DoWhy`:
     - Biến gây nhiễu tiền can thiệp $Z$: Chu kỳ tuần (`WEEK_NO % 52`), Cụm cửa hàng, Lịch sử mua hàng RFM trước `START_DAY` (tuyệt đối chống *post-treatment bias*), Lịch sử dùng coupon & lịch sử từng nhận chiến dịch trước đó (kiểm soát *overlapping campaigns*), Mức độ tiếp xúc trưng bày/tờ rơi (`causal_data`), Thuộc tính hộ gia đình (gồm nhãn `"Unknown"`).
     - Biến can thiệp $T$: **Intent-to-Treat (ITT)** từ `campaign_table` (hộ gia đình được phân bổ chiến dịch — ưu tiên chiến dịch `TypeA` có độ phủ lớn, tách biệt thời gian), **không dùng** `coupon_redempt` làm $T$ để tránh sai lệch tự chọn (*self-selection bias*).
     - Biến kết quả $Y$: Doanh số ròng / Tỷ lệ quay lại trong cửa sổ hậu can thiệp.
   - Áp dụng **Quy tắc 2 (`Back-door Adjustment`)** để chuyển bài toán can thiệp $P(Y \mid \text{do}(T))$ sang ước lượng trên dữ liệu quan sát mà không cần chạy A/B test.
2. **Món quà 2 — Khử yếu tố gây nhiễu (`Deconfounding`):**
   - Nâng cấp từ phân tầng thủ công 1 biến (như ví dụ `Age` trong lý thuyết) lên **khử nhiễu đa chiều tự động** bằng Propensity Score (`IPW`) và **Double Machine Learning (`DML`)**.
   - Bắt buộc kiểm tra **Overlap / Positivity** (vẽ phân bố $e(z) = P(T=1 \mid Z=z)$ và cắt tỉa vùng cực đoan) và **Covariate Balance (`SMD < 0.1`)** sau khử nhiễu để chứng minh hai nhóm Treated/Control cân bằng tương đương A/B test.
3. **Món quà 3 — Ước lượng Tác động Nhân quả (`ATE` → `CATE / Uplift`):**
   - Ước lượng tác động cá thể hóa $\tau(x) = \mathbb{E}[Y \mid \text{do}(T=1), X=x] - \mathbb{E}[Y \mid \text{do}(T=0), X=x]$ bằng `EconML` (`LinearDML`, `CausalForestDML`) và so sánh với `Naive`, `IPW`, `T-Learner`, `X-Learner`.
   - **Kiểm định phản chứng bắt buộc (Refutation Suite):**
     - *Placebo Treatment Refuter* (tráo ngẫu nhiên $T$ → tác động phải về gần 0).
     - *Random Common Cause Refuter* (thêm nhiễu chung ngẫu nhiên → kết quả không bị dao động mạnh).
     - *Data Subset Refuter* & *Sensitivity Analysis* (đánh giá mức chịu đựng trước biến ẩn chưa quan sát được).

### 5.4. Bộ Chỉ số Đánh giá Chặt chẽ (Không đánh giá vòng vo)

| Trụ cột | Chỉ số bắt buộc | Baseline đối chứng |
|---|---|---|
| **Dự báo & Cảnh báo sớm (Tầng 2)** | WAPE, sMAPE; **Empirical Coverage** vs. $(1-\alpha)$; **False Alarm Rate** & **Detection Lead Time** | Seasonal Naive, Moving Average, LightGBM không có Conformal |
| **Chứng minh Khử thiên lệch (Hillstrom RCT)** | **ATE Bias Recovery Error**, **Qini Coefficient**, **AUUC**, **Uplift@Top-20%/30%** trên ground-truth RCT | Naive ML bị nhiễm bias, RFM Targeting, Random Targeting |
| **Tác động Nhân quả & Kinh doanh (Dunnhumby)** | **Doubly Robust / IPW Off-Policy Qini & Net Incremental Profit**, **% Ngân sách tiết kiệm** khi loại *Sure Things* & *Sleeping Dogs* | Phân bổ theo RFM & Phân bổ theo Predictive Spend ML |
| **Đạo đức dữ liệu & Độ tin cậy** | **Disparate Impact Ratio** ($\ge 0.8$) trên phân tập 801 hộ có nhân khẩu học + báo cáo minh bạch 68% thiếu dữ liệu; **Refutation Pass Rate** | Tối ưu lợi nhuận thuần không kiểm toán công bằng |

---

## 6. Lộ trình Thực hiện Cùng nhau (Agent + Chủ dự án)

### Mốc 0 — Đăng ký dự thi (Hôm nay 22/12/2026)
- Duyệt bản thiết kế này và dùng **Bộ nội dung đăng ký chuẩn** đi kèm để nộp đơn đúng hạn hôm nay.

### Mốc 1 — Bản MVP Hoàn chỉnh cho Bán kết (22–25/12/2026)
- **Ngày 1 (22–23/12):** Dựng môi trường Python + tải Dunnhumby & Hillstrom; viết pipeline DuckDB ETL xử lý ~39,4M dòng thành Parquet chuẩn; chạy xong **Tầng 2 (LightGBM + Conformal Early-Warning + SHAP)**.
- **Ngày 2 (23–24/12):** Xây dựng **Tầng 3 (Causal DAG `DoWhy` + `EconML` LinearDML/CausalForestDML + 3 Refutation Tests + DR Off-Policy Evaluation)** trên Dunnhumby VÀ chạy **Benchmark Khử thiên lệch trên Hillstrom RCT**.
- **Ngày 3 (24–25/12):** Xây dựng **Tầng 4 (Filter-Coupled What-If Profit Optimizer + Fairness Audit 801 hộ)**, xuất cache gọn < 50 MB, dựng **Streamlit Dashboard 4 tab** chạy mượt cả offline lẫn cloud + kiểm thử toàn diện end-to-end.

### Mốc 2 — Nâng cấp Đạt giải cho Chung kết (26/12/2026–07/01/2027)
- Hoàn thiện **Ablation Study** đầy đủ (so sánh các Meta-Learner/DML, Sensitivity Analysis biến ẩn).
- Bổ sung phân tích **Promo Cannibalization** (hiệu ứng tự ăn thịt sản phẩm cùng Commodity từ bảng `causal_data`).
- Tích hợp **Fairness-Aware Budget Constraint** (ràng buộc công bằng có thể bật/tắt trên What-If Optimizer).
- Hoàn thiện **Datasheet for Dataset**, **Model Card**, báo cáo khoa học, slide thuyết trình và **Cẩm nang Phản biện 15 câu hỏi xoáy của BGK** để chủ dự án hoàn toàn làm chủ bài thi.

---

## 7. Phần để ngỏ cho giai đoạn Lập kế hoạch & Triển khai (Left to Builder)

- Cấu trúc thư mục mã nguồn chi tiết và file `requirements.txt` / môi trường `uv` hoặc `venv`.
- Tinh chỉnh cụ thể chiến dịch mục tiêu trong `campaign_desc`, tham số $\alpha$ của Conformal Prediction, và giả định biên lợi nhuận/chi phí coupon ($m_i, c_i$) trích dẫn từ thực tế ngành bán lẻ.
- Chọn giao diện deploy (Streamlit Community Cloud / Hugging Face Spaces / chạy local) tùy hình thức chấm cụ thể của BTC ở Bán kết và Chung kết.
- Co gọn hoặc mở rộng văn bản đăng ký theo đúng giới hạn ký tự trên form chính thức của BTC.
