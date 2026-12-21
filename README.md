# CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME

> *CausalShield: Accessible Causal Intelligence for SME Promotion Optimization and Sales Early-Warning*  
> Dự thi **IT Got Talent — Bảng C: Khoa học Dữ liệu (Data Science)**

## Định vị cốt lõi

**CausalShield** không thay thế phần mềm bán hàng (POS/CRM) hay hứa giải quyết 100% mọi biến động bên ngoài — mà là **mảnh ghép trí tuệ nhân quả (*Causal Intelligence Layer*)** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn lớn (như Uber, Booking.com, Wayfair) ngay trên dữ liệu bán hàng POS sẵn có:
- **Không cần tốn chi phí chạy A/B Testing quy mô lớn** để biết khuyến mãi có thật sự sinh lời hay đang đốt tiền vào nhóm khách *vốn tự mua (Sure Things)*.
- **Cảnh báo sớm sụt giảm doanh số có bảo chứng xác suất (Conformal Early-Warning)** thay cho ngưỡng cứng nhiều báo động giả.
- **Tích hợp kiểm chứng khoa học 4 tầng & Kiểm toán Đạo đức Dữ liệu (Fairness Audit)** trên 100% dữ liệu công khai, ẩn danh (không PII).

## Kiến trúc 4 tầng

1. **Tầng 1 — Tích hợp Big Data out-of-core (`src/causalshield/etl.py`):** Nối 8 bảng *Dunnhumby Complete Journey* (~2,59 triệu giao dịch + ~36,8 triệu dòng `causal_data` = ~39,4 triệu bản ghi) bằng **DuckDB**; cắt chặt cửa sổ tiền can thiệp (`DAY < START_DAY`) chống rò rỉ dữ liệu; sử dụng biến can thiệp **Intent-to-Treat** (`campaign_table`), kiểm soát chồng lấn chiến dịch và xử lý minh bạch 68% thiếu nhân khẩu học bằng nhãn `"Unknown"`.
2. **Tầng 2 — Dự báo & Cảnh báo sớm Conformal + SHAP (`src/causalshield/forecasting.py`):** Dự báo doanh số theo `Tuần × Cụm Cửa hàng × Ngành hàng` bằng LightGBM (so sánh Seasonal Naive), xây dựng khoảng tin cậy *Split Conformal Prediction* kiểm soát xác suất sai lầm $\alpha$, phát hiện sớm sụt giảm kèm SHAP giải thích nguyên nhân gốc.
3. **Tầng 3 — Lõi Suy luận Nhân quả & Uplift (`src/causalshield/causal_core.py`, `src/causalshield/hillstrom_bench.py`):**
   - Áp dụng trọn vẹn **3 món quà của Suy luận Nhân quả**: Toán tử `do(T)` & `Back-door DAG` (`DoWhy`), Khử yếu tố gây nhiễu đa chiều (`IPW` / `Double Machine Learning` kèm kiểm tra *Overlap* & *Covariate Balance SMD < 0.1*), và Ước lượng tác động cá thể hóa `CATE/Uplift` (`LinearDML`, `CausalForestDML` qua `EconML`) phân loại 4 nhóm (*Persuadables, Sure Things, Lost Causes, Sleeping Dogs*).
   - Kiểm định phản chứng 3 phép thử (*Placebo Treatment*, *Random Common Cause*, *Data Subset*), đánh giá *Doubly Robust Off-Policy Evaluation* và **kiểm chứng khôi phục đáp án thật trên bộ dữ liệu A/B chuẩn Hillstrom RCT (64.000 dòng)**.
4. **Tầng 4 — Tối ưu Ngân sách What-If (Filter-Coupled), Fairness Audit & Dashboard (`src/causalshield/optimizer.py`, `src/causalshield/fairness.py`, `app/streamlit_app.py`):** Lọc hộ gia đình từ cụm/ngành hàng bị cảnh báo ở Tầng 2 để tính ngân sách giải cứu tối ưu, so sánh trực tiếp với RFM / Predictive ML / Random, kiểm toán công bằng *Disparate Impact* ($\ge 0.80$) trên phân tập 801 hộ có nhân khẩu học đầy đủ và trực quan hóa trên **Streamlit Dashboard 4 tab** (đọc cache `< 50 MB`, chạy tức thì).

## Hướng dẫn cài đặt & chạy nhanh

```powershell
# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e .

# 2. Chạy bộ kiểm thử tự động (dùng dữ liệu mẫu chuẩn schema, không cần tải 2GB dữ liệu trước)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Tải Hillstrom RCT tự động và kiểm tra 8 file Dunnhumby CSV
.\.venv\Scripts\python.exe scripts/fetch_datasets.py

# 4. Chạy toàn bộ pipeline offline (tạo cache nhẹ trong artifacts/ui_cache/)
.\.venv\Scripts\python.exe scripts/run_pipeline.py

# 5. Khởi chạy Dashboard 4 tab
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

### Nguồn dữ liệu minh bạch (100% công khai, không PII)
- **Dunnhumby – "The Complete Journey":** Tải từ [Kaggle](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey) và đặt 8 file CSV vào `data/raw/dunnhumby/`.
- **Kevin Hillstrom – MineThatData E-Mail Analytics (RCT):** Tự động tải về `data/raw/hillstrom.csv` khi chạy `scripts/fetch_datasets.py`.

## Tài liệu kèm theo
- Thiết kế hệ thống: `docs/specs/2026-12-22-it-got-talent-causal-sales-design.md`
- Kế hoạch triển khai MVP: `docs/plans/2026-12-22-causalshield-mvp.md`
- Cẩm nang Thuyết trình & Phản biện BGK: `docs/defense_guide.md`
