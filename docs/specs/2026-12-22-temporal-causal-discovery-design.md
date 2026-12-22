# Đặc tả Thiết kế: Mô-đun Khám phá Nhân quả có Ràng buộc Thời gian (Temporal-Constrained Causal Discovery)

**Ngày:** 2026-12-22  
**Phạm vi:** Lõi thuật toán `src/causalshield/causal_discovery.py` + Tích hợp Tab 2 (`app/streamlit_app.py`, `cache_builder.py`, `sme_adapter.py`) + Cập nhật bộ tài liệu dự thi (`project_overview.md`, `defense_guide.md`, `CausalShield-MoTaDeTai.docx`)  
**Trạng thái:** Chờ người dùng phê duyệt trước khi lập kế hoạch triển khai (`writing-plans`)

---

## 1. Mục tiêu Khoa học & Giá trị cho Bài dự thi Bảng C
Giải quyết bài toán ngược (**Inverse Problem — Causal Discovery**) ngay trước bước suy luận tác động (**Forward Intervention — Causal Inference**) để trả lời đanh thép câu hỏi phản biện học thuật: *"Đồ thị nhân quả DAG được xác lập từ dữ liệu như thế nào, biến nào mới thực sự là yếu tố gây nhiễu (Confounder), và vì sao không dùng mù quáng thuật toán tuyến tính như LiNGAM?"*

Hệ thống hoạt động đồng nhất trên **cả 2 nguồn dữ liệu** (chạy `< 0.2 giây`, không cần cài thêm thư viện ngoài):
1. **Benchmark Quốc tế (`Dunnhumby` — 2.500 hộ gia đình, USD `$`)**
2. **Dữ liệu Doanh nghiệp SME tự tải lên (`CSV KiotViet/Sapo` — VNĐ `đ`)**

---

## 2. Thiết kế Thuật toán Kết hợp 3 Mẹo Khám phá Nhân quả (`causal_discovery.py`)

### 2.1 Khai thác Bất đối xứng Thời gian (Mẹo 3 — Time Asymmetry: *"Causes precede effects"*)
Phân hoạch toàn bộ biến thành **3 tầng thời gian bất khả xâm phạm**:
* **Tầng 1 — Quá khứ tiền chiến dịch ($Z$, $t < t_0$):** `pre_recency_days`, `pre_frequency`, `pre_monetary`, `pre_avg_basket`, `pre_prior_campaigns`, `pre_coupon_redemptions`, `pre_display_exposure`, `pre_mailer_exposure`, cùng các biến bối cảnh chi nhánh/nhân khẩu học.
* **Tầng 2 — Can thiệp khuyến mãi ($T$, $t = t_0$):** `treated` (biến nhị phân $0/1$ theo chuẩn Intent-to-Treat).
* **Tầng 3 — Kết quả sau chiến dịch ($Y$, $t > t_0$):** `outcome_sales` (chi tiêu 1 tháng sau mở chiến dịch).
* **Ràng buộc cứng:** Cấm tuyệt đối mọi cạnh đi ngược chiều thời gian ($Y \to T$, $Y \to Z$, $T \to Z$).

### 2.2 Xử lý Đặc thù Dữ liệu Bán lẻ & Lý do Bác bỏ LiNGAM Tuyến tính
* Trong dữ liệu POS bán lẻ, $T$ (`treated`) là **biến nhị phân Bernoulli ($0/1$)**, còn chi tiêu (`pre_monetary`, `outcome_sales`) là **phân phối lệch phải nặng có điểm 0 (zero-inflated heavy-tailed)**.
* Thuật toán **LiNGAM** đòi hỏi hệ phương trình cấu trúc tuyến tính với nhiễu cộng liên tục phi-Gauss; khi áp lên biến nhị phân và chi tiêu lệch phải sẽ vi phạm giả định mô hình và thường đảo ngược mũi tên nhân quả (`outcome_sales` $\to$ `treated`).
* **Giải pháp của CausalShield:** Chuẩn hóa thứ bậc / `log1p` cho các biến tiền tệ lệch phải khi kiểm định cấu trúc, kết hợp **Kiểm định Độc lập có Điều kiện (PC)** và **Tìm kiếm Tham lam theo điểm BIC có khóa tầng thời gian (Constrained GES)**.

### 2.3 Kiểm định Độc lập có Điều kiện (Mẹo 1 — PC Skeleton Pruning)
* Sử dụng tương quan riêng phần (Partial Correlation trên biến đã ổn định phương sai) kết hợp phép biến đổi **Fisher's $z$** ($p < \alpha = 0.05$) qua các tập điều kiện kích thước $|S| \in \{0, 1, 2\}$ và tập cha tiền nghiệm để:
  * Cắt bỏ các cạnh giả giữa các biến trong nội bộ Tầng 1 ($Z_i \leftrightarrow Z_j$) và định hướng cấu trúc va chạm (*colliders* $i \to k \leftarrow j$) cùng thứ tự sinh dữ liệu tự nhiên (Nhân khẩu học/Chi nhánh $\to$ Tần suất/Độ mới/Lịch sử KM $\to$ Tổng chi tiêu `pre_monetary`).
  * Kiểm định độc lập có điều kiện $Z_i \perp T \mid Z_{-i}$ và $Z_i \perp Y \mid (T, Z_{-i})$.

### 2.4 Tìm kiếm Tham lam trên Không gian DAG theo Điểm BIC (Mẹo 2 — GES + Nguyên lý Dao cạo Occam)
* Thực hiện tìm kiếm tham lam 2 pha (**Forward Addition** & **Backward Pruning**) tối thiểu hóa tiêu chuẩn thông tin **BIC** (Logistic BIC cho nút nhị phân $T$, Gaussian/Ridge BIC cho nút liên tục $Y$ và $Z$):
  $$\text{BIC} = -2 \ln \hat{L} + k \ln n$$
* Chỉ giữ lại những cạnh thực sự làm giảm BIC ($\Delta\text{BIC} < 0$) và đảm bảo đồ thị không có chu trình (acyclic DAG).

---

## 3. Phân loại Vai trò Nhân quả & Kiểm chứng Độ Nhạy (Sensitivity Check)

Mỗi biến tiền chiến dịch $Z_i$ được thuật toán tự động gán vào **1 trong 4 vai trò khoa học**:
1. **Biến gây nhiễu thật (`True Confounder`: $Z_i \to T$ và $Z_i \to Y$):** Bắt buộc phải đưa vào mô hình khử nhiễu Back-door.
2. **Yếu tố dẫn dắt doanh số (`Outcome Driver`: chỉ $Z_i \to Y$):** Không gây thiên lệch chọn mẫu nhưng giúp giảm phương sai ước lượng CATE.
3. **Biến chỉ tác động gửi mã (`Selection / Instrument-like`: chỉ $Z_i \to T$):** Không tác động trực tiếp tới $Y$; lược bỏ giúp tránh khuếch đại phương sai ($Z$-bias).
4. **Biến độc lập / Tác động gián tiếp (`Pruned / Indirect`):** Cạnh trực tiếp vào $(T, Y)$ bị cắt bởi kiểm định PC & tiêu chuẩn Occam BIC (chỉ tác động gián tiếp qua biến $Z$ khác).

**Kiểm chứng độ ổn định ATE:** Hệ thống tự động đối chiếu ước lượng tác động nhân quả `LinearDML` trên **tập biến tinh gọn do Causal Discovery khám phá** so với **tập Back-door bảo thủ đầy đủ**, chứng minh kết quả khử nhiễu hoàn toàn nhất quán.

---

## 4. Tích hợp Giao diện Tab 2 (Tuân thủ Clean Light Editorial — 0 hộp `st.info`)
* Ngay phía trên khung Đồ thị DAG ở **Tab 2 (`Phòng thí nghiệm Nhân quả`)**, đặt thanh chọn gọn:
  * **`Khám phá từ dữ liệu (Temporal PC + GES BIC)`** *(Mặc định)* vs **`Đồ thị Back-door đầy đủ (Bảo thủ)`**
* Hiển thị 3 dải thẻ tóm tắt gọn (nền trắng viền mảnh) ngay trên đồ thị khi ở chế độ Khám phá:
  1. **Tỷ lệ tinh gọn cạnh (Occam BIC):** số cạnh thực sự có ý nghĩa được giữ lại (bao gồm cả cạnh nội tại $Z_i \to Z_j$).
  2. **Thủ phạm gây nhiễu chính (`True Confounders`):** liệt kê trực tiếp các biến vừa nối vào $T$ vừa nối vào $Y$.
  3. **Kiểm chứng nhất quán ATE:** so sánh ATE trên DAG Khám phá vs DAG Đầy đủ.
* Trên biểu đồ DAG: tô phân biệt rõ nút **True Confounder** (Xanh lục lam `#0F766E`), **Outcome Driver** (Xám than `#334155`) và **Biến bị cắt cạnh trực tiếp** (Xám nhạt `#CBD5E1`), kèm đường nối có hướng giữa các biến $Z_i \to Z_j$.
* Khung bấm mở gọn ngay dưới DAG: bảng chi tiết kết quả kiểm định từng biến ($p$-value với $T$, $p$-value với $Y$, $\Delta\text{BIC}$, Vai trò nhân quả) + ghi chú học thuật ngắn gọn giải thích 3 Mẹo (Time Asymmetry, PC, GES-BIC) và lý do không dùng LiNGAM trên dữ liệu nhị phân.

---

## 5. Cập nhật Tài liệu Dự thi
* Cập nhật [project_overview.md](file:///c:/Doanchuyennganh/test/causalshield/docs/project_overview.md) và [defense_guide.md](file:///c:/Doanchuyennganh/test/causalshield/docs/defense_guide.md) (bổ sung mục giải thích Causal Discovery 3 Mẹo & Câu hỏi phản biện số 11 về PC/GES/Time Asymmetry vs LiNGAM).
* Cập nhật tài liệu nộp thi Word (`CausalShield-MoTaDeTai.docx`) bổ sung tầng Khám phá Nhân quả có Ràng buộc Thời gian.
