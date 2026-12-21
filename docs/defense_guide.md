# Cẩm nang Thuyết trình & Phản biện BGK — CausalShield

Tài liệu này giúp bạn **làm chủ 100% kiến thức, công thức và cách trả lời câu hỏi xoáy của BGK (HCA, Mạng lưới AI, Doanh nghiệp, Giảng viên)** trong vòng Bán kết & Chung kết Bảng C (Khoa học Dữ liệu).

---

## 1. Thông điệp mở màn 30 giây (Elevator Pitch)

> *"CausalShield không thay thế phần mềm bán hàng như KiotViet hay Power BI, và cũng không hứa giải quyết 100% mọi biến động bên ngoài. Chúng em xây dựng **mảnh ghép trí tuệ nhân quả** giúp doanh nghiệp vừa và nhỏ (SME) thu hẹp khoảng cách công nghệ với các tập đoàn như Uber, Booking.com ngay trên dữ liệu bán hàng POS sẵn có — giải quyết đúng 2 nỗi đau: **cảnh báo sớm sụt giảm doanh số có bảo chứng xác suất** và **đầu tư ngân sách khuyến mãi đúng khách hàng sinh lời thật mà không cần chạy A/B testing tốn kém**."*

---

## 2. Giải thích siêu dễ hiểu 4 tầng kỹ thuật (để thuyết trình mượt)

### Tầng 1 — Tích hợp Big Data & Kỷ luật chống rò rỉ dữ liệu (`etl.py`)
- **Làm gì:** Nối 8 bảng dữ liệu bán lẻ công khai **Dunnhumby Complete Journey** (~2,59 triệu giao dịch + ~36,8 triệu dòng trưng bày/tờ rơi `causal_data` = **~39,4 triệu bản ghi**) bằng **DuckDB** (xử lý out-of-core trực tiếp trên máy cá nhân mà không tràn RAM).
- **3 điểm chặt chẽ nhất phải khoe với BGK:**
  1. **Chống rò rỉ thời gian:** Mọi đặc trưng gây nhiễu $Z$ (RFM, lịch sử dùng mã, trưng bày) chỉ tính ở `DAY < START_DAY` (trước khi chiến dịch bắt đầu).
  2. **Chuẩn Intent-to-Treat (ITT):** Biến can thiệp $T$ lấy từ `campaign_table` (*có được gửi chiến dịch hay không*), **tuyệt đối không lấy** `coupon_redempt` (*có dùng mã hay không*) vì ai đằng nào cũng đi siêu thị mới rút mã ra dùng → sai lệch tự chọn cực nặng.
  3. **Trung thực dữ liệu:** Giữ nguyên mã **Cụm Cửa hàng (`STORE_CLUSTER`)** và **chu kỳ tuần (`WEEK_NO % 52`)** của dữ liệu thay vì bịa đặt tỉnh thành/ngày lễ; công khai tỷ lệ thiếu ~68% ở bảng nhân khẩu học (`hh_demographic`).

### Tầng 2 — Cảnh báo sớm Sụt giảm có Bảo chứng (`forecasting.py`)
- **Vấn đề của BI thường:** Đặt ngưỡng cứng *"giảm 20% thì báo động"* → sản phẩm biến động mạnh bị báo động giả liên tục, sản phẩm ổn định giảm 15% đã nguy hiểm nhưng lại im lặng.
- **Giải pháp:** Dự báo bằng **LightGBM** (vượt trội Seasonal Naive theo WAPE/sMAPE) + **Split Conformal Prediction** (chia tập theo thời gian: Train → Calibration → Test) để vẽ dải tin cậy có bảo chứng toán học: xác suất điểm bình thường rơi vào dải là $1 - \alpha$ (mặc định 90%). Khi doanh số thực rơi thủng cận dưới → bật cảnh báo sớm kèm **SHAP** chỉ ra yếu tố nào đang kéo giảm.

### Tầng 3 — 3 Món quà Suy luận Nhân quả & Uplift (`causal_core.py`, `hillstrom_bench.py`)
- **Món quà 1 — Toán tử `do(T)` & Back-door DAG (`DoWhy`):** Biểu diễn nguyên nhân – kết quả bằng đồ thị DAG, cắt mũi tên từ yếu tố gây nhiễu $Z$ vào chiến dịch $T$ để trả lời câu hỏi can thiệp $P(Y \mid \text{do}(T))$ thay vì xác suất quan sát bị nhiễu $P(Y \mid T)$.
- **Món quà 2 — Khử nhiễu đa chiều (`Deconfounding`):** Dùng Propensity Score (`IPW`) + **Double Machine Learning (`DML`)** cân bằng hàng chục biến gây nhiễu cùng lúc (kiểm tra bằng **Covariate Balance SMD < 0.10** và cắt tỉa vùng thiếu đối chứng **Overlap/Positivity**).
- **Món quà 3 — Từ `ATE` lên `CATE / Uplift` (`EconML` — `LinearDML` & `CausalForestDML`):** Ước lượng hiệu quả tăng thêm cho **từng hộ gia đình** $\tau(x)$ và phân thành 4 nhóm:
  - **Persuadables ($\tau(x) > 0$ rõ rệt):** Chỉ mua thêm *nhờ* khuyến mãi → **Đầu tư mạnh!**
  - **Sure Things ($\tau(x) \approx 0$, mua nền cao):** Không giảm giá vẫn mua → **Không tặng mã để tiết kiệm tiền!**
  - **Lost Causes ($\tau(x) \approx 0$, mua nền thấp):** Tặng mã cũng không mua → **Không lãng phí!**
  - **Sleeping Dogs ($\tau(x) < 0$):** Càng gửi tin/ưu đãi càng khó chịu hoặc mua ít đi → **Tuyệt đối tránh!**

### Tầng 4 — Liên kết Giải cứu (Filter-Coupled), What-If & Đạo đức Dữ liệu (`optimizer.py`, `fairness.py`)
- **Liên kết mượt Tab 1 → Tab 3:** Khi Tab 1 báo động Cụm Cửa hàng / Ngành hàng đang tụt doanh số, sang Tab 3 lọc đúng các hộ gia đình của cụm/ngành hàng đó → kéo thanh ngân sách để chọn đúng những hộ có lợi nhuận biên ròng dương ($\hat{\tau}(x_i) \cdot m - c > 0$) và so sánh thẳng tiền lãi với **BI/RFM** và **Predictive ML**.
- **Đạo đức Dữ liệu (`Fairness Audit`):** Dùng quy tắc 4/5 (*Disparate Impact Ratio* $\ge 0.80$) kiểm tra tỷ lệ nhận ưu đãi giữa các nhóm tuổi/thu nhập trên phân tập ~801 hộ có nhân khẩu học đầy đủ.

---

## 3. Top 10 Câu hỏi Xoáy của BGK & Cách Trả lời Đanh thép

1. **"Không chạy A/B test thì làm sao các em chắc chắn kết quả nhân quả này đúng?"**
   - *Trả lời:* Thưa thầy/cô, về mặt khoa học không mô hình quan sát nào đảm bảo 100%, nên nhóm em thiết kế **kiểm chứng 4 tầng**: (1) Cố ý làm nhiễu bộ dữ liệu A/B thật **Hillstrom RCT** rồi chứng minh mô hình khôi phục sát đáp án thật hơn hẳn ML thường; (2) Kiểm tra cân bằng biến gây nhiễu **SMD < 0.1** và **Overlap**; (3) Chạy 3 kiểm định phản chứng **DoWhy** (*Placebo Treatment* kéo hiệu ứng về 0, *Random Common Cause*, *Data Subset*); và (4) Dùng **Doubly Robust Off-Policy Evaluation** để không đánh giá vòng vo trên Dunnhumby.
2. **"Tại sao doanh nghiệp không dùng luôn Power BI hay KiotViet cho nhanh?"**
   - *Trả lời:* Power BI và KiotViet rất mạnh ở việc *báo cáo quá khứ*, nhưng chúng xếp hạng khách theo **RFM / doanh số cao nhất** — vô tình tặng mã cho nhóm *Sure Things* (vốn đằng nào cũng mua). CausalShield **cắm lên trên dữ liệu của KiotViet/POS** để bổ sung đúng tầng quyết định nhân quả mà BI chưa có.
3. **"Tại sao dùng `campaign_table` mà không dùng `coupon_redempt` làm biến chiến dịch?"**
   - *Trả lời:* Vì trong thực tế doanh nghiệp chỉ kiểm soát được việc *gửi hay không gửi* (**Intent-to-Treat**). Nếu dùng `coupon_redempt` (khách đã dùng mã) thì chỉ những người vốn đã có ý định ra siêu thị mới dùng → gây thiên lệch tự chọn rất lớn.
4. **"Bảng nhân khẩu học Dunnhumby thiếu tới 68% dữ liệu, kiểm toán công bằng vậy có đáng tin không?"**
   - *Trả lời:* Chính vì nhận ra thực tế này nên nhóm **không bỏ 68% hộ thiếu dữ liệu** khi chạy CATE (gán nhãn `Unknown` để giữ cỡ mẫu), đồng thời **chỉ chạy Fairness Audit trên đúng ~801 hộ có nhân khẩu học**, gắn nhãn `INSUFFICIENT_DATA` cho nhóm < 5 hộ và **công bố minh bạch giới hạn chọn mẫu ngay trên Tab 4 & Model Card**.
5. **"Nếu ngoài bảng dữ liệu còn biến ẩn như đối thủ bên cạnh giảm giá 50% thì sao?"**
   - *Trả lời:* Đó là giới hạn bản chất của mọi suy luận nhân quả trên dữ liệu nội bộ (nhóm ghi thẳng trong Model Card). Trong thực tế triển khai cho SME, nhóm bổ sung kiểm định độ nhạy biến ẩn (*Sensitivity Analysis*) và gợi ý doanh nghiệp cập nhật thêm biến ngoại sinh vào DAG theo đặc thù ngành (như thời tiết cho F&B).
6. **"Tầng 2 dự báo theo Cửa hàng × Ngành hàng, Tầng 3 làm theo Hộ gia đình — hai tầng có rời rạc nhau không?"**
   - *Trả lời:* Không ạ, hai tầng liên kết theo kiến trúc **Filter-Coupled**: Tầng 2 đóng vai trò *radar* phát hiện sớm cụm cửa hàng/ngành hàng đang sụt giảm, rồi lọc sang tập hộ gia đình hoạt động tại chính cụm/ngành hàng đó để Tầng 3–4 tính toán chiến dịch giải cứu tối ưu ngân sách.
7. **"Tại sao dùng DuckDB thay vì Pandas bình thường?"**
   - *Trả lời:* Riêng bảng `causal_data.csv` có khoảng **36,8 triệu dòng** (~2 GB chưa nén). Dùng Pandas đọc thẳng dễ tràn RAM máy cá nhân, còn **DuckDB** tổng hợp out-of-core chỉ trong vài giây và xuất ra file Parquet gọn nhẹ (< 50 MB) cho toàn bộ pipeline.
8. **"Mô hình có chạy nhanh khi demo hay triển khai thật không?"**
   - *Trả lời:* Toàn bộ phần huấn luyện chạy offline 1 lệnh (`run_pipeline.py`) và xuất cache Parquet/JSON gọn dưới 50 MB; Dashboard Streamlit chỉ đọc cache và chạy thuật toán tối ưu ngân sách theo thời gian thực trong vài chục mili-giây nên không bao giờ bị treo khi thuyết trình hay chạy trên cloud 1 GB RAM.
9. **"Ngoài bán lẻ siêu thị, doanh nghiệp Việt Nam nào áp dụng được ngay?"**
   - *Trả lời:* Chuỗi siêu thị mini/nhà thuốc có tích điểm SĐT, chuỗi F&B (cà phê/trà sữa dùng iPOS/KiotViet), shop D2C/TMĐT gửi tin remarketing Zalo ZNS/Email, và dịch vụ định kỳ (Gym, Spa, trung tâm ngoại ngữ) — chỉ cần 4 bảng cơ bản là Hóa đơn, Sản phẩm, Chi nhánh và Lịch sử gửi ưu đãi.
10. **"Hướng phát triển tiếp theo cho vòng Chung kết / thực tế là gì?"**
    - *Trả lời:* Mở rộng phân tích *Promo Cannibalization* (tự ăn thịt sản phẩm cùng nhóm hàng từ bảng `causal_data`), tích hợp *Fairness-Constrained Optimizer* (ràng buộc công bằng ngay trong bài toán tối ưu ngân sách), và đóng gói API chuẩn hóa kết nối trực tiếp với webhook của KiotViet/Sapo/Haravan.
