# Tổng quan EDA và feature engineering của GloElecLoad

Đối chiếu ngày 2026-11-11. Tài liệu này mô tả paper và code tác giả; chưa phải kết quả EDA hay huấn luyện mới của đồ án.

**Quyết định tiếp theo của người dùng:** lấy nhãn theo code XGBoost, tức t+1 … t+24 tại anchor t=00:00. [Thiết kế N-BEATS và căn nhãn chung](02_NBEATS_THEO_NHAN_XGBOOST.md). Quyết định này thay thế mục tiêu nhãn 00:00–23:00 được nhắc trong phần đối chiếu ban đầu; giờ phát hành cần xác nhận riêng theo tính khả dụng của input.

**Paper:** Reza et al. (2026), *Descriptor: Global Electricity Markets Load Forecasting and Planning Dataset (GloElecLoad)*, IEEE Data Descriptions, 3, 344–353. DOI: https://doi.org/10.1109/IEEEDATA.2026.3686770.

**Toàn văn đã đọc:** https://www.researchgate.net/publication/404100320_Descriptor_Global_Electricity_Markets_Load_Forecasting_and_Planning_Dataset_GloElecLoad

**Code:** https://github.com/d3m-lab/Energy-Load-Data-Research

## 1. EDA trong paper nhằm mục đích gì?

Đây là paper giới thiệu và kiểm chứng chất lượng một bộ dữ liệu đa thị trường. EDA chủ yếu phục vụ hai việc: đánh giá độ đầy đủ của dữ liệu và mô tả sự khác nhau về phụ tải giữa thời gian, khu vực. Các ví dụ EDA nằm ở nhiều thị trường; phần benchmark mô hình dùng Đức.

| Phân tích | Vị trí trong paper | Nội dung cần hiểu |
|---|---|---|
| Quy mô và metadata | Table I; Figure 2 | Nguồn, khoảng thời gian, tần suất, đơn vị và số điểm theo thị trường |
| Thiếu dữ liệu | Table II; phần Validation and Quality | Số lượng và tỷ lệ thiếu; phân biệt độ đầy đủ với đặc điểm phụ tải |
| Thay đổi qua các năm | Figure 3, NYISO | Min, max, mean, standard deviation của phụ tải theo năm |
| Khác biệt theo mùa | Figure 4, NYISO; Figure 5, IESO | So sánh phụ tải trung bình theo mùa giữa các năm/thị trường |
| Phân phối theo khu vực | Figure 6, AEMO | Violin plot để so sánh mức tải và độ phân tán giữa các vùng |
| Chu kỳ trong ngày | Figure 7, một số nước châu Âu | Đường phụ tải trung bình theo giờ sau chuẩn hóa |

Không nên coi tất cả đồ thị trên là EDA riêng của Đức, hoặc coi paper đã chứng minh từng feature là tối ưu. Paper không trình bày một nghiên cứu loại từng feature để đo đóng góp riêng của toàn bộ 11 feature XGBoost.

## 2. Notebook EDA của tác giả có gì thêm?

Đã đọc `Data Visualization/Energy_Load_Data_Visualization.ipynb` (45 cell), gồm:

- Xử lý thông tin UTC offset và chuyển đổi timestamp trong các ví dụ.
- Vẽ chuỗi tải theo thời gian.
- Đếm ô NA và kiểm tra timestamp bị thiếu — đây là hai loại kiểm tra khác nhau.
- Các ví dụ violin/categorical plot theo tháng hoặc khu vực.
- Đường tải trung bình theo ngày, heatmap theo năm–tháng.

Tên notebook, tiêu đề cell và ví dụ dữ liệu không phải lúc nào cũng tương ứng một-một với các hình cuối trong paper; nhiều hình paper còn có script MATLAB riêng. Vì vậy, cần phân biệt **nội dung xuất bản** với **các ví dụ bổ sung trong repository**.

## 3. Chuẩn bị dữ liệu khác với tạo feature

Trong notebook dự báo 24 giờ, pipeline ghép file theo năm, sắp timestamp, bỏ phần đuôi chỉ còn thiếu, đưa dữ liệu về lưới hourly và xử lý khoảng trống, rồi chia train/validation/test 80/10/10 theo thứ tự thời gian.

Đức có dữ liệu nguồn 15 phút. Với phụ tải đo bằng MW, hourly mean biểu diễn công suất trung bình giờ; không cộng bốn giá trị MW rồi gọi kết quả là công suất giờ. Khi triển khai vẫn phải kiểm tra đơn vị, timestamp, múi giờ và các khoảng thiếu trên đúng file tải về.

Paper mô tả chuẩn hóa Min–Max với tham số chỉ học từ train. Code RNN thực hiện scaler cho train rồi transform chuỗi; hàm XGBoost được đọc xây feature trực tiếp từ phụ tải, không tự gọi scaler. Không nên mặc định hai nhánh có cùng bước chuẩn hóa chỉ vì phần mô tả chung dùng cùng thuật ngữ pipeline.

## 4. XGBoost dùng chính xác những feature nào?

Đã đối chiếu các hàm `make_time_features`, `add_lags`, `build_supervised_frames_dayahead` trong:

`ML Codes for Forecasting/24 hour prediction/Load_dataset_preparation_Pipelines_2nd_version(24_Hour).ipynb`

Đặt **t là timestamp mốc dự báo trong code tác giả** và y[t] là phụ tải giờ t. Các lag dưới đây tính từ t, không tính riêng từ từng giờ cần dự báo. Cột lý do là diễn giải ý nghĩa của feature; không phải một kết luận nhân quả hoặc kết quả ablation của paper.

| STT | Feature trong code | Định nghĩa | Ý nghĩa khi dự báo |
|---:|---|---|---|
| 1 | `lag_1` | y[t−1] | Mức phụ tải gần mốc dự báo |
| 2 | `lag_24` | y[t−24] | Tham chiếu cùng giờ một ngày trước |
| 3 | `lag_48` | y[t−48] | Tham chiếu cùng giờ hai ngày trước |
| 4 | `lag_168` | y[t−168] | Tham chiếu cùng giờ một tuần trước |
| 5 | `lag_336` | y[t−336] | Tham chiếu cùng giờ hai tuần trước |
| 6 | `roll_24_mean` | Trung bình y[t−24] … y[t−1] | Mức tải nền gần đây |
| 7 | `roll_168_mean` | Trung bình y[t−168] … y[t−1] | Mức tải nền dài hơn, ít phụ thuộc riêng một ngày |
| 8 | `hour` | Giờ của t | Biến lịch; bằng 0 ở mọi mẫu của nhánh chỉ lấy mốc nửa đêm |
| 9 | `dow` | Thứ của t; Monday=0 … Sunday=6 | Ngữ cảnh theo ngày trong tuần |
| 10 | `month` | Tháng của t; 1 … 12 | Ngữ cảnh theo tháng/mùa |
| 11 | `weekofyear` | Tuần ISO của t | Vị trí trong chu kỳ năm |

Tổng cộng **5 lag + 2 rolling mean + 4 biến lịch = 11 feature**.

Hai rolling mean dùng `shift(1).rolling(window, min_periods=1).mean()`, nên kết thúc tại t−1. `min_periods=1` cho phép cửa sổ chưa đủ điểm; sau đó code bỏ mẫu nếu bất kỳ feature nào còn NA. Lag 336 khiến cần ít nhất hai tuần quá khứ cho một mẫu hoàn chỉnh trong chuỗi đều.

Các biến lịch được dùng dạng số nguyên trong các hàm này, không có sin/cos, one-hot hay cột ngày lễ. Không có biến thời tiết trong 11 feature này. Cột `hour` là hằng số ở nhánh day-ahead đã đọc, nên không giúp phân biệt mẫu; 11 cột không đồng nghĩa 11 nguồn thông tin biến thiên độc lập.

## 5. Input và output khác nhau giữa XGBoost và RNN

**XGBoost:** một vector 11 feature tại t được đưa vào `MultiOutputRegressor`. Wrapper huấn luyện 24 estimator độc lập, mỗi estimator dự báo một vị trí đầu ra. Không phải một lần dự báo một số rồi tự lặp để tạo cả ngày; đầu ra của giờ trước không được đưa ngược vào làm lag cho giờ sau trong hàm này.

**RNN:** nhận chuỗi 168 giá trị phụ tải trước mốc t, có shape (168, 1), rồi tạo vector 24 đầu ra. Vì vậy, không được mô tả input XGBoost là nguyên chuỗi 168 lag giống input RNN.

## 6. EDA liên quan đến các feature như thế nào?

- Đường phụ tải theo giờ là cơ sở trực quan để xem xét chu kỳ ngày và lag 24/48.
- Khác biệt theo mùa gợi ý xem xét month/weekofyear.
- Các lag tuần và rolling mean là những lựa chọn có ý nghĩa theo nghiệp vụ chuỗi thời gian; cần xác minh thêm trên tập train Đức bằng đồ thị tuần, tương quan trễ và thống kê cửa sổ.
- Không thể suy từ một violin plot của Australia hoặc thống kê NYISO rằng một lag cụ thể chắc chắn hữu ích cho Đức.

Đây là cách **diễn giải và kiểm chứng khi áp dụng**. Paper không đưa ra ánh xạ đã kiểm định riêng cho từng feature theo đúng các gạch đầu dòng này. Chưa chạy EDA mới, chọn feature hay ablation cho đồ án.

## 7. Những điểm cần sửa trước khi dùng làm thí nghiệm của đồ án

1. **Lệch nhãn giữa hai nhánh:** tại anchor t=00:00, XGBoost thực tế lấy nhãn t+1 … t+24; code RNN lấy t … t+23. RNN có comment nói +1 nhưng phép cắt mảng thực tế bắt đầu tại t. Người dùng đã chọn giữ nhãn của XGBoost; khi bổ sung N-BEATS phải khớp t+1 … t+24, không giữ nguyên nhãn của code RNN. Giờ phát hành cũ 23:15 UTC cần đối chiếu lại với input khả dụng; xem thiết kế N-BEATS.
2. **Nhãn vượt ranh giới tập:** hàm gán train/validation/test bằng timestamp của anchor, chưa kiểm tra giờ nhãn cuối. Cần yêu cầu toàn bộ 24 nhãn nằm trong tập tương ứng.
3. **Điền thiếu:** có nội suy trong bước trước split của notebook; triển khai mới phải bảo đảm dữ liệu điền input đã có tại thời điểm phát hành và không biến nhãn nội suy thành nhãn quan sát.
4. **Múi giờ/DST:** xác minh trên dữ liệu mới; không mặc định timestamp Đức đã là UTC chỉ vì có định dạng ISO.

Kiểm chứng phụ trợ đã thực hiện: chỉ chạy ba hàm tạo feature trên chuỗi tổng hợp, không huấn luyện và không dùng code đã lưu trữ. Kiểm tra xác nhận 11 cột, công thức lag/rolling, `hour=0`, nhãn XGBoost bắt đầu +1h và có thể vượt ranh giới train khi chỉ chia theo anchor.

## 8. Việc tiếp theo hợp lý

Chọn đúng chuỗi Đức và phiên bản dữ liệu; xác định timestamp/đơn vị/giờ phát hành; tạo split cố định; chạy EDA kiểm chứng trên train; sau đó mới xây Seasonal Naive, XGBoost và N-BEATS với cùng nhãn kiểm thử. N-BEATS là phần mở rộng của đồ án, không phải một mô hình mà GloElecLoad đã thực nghiệm.

## Nguồn code cụ thể

- EDA: https://github.com/d3m-lab/Energy-Load-Data-Research/blob/main/Data%20Visualization/Energy_Load_Data_Visualization.ipynb
- Nhánh 24 giờ: https://github.com/d3m-lab/Energy-Load-Data-Research/blob/main/ML%20Codes%20for%20Forecasting/24%20hour%20prediction/Load_dataset_preparation_Pipelines_2nd_version%2824_Hour%29.ipynb
- Script và hình paper: https://github.com/d3m-lab/Energy-Load-Data-Research/tree/main/Matlab%20Codes%20and%20Figures%20for%20Paper
