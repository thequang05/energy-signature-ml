# N-BEATS dùng cùng nhãn với XGBoost

Ngày cập nhật: 2026-11-11. Người dùng đã chọn nhãn theo **code XGBoost của GloElecLoad**. Đây là thiết kế mở rộng cho đồ án, chưa có huấn luyện mới. Không dùng lại code trong `draft/` hoặc `draft_2/`.

## 1. Phần đã chốt và phần đang đề xuất

**Đã chốt:** với anchor t=00:00, nhãn của mọi mô hình là Y[t] = (y[t+1], …, y[t+24]). Như vậy, timestamp nhãn trải từ 01:00 của ngày chứa t đến 00:00 ngày kế tiếp. Đây là cách đánh chỉ số nhãn trong code XGBoost, khác mục tiêu cũ 00:00–23:00. Ý nghĩa interval-start/interval-end và timezone phải xác minh trên dữ liệu Đức khi tải về.

**Đề xuất:** N-BEATS generic, một mạng, input 336 giờ quá khứ; 25 bước đầu ra liên tiếp nội bộ, giữ 24 bước cuối. Scaler chỉ fit trên train. Kiến trúc nhỏ và siêu tham số cụ thể sẽ được cấu hình khi triển khai, không mặc định sao chép cấu hình ensemble lớn của paper N-BEATS.

**Chưa chốt lại:** giờ phát hành dự báo. Chọn nhãn không tự động xác nhận rằng toàn bộ input đã được công bố lúc 23:15 UTC hôm trước.

## 2. N-BEATS được bổ sung vào nền pipeline nào?

Giữ chung dữ liệu hourly, đơn vị, timezone, split theo thời gian, danh sách anchor, nhãn quan sát và cách tính metric của ba mô hình. Chỉ đổi cách biểu diễn input và cách học:

| Mô hình | Input | Đầu ra được đánh giá |
|---|---|---|
| Seasonal Naive tuần | Phụ tải tại các timestamp nhãn lùi 168 giờ | 24 giá trị Y[t] |
| XGBoost | 11 feature lag/rolling/lịch như code tác giả | 24 estimator, cùng 24 nhãn Y[t] |
| N-BEATS đề xuất | Chuỗi y[t−336], …, y[t−1] | Một mạng, cùng 24 nhãn Y[t] |

Cửa sổ 336 giờ là lựa chọn cho đồ án, không phải kết quả tối ưu từ paper. Nó bao phủ khoảng lịch sử hai tuần mà lag 336 của XGBoost sử dụng. XGBoost còn có biến lịch; N-BEATS gốc là đơn biến và chỉ nhận tải. Do đó đây là so sánh các pipeline với input đã mô tả rõ, không phải thí nghiệm cô lập hoàn toàn ảnh hưởng của kiến trúc.

## 3. Vì sao thiết kế này dùng 25 bước nội bộ?

N-BEATS dự báo một đoạn liên tiếp ngay sau quan sát cuối. Nếu input kết thúc tại t−1, đoạn 24 bước thông thường là t … t+23, chưa khớp nhãn đã chọn t+1 … t+24.

Đây là cách căn nhãn khi dùng quy ước dự báo liên tiếp của implementation thông thường, không phải ràng buộc toán học bắt buộc của mọi mạng N-BEATS. Nếu tự xây dataset có forecast gap bằng 1 giờ, cấu hình generic có thể nhận trực tiếp 24 nhãn t+1 … t+24 và có đầu ra 24 chiều. Thiết kế hiện tại chọn cách 25 bước rồi lấy 24 bước cuối để biểu diễn rõ khoảng trống trên trục thời gian.

```text
Lịch sử N-BEATS             Khoảng không đánh giá       Nhãn chung
[t−336, …, t−1]             [t]                          [t+1, …, t+24]

25 đầu ra liên tiếp:        z[0]                         z[1], …, z[24]
Giá trị sử dụng:            bỏ                           giữ 24 giá trị
```

Ví dụ với t = 2025-01-01 00:00:

- Input: 2024-12-18 00:00 đến 2024-12-31 23:00.
- Đoạn 25 bước nội bộ: 2025-01-01 00:00 đến 2025-01-02 00:00.
- Nhãn cần so sánh: 2025-01-01 01:00 đến 2025-01-02 00:00.

Với mảng đánh chỉ số từ 0, lấy `forecast_25[:, 1:25]`. **Khi train cũng tính loss trên đúng 24 bước này**, không chỉ cắt kết quả lúc đánh giá. Cụ thể:

`loss = mean(abs(forecast_25[:, 1:25] - target_24))`

Bước z[0] là đầu ra không được chấm và không được đưa vào làm input cho bước sau; dự báo là trực tiếp nhiều bước, không chạy vòng lặp tự hồi quy. Không đưa y[t] vào input để ép horizon về 24 vì sẽ thay đổi thông tin đầu vào so với thiết kế hiện tại.

## 4. Bên trong N-BEATS hoạt động thế nào?

Mạng gồm nhiều block fully connected. Mỗi block tạo một phần mô tả lịch sử (backcast) và một phần dự báo (forecast). Phần lịch sử chưa được giải thích được chuyển sang block tiếp theo; các phần dự báo được cộng lại thành đầu ra mạng.

N-BEATS generic học biểu diễn từ dữ liệu. Không được tự gán các block generic thành “xu hướng”, “mùa vụ ngày” hoặc “mùa vụ tuần” nếu không xây cấu trúc tương ứng và kiểm chứng. Cấu hình interpretable trong paper là một lựa chọn khác, chưa phải cấu hình được đề xuất cho lần triển khai đầu.

Nguồn phương pháp: Oreshkin et al., *N-BEATS: Neural basis expansion analysis for interpretable time series forecasting* (ICLR 2020): https://arxiv.org/html/1905.10437v4

Code chính thức: https://github.com/ServiceNow/N-BEATS

## 5. Quy trình train và so sánh

1. Xác minh chuỗi Đức và timestamp/đơn vị trước khi tạo nhãn.
2. Giữ quy tắc split 80/10/10 theo thời gian của GloElecLoad. Tạo mẫu sau khi đã xác định ranh giới.
3. Mỗi mẫu cần đủ 336 giờ input khả dụng; 24 nhãn đều là quan sát thật. Cả 24 timestamp nhãn phải nằm trong cùng một tập. Loại các mẫu băng qua ranh giới tập; không chỉ kiểm tra timestamp của anchor.
4. Tạo một bảng anchor và 24 timestamp nhãn dùng chung cho mọi mô hình. Lấy mẫu một lần mỗi ngày như XGBoost; không tự cho N-BEATS thêm anchor theo giờ trong thí nghiệm chính.
5. Fit Min–Max scaler trên phần train, áp dụng scaler đó cho input và target. Chỉ inverse-transform dự báo khi tính metric theo MW.
6. Train N-BEATS bằng MAE trên 24 đầu ra được giữ lại; chọn epoch và siêu tham số bằng validation, không dùng test. Shuffle các mẫu train sau khi split có thể dùng, nhưng không shuffle chuỗi trước khi chia tập.
7. Chấm Seasonal Naive, XGBoost và N-BEATS trên đúng các cặp (anchor, target timestamp) giống nhau. Báo cáo MAE, RMSE và MAPE để liên hệ paper; khi báo MAPE phải nêu cách xử lý nhãn bằng 0. Có thể bổ sung WAPE và thời gian train cho đồ án.
8. Seasonal Naive tuần: dự báo cho nhãn y[t+h] bằng y[t+h−168], h=1,…,24. Kiểm tra dữ liệu tham chiếu nằm trước mốc phát hành.

## 6. Giờ phát hành: không đồng nhất với anchor

Anchor t là mốc định nghĩa feature/nhãn; giờ phát hành là thời điểm hệ thống thực sự có đủ input để đưa ra dự báo.

Nếu dữ liệu hourly là interval-start, y[t−1] tổng hợp khoảng [t−1,t), nên cần đợi khoảng đó kết thúc. Với **giả định** dữ liệu công bố trễ 15 phút, giờ phát hành phù hợp sẽ là t+15 phút, tức 00:15; giả định này chưa được xác nhận bằng lịch sử công bố dữ liệu Đức. Không tự coi đó là quyết định đã được người dùng chốt.

Nếu giữ 23:15 UTC hôm trước, cần kiểm tra lại input khả dụng và dịch cửa sổ/feature tương ứng. Với interval-start và độ trễ 15 phút, thường chỉ có đến y[t−2]; N-BEATS lúc đó phải tạo 26 bước nội bộ rồi giữ 24 bước cuối. Không thể giữ nguyên lag_1 = y[t−1] trong khi giá trị đó chưa có.

Vì vậy, thiết kế 25 bước bên trên phù hợp khi input cuối y[t−1] thực sự đã khả dụng. Cần chốt timezone, ý nghĩa timestamp và giờ phát hành trước khi triển khai pipeline chạy theo thời gian thực.

## 7. Giới hạn kết luận

- Việc lấy nhãn theo XGBoost đã được người dùng xác nhận; giờ phát hành và cấu hình N-BEATS vẫn là các quyết định riêng.
- GloElecLoad không thực nghiệm N-BEATS; mô hình này là phần mở rộng của đồ án.
- Chưa có kết quả cho phép khẳng định N-BEATS sẽ tốt hơn XGBoost.
- Chưa tải hoặc huấn luyện trên dữ liệu Đức mới trong bước thiết kế này.
