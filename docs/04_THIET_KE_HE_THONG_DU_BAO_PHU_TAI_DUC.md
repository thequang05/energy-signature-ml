# Thiết kế hệ thống dự báo phụ tải điện ngày tới tại Đức

Tài liệu đề xuất một hệ thống dự báo **phụ tải điện theo giờ cho ngày hôm sau**. Bản demo chạy trên dữ liệu lịch sử qua API nội bộ. Bản pilot lấy dữ liệu mới từ SMARD, phát hành dự báo theo lịch và tự chấm sai số khi tải thực tế về.

## 1. Bài toán và hợp đồng dự báo

| Mục | Thiết kế đề xuất |
| --- | --- |
| Người dùng | Người phân tích phụ tải cần xem đường tải dự kiến, mức đỉnh và giờ đỉnh của ngày hôm sau. |
| Phạm vi | Một chuỗi phụ tải Đức, đơn vị MW trung bình theo giờ. |
| Thời gian | Dùng dữ liệu đã nhận đến **18:00 ngày D−1** và phát hành trước **18:15 ngày D−1**, theo `Europe/Berlin`. Đây là giờ thử nghiệm cho pilot, có thể cấu hình theo nhu cầu người dùng. |
| Giờ đích | Tất cả các khoảng một giờ thuộc ngày D theo lịch Đức. Ngày thường có 24 khoảng. Ngày đổi giờ có 23 hoặc 25 khoảng. |
| Đầu ra | Tải dự báo từng giờ, thời điểm phát hành, phiên bản mô hình, nguồn dữ liệu và trạng thái dự phòng nếu có. |

[Notebook 02](../gloelecload_de/02_xgboost_germany.ipynb) và [notebook 06](../gloelecload_de/06_tuning_5_models_germany.ipynb) tạo 24 nhãn từ 00:00 đến 23:00 và lấy feature tại mốc 00:00 ngày đích. Với lịch phát hành mới, tải cuối ngày D−1 có thể chưa được công bố. Cần tạo lại feature và huấn luyện lại theo mốc 18:00. Các điểm MAE trong notebook mô tả thí nghiệm tại mốc cũ.

## 2. Nguồn dữ liệu

| Nguồn | Cách sử dụng |
| --- | --- |
| GloElecLoad v1 | Tái hiện thí nghiệm trong notebook và làm dữ liệu cho demo lịch sử. CSV của Đức trong repo kết thúc lúc 20:45 ngày 09/06/2025 theo giờ Đức. [Bản phát hành GloElecLoad](https://zenodo.org/records/18120548) |
| SMARD · Đức · Tổng phụ tải thực tế | Nguồn cho demo dữ liệu mới và pilot. Endpoint công khai trả dữ liệu theo tuần, độ phân giải 15 phút. Quy đổi MWh của mỗi quý giờ sang MW trung bình bằng cách nhân 4. [Chỉ mục SMARD](https://www.smard.de/app/chart_data/410/DE/index_quarterhour.json) · [Mô tả dữ liệu](https://www.smard.de/en) |
| CSV SMARD trong repo | 53.911 bản ghi 15 phút liên tục từ 21:00 ngày 09/06/2025 đến 09:30 ngày 23/12/2026 theo giờ Đức. Đây là snapshot dùng để chạy lặp lại và demo. [CSV](../data/raw/smard/DE/load_15min.csv) · [Metadata](../data/raw/smard/DE/load_15min.metadata.json) |

Trong 1.428 mốc trùng nhau, chênh lệch tuyệt đối trung bình giữa SMARD và GloElecLoad là **688,72 MW**. Pilot nên tải thêm lịch sử **cùng nguồn SMARD** để huấn luyện và đánh giá trên một chuỗi nhất quán. Từng bản tải cần ghi nguồn, thời điểm tải và phiên bản dữ liệu. Nguồn trích dẫn cho dữ liệu SMARD là **Bundesnetzagentur | SMARD.de**. [Thông tin sử dụng dữ liệu SMARD](https://www.smard.de/en/datennutzung)

## 3. Luồng hệ thống và API

```mermaid
flowchart LR
    CSV[CSV lịch sử] --> Mock[API giả cho demo]
    Mock --> Ingest[Thu thập và kiểm tra]
    SMARD[API công khai SMARD] --> Ingest
    Ingest --> Store[Dữ liệu 15 phút và theo giờ]
    Store --> Predict[Job dự báo theo lịch]
    Predict --> Forecast[Kho dự báo]
    Forecast --> Read[API đọc dự báo]
    Forecast --> Score[Đánh giá khi tải thực tế về]
    Store --> Score
```

### API giả để thử pipeline

`GET /v1/load/actual?from=2025-06-10T00:00:00Z&to=2025-06-11T00:00:00Z` đọc CSV SMARD và trả danh sách `{timestamp_utc, load_mw}` trong khoảng `[from, to)`. Mỗi dòng đại diện cho thời điểm bắt đầu một khoảng 15 phút. Dùng cùng định dạng này sau bước đọc JSON SMARD để pipeline phía sau có thể chạy với cả hai nguồn.

Để demo theo ngày lịch sử, ứng dụng có thể truyền thêm `as_of` và chỉ trả các khoảng đã khả dụng theo quy tắc mô phỏng. Đây là phản hồi được tạo từ snapshot đã tải, nên thời điểm khả dụng trong demo là giả định. Khi chạy pilot, ghi thời điểm hệ thống thực sự nhận từng bản dữ liệu.

### API đọc kết quả

`GET /v1/forecasts?target_date=2025-06-11` trả bản dự báo đã phát hành cho ngày đích, nếu có. Mỗi phiên bản gồm `issued_at`, `input_cutoff`, `data_snapshot_id`, `model_version`, `status` và danh sách điểm dự báo `{target_time_utc, target_time_local, predicted_mw}`. API đọc từ kho kết quả để người dùng có thể tra lại đúng bản đã phát hành.

## 4. Xử lý dữ liệu và huấn luyện

1. **Thu thập và kiểm tra.** Lưu timestamp UTC và giữ offset khi hiển thị giờ địa phương. Kiểm tra trùng timestamp UTC, bước 15 phút, giá trị thiếu và thời điểm gần nhất có dữ liệu. Khi lấy trung bình theo giờ, đánh dấu giờ thiếu nếu có ít hơn bốn quý giờ hợp lệ. Lưu dữ liệu đến muộn hoặc bản sửa với thời điểm hệ thống nhận để truy được phiên bản đã dùng.
2. **Tạo feature theo giờ chốt.** Tại mỗi ngày thử, chỉ dùng số liệu có sẵn trước hoặc đúng giờ chốt. Gắn các lag và thống kê trượt vào mốc lịch sử phù hợp với giờ chốt mới. Các biến lịch như thứ và ngày lễ lấy theo ngày đích. Dùng chung logic tạo feature cho backtest và dự báo hằng ngày. Với snapshot lịch sử chỉ có giá trị sau cùng, áp dụng giả định độ trễ công bố và ghi rõ giới hạn đó khi báo cáo kết quả.
3. **Chọn mô hình.** Bắt đầu với **baseline cùng giờ địa phương tuần trước** và **XGB‑14** làm ứng viên. Trên ngày 24 giờ, XGB‑14 có thể giữ cách dùng 24 mô hình hồi quy độc lập với cùng vector feature cho một ngày. Bản pilot dùng baseline cho ngày 23 hoặc 25 giờ. Nếu giờ địa phương lặp lại, hai khoảng có timestamp UTC riêng và có thể dùng chung giá trị lịch sử khi ngày so sánh chỉ có một khoảng khớp. Nếu không có mốc hợp lệ ở tuần trước, thử cùng giờ hai tuần trước. Nếu vẫn thiếu, ghi nhận thất bại thay vì xuất một ngày dự báo thiếu giờ.
4. **Backtest theo thời gian.** Huấn luyện trên quá khứ, chọn cấu hình bằng các cửa sổ validation cuốn chiếu và giữ một giai đoạn test cuối để chấm sau khi khóa cấu hình. So các mô hình trên cùng các giờ đích, cùng giờ chốt và cùng dữ liệu thực tế. Báo cáo riêng MAE toàn bộ, MAE từng giờ, sai số mức đỉnh, lệch giờ đỉnh và số quan sát của từng nhóm ngày.

## 5. Vận hành và giám sát

| Tình huống | Hành động |
| --- | --- |
| SMARD chậm hoặc API lỗi | Thử lại trong khoảng thời gian còn trước hạn. Nếu mô hình thiếu feature bắt buộc, dùng baseline khi nó đủ dữ liệu và ghi rõ lý do. |
| Chạy lại job | Dùng khóa duy nhất theo vùng, ngày đích và phiên bản phát hành. Khi thử lại cùng lượt, kiểm tra và tái sử dụng bản đã ghi. Khi cần phát hành lại, tạo phiên bản mới để giữ lịch sử. |
| Tải thực tế về | Ghép dự báo và thực tế theo timestamp UTC. Lưu phiên bản tải thực tế dùng để chấm và cập nhật kết quả khi nguồn có bản sửa. |
| Mô hình mới | Lưu phiên bản code, cấu hình, snapshot và artifact huấn luyện. Chạy thử song song, so với baseline và mô hình đang chạy trước khi đổi phiên bản mặc định. |
| Cảnh báo | Theo dõi tỷ lệ phát hành đúng hạn, độ trễ nguồn, số ngày dùng dự phòng và sai số khi thực tế về. Ghi rõ người nhận cảnh báo, cách chạy lại và cách quay về phiên bản trước. |

Ba giai đoạn đầu dùng **Docker Compose, PostgreSQL, Python và Airflow**. DAG `smard_germany_hourly` lấy trực tiếp dữ liệu từ SMARD và lưu vào database `energy`. Phần API giả trong thiết kế là tùy chọn cho demo ngoại tuyến. [Hướng dẫn khởi động và xem dữ liệu](../README.md#chạy-pipeline-smard-trên-máy-cá-nhân)

## 6. Thứ tự triển khai và đầu ra

| Giai đoạn | Đầu ra có thể kiểm tra |
| --- | --- |
| 1 · Hạ tầng | Docker Compose chạy PostgreSQL, tách dữ liệu phụ tải và metadata Airflow. |
| 2 · Dữ liệu | Nhập CSV SMARD, đồng bộ API theo mốc đã có, lưu bản sửa và tính trung bình giờ. |
| 3 · Điều phối | Airflow chạy hằng giờ, thử lại khi tải lỗi, kiểm tra khoảng thiếu và hỗ trợ tải lại theo ngày. |
| 4 · Mô hình | Backtest baseline và XGB‑14 trên cùng snapshot, xuất dự báo từng giờ cùng bảng MAE và sai số đỉnh. |
| 5 · Pilot dự báo | Lưu bản dự báo theo ngày và phiên bản, ghi nhận trễ hạn hoặc dự phòng, rồi tính sai số khi dữ liệu thực tế về. |
