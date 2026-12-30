# Dự báo phụ tải điện ngày tới tại Đức

Dự án dùng **GloElecLoad v1** của Đức. [Notebook 06](gloelecload_de/06_tuning_5_models_germany.ipynb) dự báo 24 giá trị từ 00:00 đến 23:00 theo giờ Đức. Trong 161 ngày test gốc, 130 ngày đầu dùng để chấm điểm và 31 ngày cuối dành cho API cục bộ.

## Chạy API và pipeline GloElecLoad

Cần Python 3.10 trở lên, Docker Desktop với Compose v2, OpenSSL và CSV GloElecLoad bên dưới. Từ thư mục gốc chạy

```bash
./scripts/start_pipeline.sh
```

- [Ngày phát hôm nay](http://127.0.0.1:8091/today) trả về 96 cặp `[timestamp_ms, MW]` của một ngày gốc. Mốc thời gian là Unix mili giây, ngày và giờ phụ tải giữ theo `Europe/Berlin`.
- [Trạng thái](http://127.0.0.1:8091/health) hiển thị ngày khởi động, số ngày đã phát và ngày dữ liệu gần nhất. Mỗi 00:00 giờ Việt Nam mở thêm một ngày lịch sử. Ngày 1 tương ứng 09/05/2025 và ngày 31 tương ứng 08/06/2025. Từ ngày 32, `/today` trả mảng rỗng, lịch sử đã phát vẫn truy cập được.
- [Danh sách tuần](http://127.0.0.1:8091/app/chart_data/410/DE/index_quarterhour.json) và `/app/chart_data/410/DE/410_DE_quarterhour_{timestamp}.json` là hai đường dẫn mà pipeline đọc. Thay `{timestamp}` bằng một giá trị trong `timestamps`. Mỗi cặp trong `series` chứa Unix mili giây và **MWh trong 15 phút** (MW chia 4). Đầu tuần trước ngày 09/05 có giá trị `null`. API không trả các mốc chưa phát.
- [Airflow](http://localhost:8080) chạy DAG `gloelecload_daily` lúc **00:10 giờ Việt Nam**. Mỗi lần chạy đọc các ngày đã phát còn thiếu vào schema `gloelecload` trong database `energy`, kể cả khi máy đã tắt vài ngày. Chạy lại cùng ngày không tạo dữ liệu trùng. Các bảng cũ trong schema `public` không còn được cập nhật.

Script tạo [CSV phát lại](data/curated/gloelecload_de/replay_15min.csv) và [mốc chia](data/curated/gloelecload_de/split.json) từ CSV 2025, giữ nguyên dữ liệu gốc. File `.runtime/replay_start` lưu ngày đầu theo giờ Việt Nam. Khởi động lại không đặt lại đồng hồ. Giữ `.env` và volume PostgreSQL. API và Airflow chỉ mở trên localhost. Dùng `docker compose down` để dừng các dịch vụ.

Kiểm tra luồng trên máy hoặc chủ động nạp bù bằng các lệnh sau.

```bash
curl -fsS http://127.0.0.1:8091/health
docker compose exec -T scheduler python -m replay_load
docker compose exec -T postgres psql -U ingest -d energy -c \
  "SELECT timestamp_utc AT TIME ZONE 'Europe/Berlin' AS german_time, load_mw FROM gloelecload.hourly_load ORDER BY timestamp_utc DESC LIMIT 5"
python3 -m unittest discover -s pipeline -p test_replay_api.py -v
```

Tài khoản Airflow là `admin`. Xem mật khẩu trên máy bằng `docker compose exec api-server cat /opt/airflow/auth/passwords.json`.

## Huấn luyện lại sau mỗi 14 ngày phát lại

Chạy `./scripts/start_pipeline.sh` sau khi đã có các mô hình trong `output/gloelecload/08_reproducible/models/` từ [notebook 08](gloelecload_de/08_reproducible_5_models_germany.ipynb). Lần khởi động đầu tải thư viện ML cho dịch vụ Docker `trainer` trên CPU. Dịch vụ chỉ nhận yêu cầu từ mạng Compose. Dữ liệu gốc của notebook và các mô hình cũ được giữ nguyên.

DAG [gloelecload_daily](dags/gloelecload_daily.py) nạp số đo, kiểm tra điều kiện huấn luyện và lưu dự báo 24 giờ cho ngày chưa phát tiếp theo. Mỗi dự báo cho ngày D chỉ dùng 336 giờ tải trước 00:00 ngày D theo giờ Đức và lịch đã biết. Các ngày nạp bù được mô phỏng theo đúng thứ tự và đánh dấu `backfilled=True`. Dự báo đã lưu được giữ lại để chấm điểm khi có số đo. XGB-14 của 08 là mô hình khởi đầu vì có MAE thấp nhất trong lần chạy 08. Dịch vụ lưu một bản riêng khi chạy lần đầu.

| Mốc đã có đủ nhãn | Train từ 2021 đến hết | Validation 14 ngày | Test chung 14 ngày | Áp dụng từ |
| --- | --- | --- | --- | --- |
| Ngày 14 | 24/04/2025 | 25/04 – 08/05 | 09/05 – 22/05 | 23/05/2025 |
| Ngày 28 | 08/05/2025 | 09/05 – 22/05 | 23/05 – 05/06 | 06/06/2025 |

- Đồng hồ tính theo ngày có đủ 24 giờ trong schema `gloelecload`. Các ngày phát lại đều nằm ngoài thời điểm đổi giờ. Nếu nghỉ nhiều ngày, hệ thống xử lý lần lượt các kỳ còn thiếu. Ba ngày cuối 06–08/06 vẫn có dự báo và điểm hằng ngày.
- Trainer chỉ đọc [lịch sử trước kỳ API](data/curated/gloelecload_de/history_15min.csv) và số liệu đã nạp từ PostgreSQL. Năm cấu hình của 08 được huấn luyện lại, scaler và K-means một luồng chỉ fit trên train. MAE validation xác định một ứng viên. Những ngày dùng làm test ở kỳ trước có thể sang validation của kỳ sau. Trong 31 ngày mô phỏng, nhãn API chưa đi vào tập train của hai kỳ này.
- Chấm ứng viên bằng cách dự báo lại từng ngày của 14 ngày test. So sánh với dự báo đã lưu của mô hình hiện hành trên **cùng 336 mốc và cùng tải thực tế**. Nếu MAE mới thấp hơn, dùng mô hình mới từ ngày kế tiếp. Hòa điểm thì giữ mô hình cũ. RMSE và MAPE được lưu để đối chiếu. Không huấn luyện lại trên các nhãn vừa dùng để quyết định. Đây là tiêu chí cho mô phỏng ngắn, chưa chứng minh ưu thế bền vững qua nhiều mùa.
- Xem `output/gloelecload/biweekly/status.json` để biết phiên bản hiện hành, `daily/` cho dự báo và `daily_scores.csv` cho điểm từng ngày. Sau mỗi kỳ có `day_14/` hoặc `day_28/` chứa `decision.json`, `paired_forecasts.csv` và `models/`. Chỉ công bố kết quả khi cả kỳ thành công. Chạy lại không tạo thêm một phiên bản cho cùng kỳ.

Kiểm tra thủ công sau khi nạp dữ liệu hoặc chạy các kiểm thử bằng lệnh dưới đây.

```bash
docker compose exec -T scheduler python -m run_training
docker compose exec -T trainer python -m unittest -v test_biweekly
cat output/gloelecload/biweekly/status.json
```

## Hai mô hình chạy song song

Mỗi đêm có một dự báo **chính thức** (`official`) và một dự báo **theo dõi** (`shadow`) cho cùng 24 giờ. Ban đầu XGB-14 là chính thức, LSTM–FCNN là theo dõi, đều lấy từ notebook 08. Sau mỗi kỳ huấn luyện, bản theo dõi chuyển sang phiên bản mới của kỳ đó. Nếu LSTM–FCNN trở thành chính thức, XGB-14 chuyển sang theo dõi. Dự báo theo dõi không ảnh hưởng tới việc chọn mô hình, và lỗi của nó không làm dừng dự báo chính thức.

File trong `output/gloelecload/biweekly/` là bản gốc (`daily/`, `shadow/`, `daily_scores.csv`, `shadow_scores.csv`). Sau mỗi lần chạy, chúng được chép vào schema `gloelecload` của database `energy`.

| Bảng hoặc view | Nội dung |
| --- | --- |
| `forecasts` | Dự báo từng giờ của hai vai trò, phiên bản, thời điểm phát hành. Không cho phép thay đổi dự báo đã lưu |
| `daily_scores` | MAE, RMSE, MAPE theo ngày |
| `retraining_decisions` | Kết quả từng kỳ 14 ngày |
| `forecast_comparison` | Tải thực tế, hai dự báo và trung bình của chúng theo giờ |

`backfilled = true` nghĩa là dự báo được tạo sau khi tải thực tế của ngày đó đã phát.

```bash
docker compose exec -T postgres psql -U ingest -d energy -c "SELECT target_date, role, model, round(mae_mw::numeric, 1) AS mae FROM gloelecload.daily_scores ORDER BY 1, 2"
docker compose exec -T trainer python -m unittest -v test_shadow
```

## Dashboard và API dự báo

Mở [dashboard](http://127.0.0.1:8000) để xem tải thực tế cạnh hai dự báo theo giờ, sai số mỗi ngày và các kỳ huấn luyện lại. Trang tự tải lại dữ liệu mỗi 5 phút. Đặt `DASHBOARD_PORT` trong `.env` nếu cổng 8000 đã được dùng. Dịch vụ chỉ mở trên localhost, chỉ đọc PostgreSQL và không gọi mô hình.

| Đường dẫn | Trả về |
| --- | --- |
| `/v1/summary` | Mô hình hiện hành, MAE trung bình, ngày huấn luyện kế tiếp |
| `/v1/forecasts?target_date=2025-05-14` | Thực tế và dự báo 24 giờ của một ngày |
| `/v1/scores` | MAE, RMSE, MAPE từng ngày của hai mô hình |
| `/v1/decisions` | Kết quả các kỳ 14 ngày |
| `/health` | Trạng thái kết nối database |

Thử trực tiếp các đường dẫn tại [trang tài liệu API](http://127.0.0.1:8000/docs) (cần internet để tải giao diện). Chạy kiểm thử:

```bash
docker compose run --rm --no-deps -v "$PWD/pipeline/trainer/forecast_schema.sql:/schema.sql:ro" -e FORECAST_SCHEMA=/schema.sql dashboard python -m unittest -v test_app
```

## Giám sát và cảnh báo

Sau mỗi lần chạy, bước `check_health` của DAG đọc `/v1/checks`. Dashboard hiện cùng kết quả ở đầu trang, kể cả khi Airflow đã dừng.

| Mục | Khi nào báo |
| --- | --- |
| Cập nhật hằng ngày | Lỗi khi sau 02:10 vẫn chưa chấm ngày mới |
| Dữ liệu đầy đủ | Lỗi khi ngày đã chấm thiếu giờ |
| Dự báo ngày kế tiếp | Lỗi khi thiếu bản chính thức, cảnh báo khi thiếu bản theo dõi |
| Sai số dự báo | Cảnh báo khi MAE một ngày vượt 2.751 MW hoặc trung bình 7 ngày vượt 2.033 MW |
| Huấn luyện lại | Lỗi khi kỳ 14 ngày chưa có kết quả |

Hai ngưỡng sai số là phân vị 95% của XGB-14 trên 130 ngày test ở notebook 08. Mức "lỗi" làm lần chạy DAG thất bại, mức "cảnh báo" thì không.

Để nhận tin nhắn, đặt `ALERT_WEBHOOK_URL` trong `.env` bằng webhook của Discord hoặc Slack rồi chạy lại `./scripts/start_pipeline.sh`. Khi để trống, cảnh báo chỉ hiện trên Airflow và dashboard. Máy tắt thì không có tin nhắn nào được gửi.

## Kiểm thử và triển khai

```bash
./scripts/run_tests.sh
```

Lệnh này chạy mọi kiểm thử của `pipeline/` trong đúng image của hệ thống, với một database tạm, không đụng tới dữ liệu đang dùng. [GitHub Actions](.github/workflows/ci.yml) chạy cùng lệnh mỗi lần đẩy code.

```bash
./scripts/deploy.sh
```

Lệnh này chạy kiểm thử, rồi mới khởi động lại dịch vụ với code mới và kiểm tra sức khỏe. Nó dừng nếu kiểm thử hỏng hoặc đang huấn luyện. Pipeline nằm trên máy cá nhân nên GitHub không tự triển khai được.

Bản Python trong các `Dockerfile` được ghim theo mã digest để không tự đổi giữa các lần build.

## Theo dõi huấn luyện bằng MLflow

Mở [MLflow](http://127.0.0.1:5001) sau khi chạy `./scripts/start_pipeline.sh`. Trang chỉ mở trên localhost. Chọn **Model training** ở góc trái để xem giao diện cho mô hình học máy. Đặt `MLFLOW_PORT` trong `.env` nếu cổng 5001 đã được dùng. Metadata nằm trong database `mlflow` của PostgreSQL, file mô hình nằm trong volume `mlflow-artifacts`.

- Experiment `gloelecload-biweekly` có một run cho mỗi kỳ 14 ngày, gồm mốc train, validation, test, điểm của mô hình hiện hành và ứng viên, cùng quyết định. Năm run con lưu tham số, điểm validation và file của từng mô hình.
- Registry `gloelecload-load-forecast` giữ mô hình khởi đầu và ứng viên của từng kỳ. Nhãn `champion` trỏ tới phiên bản ghi trong `status.json`.
- `decision.json` và `status.json` quyết định mô hình được dùng. Đổi nhãn trong MLflow không làm đổi dự báo. Nếu MLflow dừng, dự báo vẫn chạy và các kỳ còn thiếu được ghi ở lần chạy sau.

Chạy thử trọn một kỳ trên 14 ngày trước kỳ phát lại, trong container tạm. Kết quả vào experiment `gloelecload-trial`, không vào registry. Folder đầu ra cần trống để huấn luyện lại từ đầu.

```bash
mkdir -p output/gloelecload/docker_trial
docker compose run --rm --no-deps -v "$PWD/output/gloelecload/docker_trial:/trial" trainer python trial.py /trial
docker compose run --rm --no-deps trainer python -m unittest -v test_biweekly test_tracking
```

## Dữ liệu GloElecLoad

Dữ liệu phụ tải của Đức lấy từ ENTSO-E qua GloElecLoad, từ ngày 01/01/2021 đến 09/06/2025. Notebook đọc hai cột `Timestamp` và `Germany` (MW). Sau khi lấy trung bình theo giờ, gộp quan sát trùng và nội suy mốc giờ thiếu do đổi giờ mùa hè, 155.620 bản ghi 15 phút tạo thành 38.901 mốc giờ.

Tải [GloElecLoad v1 trên Zenodo](https://zenodo.org/records/18120548). Từ gói giải nén, đặt tệp metadata và năm CSV của Đức vào các vị trí sau.

```text
data/raw/gloelecload-v1/
├── Additional_Information.csv
└── Germany/
    ├── Germany_ENTSO-E_2021.csv
    ├── Germany_ENTSO-E_2022.csv
    ├── Germany_ENTSO-E_2023.csv
    ├── Germany_ENTSO-E_2024.csv
    └── Germany_ENTSO-E_2025.csv
```

Hai notebook EDA đọc thêm `Additional_Information.csv`. Notebook 06 cần năm CSV và mốc chia do `python3 scripts/prepare_replay.py` tạo. Lệnh khởi động pipeline đã bao gồm bước này.

## Thiết kế thí nghiệm

Giữ mốc chia 80/10/10 trên chuỗi gốc, sau đó dành 31 ngày cuối của tập test cho API. Một ngày được giữ lại khi có đủ 24 giá trị đích nằm trong cùng tập và có đủ 336 giờ lịch sử, tương ứng với độ trễ dài nhất của XGBoost.

| Tập | Ngày đích đầu và cuối | Số ngày dự báo |
| --- | --- | ---: |
| Huấn luyện | 2021-01-15 đến 2024-07-19 | 1.282 |
| Validation | 2024-07-21 đến 2024-12-28 | 161 |
| Kiểm thử | 2024-12-30 đến 2025-05-08 | 130 |
| API cục bộ | 2025-05-09 đến 2025-06-08 | 31 |

- **XGB-11 và XGB-14** dùng phụ tải trễ, trung bình trượt và đặc trưng lịch tại thời điểm phát dự báo. XGB-14 bổ sung tải cực đại, cực tiểu trong 168 giờ trước và cờ ngày lễ toàn quốc.
- **LSTM GloElecLoad** nhận chuỗi phụ tải 168 giờ trước. Phiên bản **LSTM bỏ FCNN** nhận thêm giờ, thứ và trạng thái ngày lễ tại từng mốc trong chuỗi.
- **LSTM–FCNN** ghép biểu diễn chuỗi của LSTM với nhánh FCNN nhận thống kê tải tuần, lịch ngày đích và 20 điểm tương đồng cosine với các tâm K-means. Bộ chuẩn hóa Min–Max và các tâm cụm được xác định từ tập huấn luyện.

Mỗi mô hình được chọn siêu tham số theo MAE trên validation. Các mạng nơ-ron cũng dùng chỉ số này để chọn checkpoint. Năm cấu hình được chấm trên cùng 3.120 giá trị phụ tải theo giờ của tập kiểm thử rút gọn.

## Kết quả lịch sử trước khi cắt 31 ngày

Bảng dưới là [lần chạy gốc trên 161 ngày](output/gloelecload/06_original_161_days.ipynb). Để tính điểm trên 130 ngày, chạy lại notebook 06. Các ngày phát lại từng xuất hiện trong kết quả lịch sử nên chỉ dùng để mô phỏng luồng dữ liệu.

| Mô hình | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: |
| **LSTM–FCNN** | **1.347,88** | **1.896,09** | **2,51** |
| XGB-14 | 1.444,46 | 2.058,04 | 2,70 |
| XGB-11 | 1.670,23 | 2.493,40 | 3,18 |
| LSTM bỏ FCNN | 1.688,36 | 2.675,93 | 3,25 |
| LSTM GloElecLoad | 2.403,10 | 3.327,57 | 4,65 |

Trên cùng tập kiểm thử, LSTM–FCNN có MAPE **thấp hơn 46,0%** so với baseline LSTM chỉ dùng phụ tải và MAE **thấp hơn 6,7%** so với XGB-14. Bảng III của bài báo GloElecLoad báo cáo MAPE 3,34% cho XGBoost trong thí nghiệm 24 giờ tại Đức. Con số từ bài báo dùng để tham khảo vì các giờ kiểm thử giữa hai thí nghiệm chưa được đối chiếu. [Bảng III của Reza và cộng sự](https://www.researchgate.net/publication/404100320_Descriptor_Global_Electricity_Markets_Load_Forecasting_and_Planning_Dataset_GloElecLoad)

## Cách chạy

Notebook 06 chứa mã tiền xử lý, huấn luyện và đánh giá. Sau khi đặt dữ liệu đúng vị trí, bạn có thể chạy trực tiếp notebook này trên CPU.

Từ thư mục gốc của dự án, tạo môi trường Python 3.10 và cài các thư viện.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab==4.4.4 ipykernel==6.29.5 \
  numpy==2.2.5 pandas==2.3.1 matplotlib==3.10.0 holidays==0.102 \
  scikit-learn==1.7.2 threadpoolctl==3.6.0 xgboost==3.1.3 \
  tensorflow==2.20.0 torch==2.8.0
python -m ipykernel install --user --name gloelecload-de --display-name "Python (GloElecLoad DE)"
jupyter lab
```

Trong JupyterLab, mở [`06_tuning_5_models_germany.ipynb`](gloelecload_de/06_tuning_5_models_germany.ipynb), chọn kernel **Python (GloElecLoad DE)** và chạy **Run All Cells**. Bảng điểm và biểu đồ xuất hiện ở cuối notebook sau khi quá trình chọn cấu hình và huấn luyện hoàn tất.

## Các notebook

| Notebook | Nội dung |
| --- | --- |
| [01 · EDA](gloelecload_de/01_eda_germany.ipynb) | Kiểm tra chất lượng và phân tích đặc điểm phụ tải, ngày lễ và dữ liệu theo giờ. |
| [01 · EDA một ngày](gloelecload_de/01_eda_germany_one_day.ipynb) | Bổ sung biểu đồ phụ tải của một ngày. |
| [02 · XGBoost](gloelecload_de/02_xgboost_germany.ipynb) | So sánh hai bộ 11 và 14 đặc trưng với cùng siêu tham số. |
| [03 · LSTM và LSTM–FCNN](gloelecload_de/03_lstm_germany.ipynb) | So sánh LSTM chỉ dùng phụ tải với phiên bản lai có gradient regularization. |
| [04 · Chọn cấu hình](gloelecload_de/04_tuning_validation_germany.ipynb) | Chọn siêu tham số trên validation cho bốn mô hình. |
| [05 · Bỏ nhánh FCNN](gloelecload_de/05_lstm_khong_fcnn_germany.ipynb) | Đo ảnh hưởng của việc bỏ nhánh FCNN và các đặc trưng đầu vào của nhánh này ở cùng cấu hình huấn luyện. |
| [06 · So sánh năm mô hình](gloelecload_de/06_tuning_5_models_germany.ipynb) | Chọn siêu tham số riêng cho từng mô hình, chấm test và phân tích MAE theo giờ đích. |

Các notebook 03–05 import mô hình từ `stlf_lu2024/src/stlf/models.py`. Thư mục mã này cần có trong workspace khi chạy ba notebook đó. Notebook 06 định nghĩa các mô hình trực tiếp trong notebook.

## Tài liệu tham khảo

- Reza và cộng sự (2026), *Descriptor: Global Electricity Markets Load Forecasting and Planning Dataset (GloElecLoad)*. [Bài báo](https://doi.org/10.1109/IEEEDATA.2026.3686770) · [Mã nguồn của tác giả](https://github.com/d3m-lab/Energy-Load-Data-Research)
- Lu và cộng sự (2024), *Electrical Load Forecasting Model Using Hybrid LSTM Neural Networks with Online Correction*. [Bài báo](https://arxiv.org/abs/2403.03898)

Ghi chú nghiên cứu trong workspace gồm `docs/01_GLOELECLOAD_EDA_FEATURE_ENGINEERING.md`, `references/paper_candidates/gloelecload_2026.md` và đề xuất N-BEATS tại `docs/02_NBEATS_THEO_NHAN_XGBOOST.md`. Mã và dữ liệu lưu trữ của các phiên bản trước nằm trong `draft_2/` và `draft_3/`.
