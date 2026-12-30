# Dự báo phụ tải điện ngày tới tại Đức

Dự án dự báo phụ tải điện của Đức cho 24 giờ của ngày kế tiếp, từ 00:00 đến 23:00 theo giờ Đức, bằng dữ liệu **GloElecLoad v1**. Dự án có hai phần:

- **Nghiên cứu:** các notebook phân tích dữ liệu và so sánh năm mô hình XGBoost và LSTM.
- **Pipeline tự động:** mỗi đêm nạp thêm một ngày dữ liệu, chấm điểm dự báo cũ, dự báo ngày kế tiếp và huấn luyện lại sau mỗi 14 ngày. Tất cả chạy trên máy cá nhân bằng Docker.

Dữ liệu là lịch sử được **phát lại**, không phải số liệu trực tiếp. 31 ngày cuối (09/05 – 08/06/2025) được giữ riêng, mỗi ngày thật mở ra một ngày.

## Hệ thống

```mermaid
flowchart LR
    CSV[CSV GloElecLoad] --> API[API phát lại]
    API -->|00:10 mỗi đêm| AF[Airflow]
    AF --> DB[(PostgreSQL)]
    AF --> TR[Trainer: dự báo, chấm điểm, huấn luyện lại]
    DB <--> TR
    TR --> ML[MLflow]
    DB --> DA[FastAPI và dashboard]
    DA -->|kiểm tra sức khỏe| AF
```

| Dịch vụ | Địa chỉ | Việc |
| --- | --- | --- |
| Dashboard | [127.0.0.1:8000](http://127.0.0.1:8000) | Xem dự báo, sai số và tình trạng hệ thống |
| Airflow | [localhost:8080](http://localhost:8080) | Chạy DAG `gloelecload_daily` lúc 00:10 giờ Việt Nam |
| MLflow | [127.0.0.1:5001](http://127.0.0.1:5001) | Lưu tham số, điểm và file của từng lần huấn luyện |
| API phát lại | [127.0.0.1:8091](http://127.0.0.1:8091/health) | Mở thêm một ngày dữ liệu lúc 00:00 giờ Việt Nam |
| PostgreSQL | `127.0.0.1:5432` | Database `energy`, schema `gloelecload` |
| Trainer | Chỉ trong mạng Docker | Chạy các mô hình trên CPU |

Mọi địa chỉ chỉ mở trên máy đang chạy. Nếu trùng cổng, đặt `DASHBOARD_PORT`, `AIRFLOW_PORT`, `MLFLOW_PORT` hoặc `LOAD_DB_PORT` trong `.env`.

## Cài đặt và chạy

Cần Docker Desktop với Compose v2, OpenSSL và Python 3.10. Repo **không chứa dữ liệu và mô hình**, nên lần đầu cần làm đủ ba bước, từ thư mục gốc.

### 1. Tải dữ liệu

Tải [GloElecLoad v1 trên Zenodo](https://zenodo.org/records/18120548), giải nén và đặt các file của Đức như sau.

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

### 2. Tạo mô hình ban đầu

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab==4.4.4 ipykernel==6.29.5 \
  numpy==2.2.5 pandas==2.3.1 matplotlib==3.10.0 holidays==0.102 \
  scikit-learn==1.7.2 threadpoolctl==3.6.0 joblib==1.5.2 xgboost==3.1.3 \
  tensorflow==2.20.0 torch==2.8.0
python -m ipykernel install --user --name notebook_env --display-name "Python (notebook_env)"
python scripts/prepare_replay.py
jupyter lab
```

`prepare_replay.py` tách 31 ngày phát lại, tạo ba file trong `data/curated/gloelecload_de/` và ghi ngày bắt đầu phát là hôm nay. Trong JupyterLab, mở [notebook 08](gloelecload_de/08_reproducible_5_models_germany.ipynb) và chọn **Run All Cells**. Mô hình được lưu vào `output/gloelecload/08_reproducible/models/`.

### 3. Khởi động

```bash
./scripts/start_pipeline.sh
```

Script tạo mật khẩu ngẫu nhiên trong `.env`, dựng các dịch vụ, nạp những ngày đã phát và tạo dự báo đầu tiên. Lần đầu mất thêm thời gian để tải thư viện. Có thể chạy lại bất cứ lúc nào, dữ liệu không bị trùng.

Tài khoản Airflow là `admin`. Xem mật khẩu bằng lệnh sau.

```bash
docker compose exec api-server cat /opt/airflow/auth/passwords.json
```

Dừng hệ thống bằng `docker compose down`. Dữ liệu vẫn còn. Giữ lại `.env` và `.runtime/`, vì chúng chứa mật khẩu database và ngày bắt đầu phát.

## Mỗi đêm hệ thống làm gì

DAG [gloelecload_daily](dags/gloelecload_daily.py) có ba bước:

1. `ingest` nạp các ngày đã phát còn thiếu vào PostgreSQL, kể cả khi máy đã tắt vài ngày.
2. `forecast_and_retrain` chấm điểm ngày mới, dự báo ngày kế tiếp và huấn luyện lại khi đủ 14 ngày.
3. `check_health` kiểm tra kết quả và báo lỗi nếu có vấn đề.

Dự báo cho ngày D chỉ dùng 336 giờ tải trước 00:00 ngày D và lịch đã biết. Dự báo đã lưu không bị sửa. Ngày được nạp bù có `backfilled = true`, nghĩa là dự báo được tạo sau khi đã có số thật.

### Hai mô hình chạy song song

Mỗi đêm có một dự báo **chính thức** (`official`) và một dự báo **theo dõi** (`shadow`). Ban đầu XGB-14 là chính thức và LSTM–FCNN là theo dõi, đều lấy từ notebook 08. Lỗi của bản theo dõi không làm dừng bản chính thức. Nếu LSTM–FCNN trở thành chính thức, XGB-14 chuyển sang theo dõi.

### Huấn luyện lại sau mỗi 14 ngày

| Khi đủ | Train từ 2021 đến hết | Validation | Test | Áp dụng từ |
| --- | --- | --- | --- | --- |
| 14 ngày | 24/04/2025 | 25/04 – 08/05 | 09/05 – 22/05 | 23/05/2025 |
| 28 ngày | 08/05/2025 | 09/05 – 22/05 | 23/05 – 05/06 | 06/06/2025 |

1. Huấn luyện lại cả năm mô hình với cấu hình đã chọn ở notebook 08.
2. Mô hình có MAE validation thấp nhất thành ứng viên.
3. So ứng viên với mô hình đang dùng trên cùng 336 giờ test. MAE thấp hơn thì thay từ ngày kế tiếp, bằng nhau thì giữ mô hình cũ.

Đây là tiêu chí cho một mô phỏng ngắn, chưa chứng minh mô hình mới tốt hơn lâu dài qua nhiều mùa.

### Kết quả được lưu ở đâu

File trong `output/gloelecload/biweekly/` là bản gốc. PostgreSQL và MLflow giữ bản sao để tra cứu. Nếu MLflow dừng, dự báo vẫn chạy và các kỳ còn thiếu được ghi ở lần sau.

| Bảng hoặc view trong `gloelecload` | Nội dung |
| --- | --- |
| `hourly_load` | Tải thực tế theo giờ |
| `forecasts` | Dự báo từng giờ của hai mô hình |
| `daily_scores` | MAE, RMSE, MAPE theo ngày |
| `retraining_decisions` | Kết quả từng kỳ 14 ngày |
| `forecast_comparison` | Tải thực tế cạnh hai dự báo |

```bash
docker compose exec -T postgres psql -U ingest -d energy -c "SELECT target_date, role, model, round(mae_mw::numeric, 1) AS mae FROM gloelecload.daily_scores ORDER BY 1, 2"
```

Trong MLflow, chọn **Model training** ở góc trái. Experiment `gloelecload-biweekly` chứa các kỳ huấn luyện. Nhãn `champion` trong registry `gloelecload-load-forecast` chỉ mô hình đang dùng. Đổi nhãn này không làm đổi dự báo.

## Dashboard và API

Dashboard hiện tải thực tế cạnh hai dự báo, sai số mỗi ngày, các kỳ huấn luyện và tình trạng hệ thống. API chỉ đọc, xem thử tại [trang tài liệu](http://127.0.0.1:8000/docs) (cần internet).

| Đường dẫn | Trả về |
| --- | --- |
| `/v1/summary` | Mô hình đang dùng, MAE trung bình, ngày huấn luyện kế tiếp |
| `/v1/forecasts?target_date=2025-05-14` | Thực tế và dự báo 24 giờ của một ngày |
| `/v1/scores` | MAE, RMSE, MAPE từng ngày |
| `/v1/decisions` | Kết quả các kỳ 14 ngày |
| `/v1/checks` | Kết quả năm mục kiểm tra sức khỏe |
| `/health` | Trạng thái kết nối database |

## Giám sát và cảnh báo

| Mục | Khi nào báo |
| --- | --- |
| Cập nhật hằng ngày | Lỗi khi sau 02:10 vẫn chưa chấm ngày mới |
| Dữ liệu đầy đủ | Lỗi khi ngày đã chấm thiếu giờ |
| Dự báo ngày kế tiếp | Lỗi khi thiếu bản chính thức, cảnh báo khi thiếu bản theo dõi |
| Sai số dự báo | Cảnh báo khi MAE một ngày vượt 2.751 MW hoặc trung bình 7 ngày vượt 2.033 MW |
| Huấn luyện lại | Lỗi khi kỳ 14 ngày chưa có kết quả |

Hai ngưỡng sai số là phân vị 95% của XGB-14 trên 130 ngày test ở notebook 08. Mức lỗi làm lần chạy DAG thất bại, mức cảnh báo thì không.

Để nhận tin nhắn, đặt `ALERT_WEBHOOK_URL` trong `.env` bằng webhook của Discord hoặc Slack rồi chạy lại `./scripts/start_pipeline.sh`. Khi để trống, cảnh báo chỉ hiện trên Airflow và dashboard. Máy tắt thì không có tin nhắn nào được gửi.

## Kiểm thử và triển khai

```bash
./scripts/run_tests.sh
```

Chạy mọi kiểm thử của `pipeline/` với một database tạm. Lệnh này không cần dữ liệu và không đụng tới hệ thống đang chạy. [GitHub Actions](.github/workflows/ci.yml) chạy cùng lệnh mỗi lần đẩy code.

```bash
./scripts/deploy.sh
```

Chạy kiểm thử, rồi mới khởi động lại dịch vụ với code mới. Lệnh dừng nếu kiểm thử hỏng hoặc đang huấn luyện. GitHub không tự triển khai được vì hệ thống nằm trên máy cá nhân.

Thử trọn một kỳ huấn luyện mà không ảnh hưởng mô hình đang dùng, với thư mục đầu ra trống:

```bash
mkdir -p output/gloelecload/docker_trial
docker compose run --rm --no-deps -v "$PWD/output/gloelecload/docker_trial:/trial" trainer python trial.py /trial
```

## Thí nghiệm

Dữ liệu gốc của ENTSO-E từ 01/01/2021 đến 09/06/2025 có 155.620 bản ghi 15 phút. Sau khi lấy trung bình theo giờ và xử lý đổi giờ mùa hè, còn 38.901 mốc giờ.

| Tập | Ngày đầu và cuối | Số ngày |
| --- | --- | ---: |
| Huấn luyện | 15/01/2021 – 19/07/2024 | 1.282 |
| Validation | 21/07/2024 – 28/12/2024 | 161 |
| Kiểm thử | 30/12/2024 – 08/05/2025 | 130 |
| Phát lại cho pipeline | 09/05/2025 – 08/06/2025 | 31 |

- **XGB-11 và XGB-14** dùng tải trễ, trung bình trượt và lịch. XGB-14 thêm tải cực đại, cực tiểu trong 168 giờ trước và cờ ngày lễ.
- **LSTM GloElecLoad** chỉ nhận tải 168 giờ trước. **LSTM bỏ FCNN** nhận thêm giờ, thứ và ngày lễ.
- **LSTM–FCNN** ghép LSTM với một nhánh FCNN nhận thống kê tải tuần, lịch ngày đích và độ tương đồng với 20 cụm K-means.

### Kết quả trên 130 ngày kiểm thử

Từ [notebook 08](gloelecload_de/08_reproducible_5_models_germany.ipynb), trên cùng 3.120 giờ. Đây là các mô hình pipeline đang dùng.

| Mô hình | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: |
| **XGB-14** | **1.481,49** | **2.111,47** | **2,72** |
| LSTM–FCNN | 1.660,34 | 2.371,33 | 3,06 |
| XGB-11 | 1.724,94 | 2.551,74 | 3,22 |
| LSTM bỏ FCNN | 1.732,30 | 2.708,77 | 3,28 |
| LSTM GloElecLoad | 2.419,69 | 3.330,64 | 4,58 |

XGB-14 có MAE thấp nhất ở cả validation (1.223,60 MW) và kiểm thử, nên được chọn làm mô hình chính thức ban đầu.

Lần chạy trước ở [notebook 06](gloelecload_de/06_tuning_5_models_germany.ipynb) chấm trên 161 ngày, gồm cả 31 ngày nay dành cho phát lại. Khi đó LSTM–FCNN đứng đầu với MAE 1.347,88 MW, XGB-14 là 1.444,46 MW. Hai lần chạy khác số ngày test nên không so trực tiếp các con số.

### Các notebook

| Notebook | Nội dung |
| --- | --- |
| [01 · EDA](gloelecload_de/01_eda_germany.ipynb) | Chất lượng dữ liệu, đặc điểm phụ tải và ngày lễ |
| [01 · EDA một ngày](gloelecload_de/01_eda_germany_one_day.ipynb) | Phụ tải trong một ngày |
| [02 · XGBoost](gloelecload_de/02_xgboost_germany.ipynb) | So sánh 11 và 14 đặc trưng |
| [03 · LSTM và LSTM–FCNN](gloelecload_de/03_lstm_germany.ipynb) | So sánh LSTM chỉ dùng tải với bản lai |
| [04 · Chọn cấu hình](gloelecload_de/04_tuning_validation_germany.ipynb) | Chọn siêu tham số trên validation |
| [05 · Bỏ nhánh FCNN](gloelecload_de/05_lstm_khong_fcnn_germany.ipynb) | Đo ảnh hưởng của nhánh FCNN |
| [06 · So sánh năm mô hình](gloelecload_de/06_tuning_5_models_germany.ipynb) | Chọn cấu hình và chấm trên 161 ngày |
| [07 · Thử trên SMARD](gloelecload_de/07_test_5_models_smard_germany.ipynb) | Huấn luyện và chấm lại năm mô hình trên dữ liệu SMARD |
| [08 · Chạy lại được](gloelecload_de/08_reproducible_5_models_germany.ipynb) | Kiểm tra tái lập và tạo mô hình cho pipeline |

Chỉ notebook 08 cần cho pipeline. Notebook 03–05 cần thư mục `stlf_lu2024/`, và notebook 07 cần dữ liệu SMARD. Hai phần này không có trong repo nên chỉ xem được kết quả đã lưu.

## Cấu trúc repo

| Đường dẫn | Nội dung |
| --- | --- |
| `gloelecload_de/` | Các notebook |
| `dags/` | DAG Airflow |
| `pipeline/` | API phát lại, nạp dữ liệu, cảnh báo và kiểm thử |
| `pipeline/trainer/` | Năm mô hình, huấn luyện lại, chấm điểm, ghi MLflow |
| `pipeline/dashboard/` | FastAPI, trang dashboard và quy tắc kiểm tra sức khỏe |
| `scripts/` | Chuẩn bị dữ liệu, khởi động, kiểm thử, triển khai |
| `docs/` | Ghi chú nghiên cứu. File `04` là thiết kế ban đầu dựa trên SMARD, khác với hệ thống hiện tại |

## Tài liệu tham khảo

- Reza và cộng sự (2026), *Descriptor: Global Electricity Markets Load Forecasting and Planning Dataset (GloElecLoad)*. [Bài báo](https://doi.org/10.1109/IEEEDATA.2026.3686770) · [Mã nguồn của tác giả](https://github.com/d3m-lab/Energy-Load-Data-Research)
- Lu và cộng sự (2024), *Electrical Load Forecasting Model Using Hybrid LSTM Neural Networks with Online Correction*. [Bài báo](https://arxiv.org/abs/2403.03898)
