# Dự báo phụ tải điện ngày tới tại Đức

Dự án sử dụng dữ liệu **GloElecLoad v1** để dự báo phụ tải điện toàn quốc của Đức. Mỗi dự báo được phát tại mốc 00:00 giờ địa phương và trả về 24 giá trị phụ tải theo giờ, từ 00:00 đến 23:00 cùng ngày. Mô hình LSTM–FCNN đạt **MAPE 2,51%** và **MAE 1.347,88 MW** trên 161 ngày kiểm thử.

Xem [notebook so sánh 5 mô hình](gloelecload_de/06_tuning_5_models_germany.ipynb) để đọc bảng kết quả, biểu đồ MAE theo giờ và mã huấn luyện.

## Dữ liệu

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

Hai notebook EDA đọc thêm `Additional_Information.csv`. Notebook 06 chỉ cần năm tệp CSV trong thư mục `Germany/`.

## Thiết kế thí nghiệm

Chuỗi theo giờ được chia theo thời gian với tỷ lệ 80/10/10. Một ngày được giữ lại khi có đủ 24 giá trị đích nằm trong cùng tập và có đủ 336 giờ lịch sử, tương ứng với độ trễ dài nhất của XGBoost.

| Tập | Ngày đích đầu và cuối | Số ngày dự báo |
| --- | --- | ---: |
| Huấn luyện | 2021-01-15 đến 2024-07-19 | 1.282 |
| Validation | 2024-07-21 đến 2024-12-28 | 161 |
| Kiểm thử | 2024-12-30 đến 2025-06-08 | 161 |

- **XGB-11 và XGB-14** dùng phụ tải trễ, trung bình trượt và đặc trưng lịch tại thời điểm phát dự báo. XGB-14 bổ sung tải cực đại, cực tiểu trong 168 giờ trước và cờ ngày lễ toàn quốc.
- **LSTM GloElecLoad** nhận chuỗi phụ tải 168 giờ trước. Phiên bản **LSTM bỏ FCNN** nhận thêm giờ, thứ và trạng thái ngày lễ tại từng mốc trong chuỗi.
- **LSTM–FCNN** ghép biểu diễn chuỗi của LSTM với nhánh FCNN nhận thống kê tải tuần, lịch ngày đích và 20 điểm tương đồng cosine với các tâm K-means. Bộ chuẩn hóa Min–Max và các tâm cụm được xác định từ tập huấn luyện.

Mỗi mô hình được chọn siêu tham số theo MAE trên validation. Các mạng nơ-ron cũng dùng chỉ số này để chọn checkpoint. Năm cấu hình được chấm trên cùng 3.864 giá trị phụ tải theo giờ của tập kiểm thử.

## Kết quả kiểm thử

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

Ghi chú nghiên cứu trong workspace gồm `docs/01_GLOELECLOAD_EDA_FEATURE_ENGINEERING.md`, `references/paper_candidates/gloelecload_2026.md` và đề xuất N-BEATS tại `docs/02_NBEATS_THEO_NHAN_XGBOOST.md`. Mã và dữ liệu lưu trữ của các phiên bản trước nằm trong `draft/`, `draft_2/` và các thư mục dữ liệu cũ dưới `data/`.
