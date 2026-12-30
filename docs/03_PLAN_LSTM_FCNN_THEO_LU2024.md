# Plan: tái lập Lu et al. (2024) trên 3 nước, so với LSTM truyền thống

Ngày cập nhật: 2026-11-16. Bản này **thay thế hoàn toàn** bản plan cùng tên trước đó. Chưa tải dữ liệu, chưa có code, chưa huấn luyện.
Không đọc hoặc dùng lại `draft/`, `draft_2/`.

**Paper:** Lu, Ouyang, Li, Zou (2024), *Electrical Load Forecasting Model Using Hybrid LSTM Neural Networks with
Online Correction*, [arXiv:2403.03898](https://arxiv.org/abs/2403.03898). Preprint, không thấy code công khai.
Mọi chi tiết dưới đây lấy từ bản HTML của paper; khi triển khai vẫn phải đối chiếu lại với bản gốc.

## 1. Phạm vi (đã chốt theo yêu cầu)

- **Làm đúng theo paper**: dữ liệu, cách tạo mẫu, feature, kiến trúc, huấn luyện, hiệu chỉnh trực tuyến, metric.
- **3 nước:** Bỉ, Đan Mạch, Na Uy, hourly, 2019-01-01 đến 2021-12-31.
- **Chỉ 2 mô hình:**
  1. **Mô hình lai của paper** (LSTM + FCNN, gradient regularization, online correction).
  2. **LSTM truyền thống** (baseline).
- **Đã bỏ khỏi bản cũ:** GloElecLoad và chuỗi Đức, XGBoost, N-BEATS, Seasonal Naive, DSHW/SVR, nhãn t+1…t+24,
  split 80/10/10, giờ phát hành 00:15, các biến thể và ablation, nhiều seed. Các tài liệu cũ `docs/01_*` và
  `docs/02_*` không còn là đặc tả hiện hành (chưa xoá, chờ bạn quyết định).

Mục tiêu: xem mô hình lai có sai số thấp hơn LSTM truyền thống trên cả 3 nước không, trong cùng protocol. Đây là tái
lập trên code tự viết, **không đảm bảo** ra số giống paper.

## 2. Dữ liệu

| Nước | Nguồn paper dẫn |
|---|---|
| Bỉ | Elia, *Total load on the Belgian grid* (opendata.elia.be, dataset ods001) |
| Đan Mạch | Energinet, *Production and consumption – settlement* (energidataservice.dk) |
| Na Uy | Statnett, *Data from the power system* (statnett.no) |

- Paper chỉ nói "hourly, 2019–2021". Không nêu cột, đơn vị gốc, múi giờ hay cách gộp về giờ. Phải xác minh trên
  file tải về (xem D1, D2).
- **Tải file là hành động cần bạn cho phép rõ ràng.** Tôi sẽ nêu tên file, nguồn và dung lượng trước khi tải.
- Train **2019–2020**, test **2021**. Validation = **10% mẫu train chọn ngẫu nhiên** (đúng Table I).
- Chuẩn hóa **min–max**. Paper không nói fit trên tập nào; đề xuất fit **chỉ trên train** (D4).
- Paper không nói gì về dữ liệu thiếu (D3).

## 3. Tạo mẫu (theo paper)

- Cửa sổ input **168 giờ**, đầu ra **24 giờ**, bước trượt **24 giờ**.
- Mẫu 1 dùng 2019-01-01 00:00 → 01-07 23:00 làm input và dự báo **01-08 00:00 → 23:00**. Tức cửa sổ kết thúc
  23:00 và nhãn là **cả ngày kế tiếp 00:00–23:00** (suy ra từ chỉ số của paper, chưa được paper ghi thành lịch).
- Số mẫu dự kiến theo lưới đủ giờ: train 724 (nhãn từ 2019-01-08 đến 2020-12-31), trong đó ~72 mẫu validation ngẫu
  nhiên; test 365 (nhãn trọn năm 2021). Con số thật còn phụ thuộc dữ liệu thiếu.
- Input của mẫu test đầu năm 2021 lấy từ cuối 2020. Chỉ có **nhãn** phải nằm trong 2021.

## 4. Feature (theo paper)

| Nhóm | Định nghĩa | Nhánh |
|---|---|---|
| Tải 168 giờ | Đã min–max | LSTM |
| Mã thời gian từng giờ | One-hot giờ (24), thứ (7), cờ ngày lễ (2) | LSTM |
| Thống kê cửa sổ | max, min, mean của 168 giờ (3) | FCNN |
| Lịch ngày đích | One-hot thứ (7), cờ ngày lễ (2) | FCNN |
| Độ tương tự | Cosine similarity giữa cửa sổ và **20 tâm K-means** (20) | FCNN |

- Mỗi bước LSTM: 1 + 24 + 7 + 2 = **34** chiều. Vector FCNN: 3 + 7 + 2 + 20 = **32** chiều.
- **K-means:** phân cụm các cửa sổ 168 giờ của **tập train**, 20 tâm, khoảng cách Euclid, khởi tạo ngẫu nhiên, dừng
  khi mục tiêu đổi nhỏ hơn ngưỡng ε (paper không nêu ε). Tự viết bằng numpy. Tâm cụm không đổi ở valid/test.

## 5. Mô hình 1: mô hình lai (đúng công thức paper)

```text
Cửa sổ 168×34 → Dense(34→10) → LSTM(128) → h_168 (128) ┐
Vector 32     → [Dense(128)+ReLU]×3 (FCNN) → (128)      ┘ concat (256) → Dense(256→128)+ReLU → Dense(128→24)
```

- Phương trình (4)–(7). Dự báo **trực tiếp 24 đầu ra**.
- **Loss L1**, phương trình (8).
- **Anti-disturbance gradient regularization**, phương trình (9)–(10): cập nhật theo gradient của
  Γ₁ + (λ/2)·‖∇_{W_e}Γ₁‖², λ = 1, trên trọng số của embedding. Cài bằng autograd với `create_graph=True`.
- **Huấn luyện (Table I):** Adam lr 0,005, batch 56, tối đa 150 epoch, early stopping patience 7 trên validation.
- **Siêu tham số cố định theo paper:** embedding 10, LSTM 128, FCNN 128, đầu ra 128, 20 cụm, λ = 1.
  **Không tune thêm trên test 2021.**

## 6. Hiệu chỉnh trực tuyến (online correction)

- Mỗi **tuần** trong 2021, chỉ cập nhật **lớp đầu ra** (W_o1, W_o2 và bias); đóng băng phần còn lại.
- Dùng **3 tháng dữ liệu gần nhất** làm batch mới; Adam lr 0,01, batch 56, tối đa 10 epoch, ngưỡng early stopping 5.
- Chỉ dùng nhãn **đã biết trước thời điểm dự báo của tuần đó**. Nhãn của ngày chưa kết thúc không được dùng.
- Paper không nói mỗi lần hiệu chỉnh bắt đầu từ trọng số offline hay trọng số đã hiệu chỉnh trước đó (D5).

## 7. Mô hình 2: LSTM truyền thống

Paper chỉ trích dẫn LSTM [10] mà **không mô tả cấu hình** nên đây là lựa chọn của đồ án (D6):

- Input: chuỗi tải 168 giờ đã min–max, shape (168, 1).
- LSTM một lớp, 128 đơn vị, lấy trạng thái ẩn cuối → Dense(128→24).
- Loss L1, Adam lr 0,005, batch 56, tối đa 150 epoch, patience 7.
- **Không** có embedding, mã thời gian, thống kê, K-means, regularization hay online correction.
- Cùng cửa sổ, cùng mẫu, cùng split, cùng validation ngẫu nhiên và cùng seed với mô hình lai.

## 8. Đánh giá

- Metric theo phương trình (12): **MAE, MAPE, RMSE** (MW) trên cả 24 giờ của mọi ngày test 2021.
- Báo từng nước một. Bảng chính: mô hình lai và LSTM, mỗi nước một hàng.
- Số paper (Bỉ 255,7 MAE / 2,640 MAPE / 352,0 RMSE; Đan Mạch 42,55 / 2,692 / 59,91; Na Uy 339,1 / 2,152 / 457,1;
  LSTM trong paper: 3,769 / 3,998 / 3,449 % MAPE) chỉ để **đối chiếu độ lớn**, không phải mục tiêu phải khớp.
- Nêu rõ MAPE xử lý nhãn 0 thế nào nếu xảy ra.
- Paper chỉ có một lần chạy, không có độ lệch. Bản này giữ **một lần chạy chính** với seed cố định ghi lại. Nếu bạn
  muốn kiểm tra độ ổn định, nhiều seed là bổ sung riêng, không thay đổi protocol.

## 9. Lộ trình

| Giai đoạn | Làm | Xong khi |
|---|---|---|
| P0 | Tải và audit dữ liệu 3 nước | Có báo cáo: cột, đơn vị, múi giờ, bước thời gian, thiếu, trùng, số 0/âm |
| P1 | Pipeline: gộp giờ, split, tạo mẫu stride 24, scaler, lịch ngày lễ, K-means | Test: đổi số đo tương lai không đổi input quá khứ; số mẫu khớp mục 3 |
| P2 | LSTM truyền thống | Train/early stopping chạy được, tái lập khi cùng seed |
| P3 | Mô hình lai offline, gồm regularization gradient | Train được, kiểm tra gradient của số hạng regularization |
| P4 | Online correction trên 2021 | Mỗi lần cập nhật chỉ dùng nhãn có sẵn, chỉ đổi lớp đầu ra |
| P5 | Chấm test 2021, 3 nước × 2 mô hình, so với số paper | Bảng MAE/MAPE/RMSE, phân tích sai số theo giờ nếu cần |
| P6 | Báo cáo | Nêu rõ mọi lựa chọn mục 10 và hạn chế |

Cài bằng PyTorch (paper dùng TensorFlow 2.6). Các lớp cơ bản (Linear, LSTM) dùng từ PyTorch; kiến trúc,
loss, regularization, vòng huấn luyện, K-means và online correction **tự viết**.

## 10. Quyết định mở và chỗ paper chưa rõ

| # | Vấn đề | Đề xuất |
|---|---|---|
| D1 | Cột/đơn vị gốc từng nước, múi giờ (Elia 15 phút; các nước khác chưa rõ) | Xác minh trên file tải về; gộp về giờ bằng **trung bình MW**; ghi lại |
| D2 | Ngày lễ: paper không nêu lịch | Ngày lễ quốc gia từng nước, viết mới; đối chiếu nguồn chính thức; 1 = ngày lễ |
| D3 | Dữ liệu thiếu: paper không nói | Không nội suy nhãn; mẫu có nhãn thiếu bị loại; điền input chỉ bằng quá khứ, ghi cờ |
| D4 | Min–max fit trên tập nào | Chỉ trên train |
| D5 | Online correction bắt đầu từ trọng số offline hay tích lũy | Bắt đầu từ trọng số offline mỗi tuần (đúng câu "từ trọng số offline"); ghi rõ |
| D6 | Cấu hình LSTM truyền thống | Như mục 7 |
| D7 | Validation ngẫu nhiên 10% mẫu train trong khi cửa sổ chồng nhau 6/7 | Giữ đúng paper; **nêu rõ có thể rò rỉ nhẹ vào early stopping**; không dùng validation để so sánh mô hình |
| D8 | Luật early stopping của paper viết khó hiểu | Dùng luật chuẩn: dừng khi loss validation không giảm 7 epoch liên tiếp |
| D9 | Có hiệu chỉnh lại K-means mỗi tuần không | Không (paper không nói); tâm cố định từ train |
| D10 | Số mẫu của batch online (3 tháng, stride nào) | Stride 24 như offline, ~90 mẫu |

## 11. Giới hạn

- Preprint, không có code; con số "giảm MAPE" ở Bỉ trong paper (18,19%) không khớp baseline tốt nhất là TCN
  (khoảng 17,2%). Không trích số paper làm bằng chứng cho kết quả của đồ án.
- Paper không nói chọn số cụm và λ bằng dữ liệu nào, không báo độ lệch theo seed, không nêu thời gian chạy.
- Mô hình lai dùng thêm biến lịch và thống kê còn LSTM truyền thống chỉ nhận tải. Đây là so sánh các pipeline,
  không cô lập riêng tác dụng của kiến trúc.
- Chưa có kết quả; không hứa mô hình lai sẽ thắng LSTM trên cả 3 nước.
