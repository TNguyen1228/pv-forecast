# Dự báo công suất điện mặt trời một ngày trước

Mã nguồn viết lại theo mô tả trong bài báo "Photovoltaic power forecasting: A Transformer based framework" (Piantadosi và cộng sự, Energy and AI, 2024): https://www.sciencedirect.com/science/article/pii/S2666546824001101

Đây không phải mã của tác giả. Bài báo không nhắc tới mã nguồn, và tác giả ghi rõ họ không được phép chia sẻ dữ liệu. Vì vậy chưa thể kiểm chứng lại các con số trong bài báo.

## Tóm tắt đầu vào và đầu ra

| | Nội dung | Kích thước |
|---|---|---|
| Đầu vào của mô hình | Thời tiết dự báo, bức xạ mô phỏng, thời gian và cấu hình nhà máy trong 24 giờ của ngày cần dự báo | `[số mẫu, 24, 17]` |
| Đầu ra của mô hình | Công suất trung bình từng giờ chia cho công suất danh định | `[số mẫu, 24]` |
| Kết quả ghi ra tệp | Công suất dự báo từng giờ của từng bộ biến tần, đơn vị kW | 24 dòng cho mỗi bộ biến tần mỗi ngày |

Một mẫu là một bộ biến tần trong một ngày. Con số 17 ứng với 5 biến thời tiết như dữ liệu mẫu; thêm hoặc bớt cột thời tiết thì con số này thay đổi theo.

## Đầu vào: bốn tệp trong cùng một thư mục

Mọi mốc thời gian `time_utc` dùng giờ quốc tế UTC.

**`plants.csv`**: mỗi dòng là một nhà máy.

| Cột | Ý nghĩa |
|---|---|
| `plant_id` | Mã nhà máy |
| `latitude`, `longitude` | Vĩ độ, kinh độ (độ) |
| `altitude_m` | Độ cao (mét) |
| `utc_offset_hours` | Độ lệch giờ địa phương, Việt Nam là 7; dùng để cắt ngày |
| `mounting` | `fixed` (cố định) hoặc `tracking` (xoay theo mặt trời một trục) |
| `tilt_deg` | Góc nghiêng tấm pin; bỏ qua nếu là `tracking` (vẫn điền 0) |
| `azimuth_deg` | Hướng tấm pin (0 bắc, 90 đông, 180 nam); với `tracking` là hướng của trục xoay |

**`inverters.csv`**: `inverter_id`, `plant_id`, `nominal_kwp` (công suất danh định, kWp).

**`weather.csv`**: thời tiết theo giờ của từng nhà máy, gồm `time_utc` (đầu giờ), `plant_id` và các cột thời tiết dạng số. Dữ liệu mẫu dùng `temperature_2m`, `relative_humidity_2m`, `cloud_cover`, `wind_speed_10m`, `precipitation`, đặt tên theo Open-Meteo. Mọi cột khác trong tệp đều tự động được dùng làm đầu vào. Nên dùng dữ liệu **dự báo** đã phát hành từ hôm trước; nếu dùng thời tiết đo thực tế thì sai số sẽ thấp hơn thực tế vận hành.

**`power.csv`**: `time_utc`, `inverter_id`, `power_kw`, ví dụ mỗi 5 phút. Chỉ cần khi huấn luyện, không cần khi dự báo.

Chương trình tự tính thêm 12 đại lượng: bức xạ trời quang trên mặt tấm pin, vị trí mặt trời và góc tấm pin (6), giờ và ngày trong năm (4), công suất danh định và kiểu lắp đặt (2).

## Đầu ra

Lệnh `train` ghi vào thư mục `--out`:

| Tệp | Nội dung |
|---|---|
| `model.pt` | Mô hình đã huấn luyện kèm hệ số chuẩn hóa |
| `test_forecast.csv` | `time_utc`, `plant_id`, `inverter_id`, `forecast_kw`, `actual_kw` trên tập kiểm tra |
| `metrics.json` | Sai số: MBE, MAE, MAPE, MSE, RMSE, nRMSE |
| `history.csv` | Sai số và tốc độ học qua từng vòng huấn luyện |

Lệnh `predict` ghi một tệp gồm `time_utc`, `plant_id`, `inverter_id`, `forecast_kw`.

## Cách chạy

```bash
pip install -r requirements.txt

# Tạo dữ liệu mô phỏng để chạy thử
python main.py demo-data --out data/demo

# Huấn luyện: --model nhận lr, mlp, lstm hoặc trn (Transformer)
python main.py train --data data/demo --model trn --out runs/trn --epochs 40 --batch-size 64 --peak-rate 1e-3

# Dự báo: thư mục chỉ cần plants.csv, inverters.csv, weather.csv
python main.py predict --data data/future --model-file runs/trn/model.pt --out runs/forecast.csv

# Kiểm thử
python -m pytest
```

Bỏ `--epochs`, `--batch-size`, `--peak-rate` để dùng đúng cấu hình của bài báo (600 vòng, lô 512, tốc độ học tối đa 0,01). Cấu hình đó hợp với bộ dữ liệu lớn và nên có bộ xử lý đồ họa.

## Các tệp mã nguồn

| Tệp | Nhiệm vụ |
|---|---|
| `main.py` | Các lệnh chạy |
| `pv_forecast/solar.py` | Bức xạ trời quang Ineichen trên mặt phẳng tấm pin |
| `pv_forecast/data.py` | Đọc tệp, lấy trung bình giờ, tạo mẫu 24 giờ, chia 80/10/10 theo thời gian |
| `pv_forecast/models.py` | Bốn mô hình trong Bảng 3 |
| `pv_forecast/training.py` | Huấn luyện, dừng sớm, dự báo |
| `pv_forecast/metrics.py` | Các chỉ số sai số |
| `pv_forecast/demo.py` | Dữ liệu mô phỏng |

## Phần theo bài báo và phần tự giả định

**Theo bài báo:** công thức bức xạ; chuẩn hóa theo công suất danh định; tỷ lệ chia 80/10/10, liên tục theo thời gian và có đủ mọi nhà máy; số lớp, số đơn vị và tỷ lệ bỏ ngẫu nhiên của bốn mô hình; kích thước lô, số vòng, lịch tốc độ học, dừng sớm sau 50 vòng; công thức sai số.

**Bài báo không nêu rõ, tự chọn:**

- Danh sách biến thời tiết và độ dài chuỗi đầu vào. Chuỗi 24 giờ với 17 đại lượng cho Transformer 3.780.656 tham số, gần với 3.786.080 trong bài báo, nhưng nhiều cách ghép khác cũng cho số gần như vậy.
- Công suất quá khứ không được đưa vào. Chú thích Hình 4 có nhắc "PV production data" ở phần đầu vào, còn phần phương pháp chỉ nói tới thời tiết và bức xạ.
- Hàm mất mát là sai số bình phương trung bình, thuật toán tối ưu Adam, hệ số phạt L2 là 0,00001, giới hạn độ lớn gradient bằng 1.
- Hồi quy tuyến tính và mạng nhiều lớp áp dụng cho từng giờ, nên số tham số khác bài báo (17 so với 136; 175.361 so với 189.184). Mạng nhớ dài ngắn có 3.712.769 so với 4.918.381.
- Độ phản xạ mặt đất 0,2; góc xoay tối đa 60 độ; tỷ lệ phủ đất 0,35.
- MAPE không xác định khi công suất bằng 0, nên chỉ tính ở những giờ công suất vượt 1% danh định. Vì vậy MAPE ở đây không so trực tiếp được với bài báo.
- Dùng PyTorch thay cho Keras và TensorFlow 2.15.
