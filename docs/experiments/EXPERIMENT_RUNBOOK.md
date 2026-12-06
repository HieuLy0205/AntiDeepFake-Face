# Runbook thực nghiệm E1–E6

Tài liệu này mô tả cách tái lập phần tổng hợp chỉ số. Script `scripts/evaluate_experiments.py`
chỉ tính toán từ CSV kết quả đã được ghi bởi một lần chạy thật; script **không** chạy model,
không tạo dự đoán và không tự sinh số liệu thay thế cho dữ liệu còn thiếu.

## 1. Trạng thái hiện có trong repository

| Thực nghiệm | Đầu vào cần có | Trạng thái trong gói hiện tại |
|---|---|---|
| E1 | Dự đoán Anti-Spoof trên `val` và `test`, gồm `spoof_score` | Chưa có prediction log |
| E2 | Nhãn thật/dự đoán `Real`, `Printed`, `On-screen` trên test | Chưa có prediction log |
| E3 | Dự đoán test có trường `domain` để so sánh dataset công khai và dữ liệu tự thu thập | Chưa có prediction log; dữ liệu tự thu thập không nằm trong ZIP |
| E4 | Dự đoán test chạy với N = 1, 5, 10, 30 | Chưa có prediction log |
| E5 | Benchmark M5 trên 240 video validation, 5 frame/video | Đã có `results/m5_val_benchmark.json` và `results/m5_val_predictions.csv` |
| E6 | Log độ trễ thực tế theo chế độ đầu vào và giai đoạn pipeline | Chưa có log end-to-end. Hiện chỉ có latency benchmark suy luận M5 trong E5 |

Không được diễn giải benchmark M5 thành kết quả E6 end-to-end hoặc thành confusion matrix 4 lớp.

## 2. Chuẩn bị dữ liệu

### 2.1 Dataset RTFS-800 cho M5

Đặt dataset cục bộ ở `dataset_RTFS_800_Subset/` theo đúng cấu trúc đường dẫn trong
`data/metadata.csv`. Tệp video không được commit lên Git. Metadata 800 dòng có trong repo,
nhưng các video tương ứng không được đóng gói trong ZIP.

Nếu cần tái tạo metadata từ dataset nguồn:

```bash
python scripts/prepare_rtfs_metadata.py --dataset-root dataset_RTFS_800_Subset --seed 42
python scripts/extract_rtfs_crops.py --metadata data/rtfs_m5_rich_metadata.csv --frames-per-video 6
```

Tên và số lượng video phải được kiểm tra lại sau khi tải dataset. Không coi metadata là bằng
chứng rằng toàn bộ video đã có sẵn trong repository.

### 2.2 Dữ liệu tự thu thập cho E1–E4

Lưu dữ liệu cục bộ theo quy ước trong Design, ví dụ:

```text
data/test/
├── real/<subject_id>/
├── printed/<subject_id>/
└── onscreen/<subject_id>/
```

Tách `val` và `test` theo người/subject, không để một `subject_id` xuất hiện ở cả hai tập.
Không đưa ảnh/video có thông tin cá nhân lên Git. Cần tạo prediction CSV từ pipeline thực tế
trước khi chạy script tổng hợp ở mục 3.

## 3. CSV đầu vào cho `evaluate_experiments.py`

Một CSV có thể chứa nhiều thí nghiệm. Các cột tối thiểu:

| Cột | Ý nghĩa |
|---|---|
| `experiment` | `E1`, `E2`, `E3`, `E4` hoặc `E6` |
| `split` | `val` hoặc `test` cho E1–E4 |
| `y_true` | Nhãn thật |
| `y_pred` | Nhãn dự đoán; bắt buộc cho E2–E4 |
| `spoof_score` | Xác suất Spoof; bắt buộc cho E1 |
| `domain` | Miền dữ liệu, ví dụ `public` hoặc `self_collected`; dùng cho E3 |
| `n_frames` | Một trong `1`, `5`, `10`, `30`; dùng cho E4 |
| `input_mode` | `image`, `video` hoặc `webcam`; dùng cho E6 |
| `stage` | `stage1`, `stage1+2` hoặc `end_to_end`; dùng cho E6 |
| `latency_ms` | Thời gian đo được cho một mẫu/lần chạy; dùng cho E6 |

Các trường không liên quan có thể để trống. Không tự điền số đo giả để làm đầy CSV.

Chạy:

```bash
python scripts/evaluate_experiments.py --input results/experiment_predictions.csv
```

Mặc định kết quả được ghi vào `results/experiment_metrics.json`. Có thể chỉ định đường dẫn khác:

```bash
python scripts/evaluate_experiments.py --input path/to/actual_runs.csv --output results/metrics_run_01.json
```

## 4. Quy tắc tính

- **E1:** Chọn `tau_s` bằng ACER thấp nhất trên `val`; áp dụng đúng ngưỡng đó trên `test`.
  `APCER` là tỷ lệ mẫu Spoof bị dự đoán thành Real; `BPCER` là tỷ lệ mẫu Real bị dự đoán thành Spoof;
  `ACER = (APCER + BPCER) / 2`.
- **E2:** Tạo confusion matrix ba lớp theo thứ tự các lớp xuất hiện trong tập test
  (`Real`, `Printed`, `On-screen`) và accuracy/APCER/BPCER/ACER.
- **E3:** Tính cùng bộ chỉ số E2 riêng theo từng giá trị `domain`.
- **E4:** Tính chỉ số riêng cho từng `N` trong `{1, 5, 10, 30}`.
- **E5:** Dùng script chuyên biệt `scripts/benchmark_m5_deepfake.py`; kết quả hiện có trong
  `results/m5_val_benchmark.json`. Phải ghi rõ đây là validation benchmark.
- **E6:** Tổng hợp mean latency, p95 latency và FPS hiệu dụng theo `input_mode` và `stage`.
  Chỉ được gọi là end-to-end nếu `stage=end_to_end` và latency được đo từ đầu đến cuối pipeline.

## 5. Chạy benchmark E5

```bash
python scripts/benchmark_m5_deepfake.py --help
```

Script cần metadata và video/crop dataset thật, cùng các model Hugging Face đã tải. Ví dụ tải
model trước:

```bash
python scripts/download_m5_models.py
```

Sau khi chạy, lưu JSON và CSV đầu ra trong `results/`, giữ nguyên metadata split và model ID.
Không chép số liệu từ một lần chạy khác vào file kết quả.

## 6. Giới hạn tái lập hiện tại

ZIP hiện tại không chứa video RTFS-800, dữ liệu tự thu thập hoặc adapter fine-tuned M5.
Vì vậy, E1–E4 và E6 end-to-end chưa thể chạy lại chỉ từ ZIP. Những phần này cần dữ liệu đầu vào
và log thực nghiệm thật trước khi báo cáo được đánh dấu hoàn tất.
