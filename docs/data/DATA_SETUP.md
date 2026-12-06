# Chuẩn bị dữ liệu cục bộ

## Những gì có trong repository

- `data/metadata.csv`: 800 dòng metadata chuẩn 7 cột.
- `data/rtfs_m5_rich_metadata.csv`: 800 dòng metadata mở rộng phục vụ phân tích lát cắt E5.
- `data/raw/` và `data/test/`: chỉ có `.gitkeep` trong bản ZIP hiện tại.
- Các video được metadata tham chiếu dưới `dataset_RTFS_800_Subset/` không nằm trong repository ZIP.

Việc có metadata không đồng nghĩa dữ liệu video đã được tải xuống. Trước khi chạy E5 cần tải/chuẩn bị
đúng dataset nguồn `key0303/rtfs-10k`, tạo bản subset theo quy trình đã mô tả trong Define/Design,
và kiểm tra các đường dẫn trong CSV tồn tại.

## Cấu trúc dữ liệu tự thu thập cho E1–E4

Đặt dữ liệu riêng tư tại máy chạy thí nghiệm, theo cấu trúc:

```text
data/test/
├── real/<subject_id>/
├── printed/<subject_id>/
└── onscreen/<subject_id>/
```

Mỗi `subject_id` phải chỉ thuộc một split. Tạo metadata/prediction log có nguồn, thiết bị, điều kiện
ánh sáng, nhãn thật và split. Không đưa dữ liệu nhận dạng cá nhân vào Git.

## Chính sách Git

Các video, ảnh kiểm thử cá nhân, cache crop, dataset tải về và checkpoint lớn đều bị loại khỏi Git.
Chỉ commit metadata đã được phép chia sẻ, mã nguồn, tài liệu và kết quả tổng hợp đã loại bỏ dữ liệu
nhận dạng cá nhân. Xem `.gitignore` và `docs/experiments/EXPERIMENT_RUNBOOK.md`.
