# Model Anti-Spoofing – Level 1

## Thông tin model

- Tên model: MiniFASNetV2.
- Nguồn: Silent-Face-Anti-Spoofing.
- Tác giả: Minivision AI.
- Repository: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- Giấy phép mã nguồn: Apache License 2.0.
- Điều khoản sử dụng riêng của trọng số: chưa được xác minh.
- File giấy phép: models/anti_spoof/LICENSE.

## Trọng số sử dụng

- File: 2.7_80x80_MiniFASNetV2.pth.
- Đường dẫn: models/anti_spoof/.
- Loại: Pretrained model.
- Phương pháp: Integrated, không huấn luyện lại.
- Giữ nguyên file trọng số gốc.

## Cấu hình sử dụng

- Framework: PyTorch.
- Thiết bị: CPU hoặc CUDA GPU.
- Đầu vào module: RGB, uint8, 224 × 224 × 3.
- Tỉ lệ crop khuyến nghị: 2.7.
- Kích thước đầu vào model: 80 × 80.
- Giá trị pixel: 0–255, chuyển sang float32.
- Hàm sử dụng: predict_level1(crop_rgb).
- Đầu ra: (p_real, p_spoof).
- Tổng xác suất: 1.0 (trong giới hạn sai số dấu phẩy động).
- Model được nạp một lần bằng cache.

## Tương thích hệ màu RGB

Model gốc sử dụng ảnh BGR. Để tuân thủ quy ước RGB của nhóm, thứ tự kênh trọng số tại lớp convolution đầu tiên được hoán đổi khi nạp model vào bộ nhớ.

Phương pháp này không thay đổi kiến trúc model, không huấn luyện lại, không chỉnh sửa file weights gốc và không chuyển ảnh đầu vào từ RGB sang BGR.

## Mục đích

Phân biệt khuôn mặt thật (Real) và khuôn mặt giả mạo (Spoof) tại Level 1 của module Anti-Spoofing.

## Kết quả kiểm thử

Kiểm thử trên CPU với ba ảnh mẫu từ Silent-Face-Anti-Spoofing.

| Ảnh | Loại ảnh | Real | Spoof | Thời gian | Kết quả |
|---|---|---:|---:|---:|---|
| image_T1.jpg | Real | 99.16% | 0.84% | 109.70 ms | PASS |
| image_F1.jpg | Printed | 0.16% | 99.84% | 14.75 ms | PASS |
| image_F2.jpg | On-screen | 0.05% | 99.95% | 19.18 ms | PASS |

- Số ảnh dự đoán đúng: 3/3.
- Không phát sinh lỗi runtime.
- Tổng xác suất của mỗi ảnh: 1.0.
- Thời gian trung bình sau lần nạp model đầu tiên: 16.97 ms/ảnh.

## Giới hạn

- Kết quả trên ba ảnh mẫu chỉ phục vụ kiểm thử ban đầu, không đại diện cho độ chính xác tổng thể.
- Chưa kiểm thử thực tế trên GPU.
- Chưa kiểm thử với ảnh tự chuẩn bị và đầu ra thực tế của M3.
- Chất lượng dự đoán phụ thuộc vào vùng crop khuôn mặt và điều kiện ảnh đầu vào.
- Level 1 chỉ phân biệt Real và Spoof. Việc phân biệt Printed và On-screen do Level 2 đảm nhiệm.

## Deepfake detector (M5)

- API tích hợp: `src.deepfake.predictor.predict_deepfake(face_crop)`.
- Model Hugging Face mặc định: `king1oo1/deepfake-model`.
- Trọng số fine-tuned tùy chọn: `models/m5_rtfs_siglip2_adapter.pt`.
- **Trạng thái trong repository ZIP:** adapter fine-tuned không có trong `models/` và bị loại khỏi Git bởi `.gitignore`.
  Vì vậy, khi không cung cấp adapter cục bộ, wrapper tải model pretrained từ Hugging Face; không được mô tả lần chạy đó
  là suy luận bằng checkpoint fine-tuned.
- Tải model nền bằng `python scripts/download_m5_models.py`.
- Nếu nhóm có checkpoint adapter được tạo từ lần huấn luyện có thể tái lập, đặt đúng tệp vào `models/` cục bộ
  hoặc chỉ định `ADF_DEEPFAKE_ADAPTER_PATH`. Không commit checkpoint cá nhân hoặc tệp trọng số lớn lên Git.
- `results/m5_val_benchmark.json` ghi benchmark validation trên 240 video, 5 frame/video cho 4 model ứng viên.
  Model `king1oo1/deepfake-model` đạt ROC-AUC 0.6203, EER 0.4194 và accuracy 0.6333 tại threshold 0.50
  trên split `val`. Đây không phải kết quả test độc lập.
- Các số hiệu năng và metric của adapter fine-tuned chỉ được công bố khi checkpoint tương ứng và file kết quả
  gốc của lần chạy được bàn giao cùng nhau. Không dùng các con số cũ trong comment mã nguồn làm bằng chứng
  nếu checkpoint và artifact không có trong repository.
