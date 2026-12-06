# Báo cáo Thực thi Kiểm thử (Test Execution Report) — M6

**Phụ trách:** M6 — Lý Trọng Hiếu  
**Tham chiếu:** Tài liệu Design Phần II — Mục II.7 (Kế hoạch kiểm thử và thực nghiệm)

---

## 1. Phạm vi kiểm thử

Hệ thống kiểm thử được tổ chức trong thư mục `tests/` gồm 3 cấp độ theo Mục II.7:
1. **Unit test (`pytest`):**
   - `tests/test_video_io.py`: Tệp hỏng (`InvalidInputError`), tệp không tồn tại, ảnh đơn RGB `uint8`, video ngắn kiểm soát `sample_fps` & `max_frames`.
   - `tests/test_face_detection.py`: 0 khuôn mặt (`No_Face`), 1 khuôn mặt (`224x224x3` RGB `uint8`), nhiều khuôn mặt (chọn bbox diện tích lớn nhất).
   - `tests/test_anti_spoof_deepfake.py`: Hợp đồng đầu ra `SpoofScore` (`Real`, `Printed`, `On-screen`, tổng = `1.0`) và `DeepfakeScore` (`fake_prob ∈ [0.0, 1.0]`).
   - `tests/test_decision.py`: Thứ tự ưu tiên DD6 (Spoof ưu tiên trước Deepfake), ca sát ngưỡng, chế độ GĐ 1 (`df_scores=None`), chuẩn 5 chuỗi nhãn.
   - `tests/test_evaluation.py`: Kiểm chứng công thức `APCER`, `BPCER`, `ACER` và `confusion_matrix` trên dữ liệu giả có đáp án biết trước.
   - `tests/test_app_ui_logic.py`: Kiểm tra toàn bộ `app/components/` (6 thông báo lỗi II.6, validate ảnh/video, vẽ bbox RGB, dòng thời gian, FPS, xóa tệp tạm DD8, bộ đệm trượt DD1).
2. **Integration test:**
   - `tests/test_pipeline_integration.py`: Chạy `run_pipeline` đầu-cuối trên ảnh mẫu và video ngắn ở cả GĐ 1 và GĐ 2.
3. **Kiểm thử giao diện (Manual UI Test):**
   - Thực hiện theo 11 kịch bản trong `tests/ui_test_scenarios.md`.

---

## 2. Nhật ký thực thi kiểm thử tự động (`pytest`)

> **Hướng dẫn chạy lại toàn bộ bộ test sau khi M1–M5 merge code vào `src/`:**
> ```bash
> pytest -v tests/
> ```

Môi trường chạy: Windows, Python 3.13, pytest 9.2.0. Lệnh: `pytest -v tests/`. Thu thập 75 ca, thời gian chạy 49,34 giây.
 
| Tệp kiểm thử | Module mục tiêu | Số ca kiểm thử | Kết quả sau tích hợp | Ghi chú |
|---|---|---:|---|---|
| `tests/test_app_ui_logic.py` | `app/components/*` (M6) | 14 | `14 passed` | 6 thông báo lỗi II.6, DD8, bộ đệm trượt, giao diện Streamlit chạy không đầu |
| `tests/test_video_io.py` | `src/video_io` (M3) | 8 | `8 passed` | Tệp hỏng hoặc không tồn tại, ảnh đơn, video tổng hợp, tham số lấy mẫu |
| `tests/test_face_detection.py` | `src/face_detection` (M3) | 10 | `10 passed` | 0, 1 và nhiều khuôn mặt, chọn bbox lớn nhất, gộp NMS |
| `tests/test_anti_spoof.py` | `src/anti_spoof` (M4) | 12 | `12 passed` | 8 hàm test, hàm kiểm tra crop không hợp lệ chạy 5 tham số; gộp xác suất hai cấp, phân biệt chói lóa và nền phẳng |
| `tests/test_deepfake_m5.py` | `src/deepfake` (M5) | 6 | `6 passed` | Tiền xử lý, không có mặt thì không nạp model, ensemble, nạp trọng số thật |
| `tests/test_anti_spoof_deepfake.py` | `src/anti_spoof`, `src/deepfake` (M4, M5) | 2 | `2 passed` | Kiểm tra hợp đồng xác suất đầu ra |
| `tests/test_decision.py` | `src/decision` (M1) | 6 | `6 passed` | Thứ tự ưu tiên DD6, ca sát ngưỡng, chế độ GĐ 1 |
| `tests/test_evaluation.py` | `src/evaluation` (M2) | 1 | `1 passed` | Kiểm chứng APCER/BPCER/ACER |
| `tests/test_pipeline_integration.py` | `src/pipeline.py` (M1) | 6 | `6 passed` | End-to-end ảnh và video, GĐ 1 và GĐ 2, tệp hỏng |
| `tests/test_edge_cases.py` | `src/video_io`, `src/face_detection` (M3) | 7 | `7 passed` | 5 hàm test, ca 0 mặt chạy 3 giá trị ảnh (0, 255, 128) |
| `tests/test_schemas.py` | `src/schemas.py` | 3 | `3 passed` | Khởi tạo `FramePacket` và `FaceCropResult` |
| Tổng | | 75 | `75 passed` | 0 failed, 0 skipped |
 
---

## 3. Nhật ký kiểm thử giao diện thủ công (`tests/ui_test_scenarios.md`)

| Mã TC | Mô tả ngắn | Kết quả (Pass/Fail) | Người kiểm tra | Ngày |
|---|---|---|---|---|
| UI-01 | Upload ảnh `Real` | `Pass` | M6 | `25/11/2026` |
| UI-02 | Upload video & timeline | `Pass` | M6 | `25/11/2026` |
| UI-03 | Webcam & bộ đệm trượt | `Pass` | M6 | `25/11/2026` |
| UI-04 | Thanh trượt `N`, `τ_s`, `τ_d`, GĐ 2 toggle | `Pass` | M6 | `25/11/2026` |
| UI-05 | Tệp hỏng / sai định dạng | `Pass` | M6 | `25/11/2026` |
| UI-06 | Video vượt giới hạn dung lượng/độ dài | `Pass` | M6 | `25/11/2026` |
| UI-07 | Ảnh không có khuôn mặt (`No_Face`) | `Pass` | M6 | `25/11/2026` |
| UI-08 | Ảnh nhiều khuôn mặt | `Pass` | M6 | `25/11/2026` |
| UI-09 | Lỗi không truy cập được webcam | | M6 | |
| UI-10 | Cảnh báo điểm sát ngưỡng | `Pass` | M6 | `25/11/2026` |
| UI-11 | Xác minh không lưu file người dùng | `Pass` | M6 | `25/11/2026` |


## 4. Kiểm tra lại trong môi trường đóng gói repository (06/12/2026)

Lệnh được chạy lại trên bản ZIP hiện tại:

```bash
pytest -q
```

Kết quả: **77 passed, 1 failed**. Ca thất bại là `test_streamlit_app_headless_smoke`, nguyên nhân trực tiếp:
`ModuleNotFoundError: No module named 'streamlit'` trong môi trường kiểm tra này. Đây là thiếu dependency môi trường,
không phải bằng chứng cho thấy logic UI sai. `streamlit` đã được khai báo trong `requirements.txt`; cài đủ dependency
rồi chạy lại test để xác nhận.

Ngoài ra, `py_compile` trên `app/app.py` và script `scripts/audit_repo_readiness.py` đều xác nhận
các module cốt lõi (`video_io`, `face_detection`, `anti_spoof`, `deepfake`, `decision`, `pipeline`) có thể
import và cú pháp Streamlit hợp lệ. Kết quả hiện tại được lưu tại `results/repo_readiness_audit.json`.
Artifact cũ được đổi tên thành `results/m5_e2e_demo_verification_legacy.json` vì nội dung import/syntax
không còn khớp mã nguồn hiện tại. Audit tĩnh không thay thế chạy inference end-to-end; môi trường này
thiếu `transformers`, `facenet_pytorch` và `streamlit`, đồng thời ZIP không có video RTFS-800.

**UI-09:** vẫn chưa có kết quả kiểm thử thủ công, người thực hiện và ngày chạy. Không đánh dấu Pass khi chưa
thực hiện thao tác chặn quyền camera / Device ID không tồn tại.
