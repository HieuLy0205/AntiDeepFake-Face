# Slide Thuyết trình & Kịch bản Demo — AntiDeepFake-Face

**Đề tài 10 — Bài tập lớn Xử lý ảnh**  
**Người tổng hợp & trình bày phần UI/Demo:** M6 — Lý Trọng Hiếu  

---

## Slide 1: Trang bìa
- **Tiêu đề:** AntiDeepFake-Face: Hệ thống Phát hiện Gian lận Khuôn mặt
- **Phân loại 4+1 lớp:** `Real`, `Printed`, `On-screen`, `Deepfake`, `No_Face`
- **Nhóm thực hiện (6 thành viên):** M1 (Nguyễn Phông), M2 (Triệu Nguyễn Cát Tường), M3 (Khoa Phạm), M4 (Nguyễn Thanh Hảo), M5 (Lê Minh Thành; tích hợp luồng bởi Nguyễn Phông), M6 (Lý Trọng Hiếu).

---

## Slide 2: Bài toán & Động lực
- Xác thực khuôn mặt bị đe dọa bởi **2 lớp tấn công**:
  1. **Presentation Attack (Spoof):** Ảnh in giấy (`Printed`), phát lại qua màn hình (`On-screen`).
  2. **Digital Manipulation (`Deepfake`):** Khuôn mặt hoán đổi/sinh bằng AI.
- **Thách thức thực tế:** Cần hệ thống tích hợp gọn nhẹ chạy được trên **laptop CPU**, chuẩn hóa dữ liệu/giao diện, không lưu dữ liệu cá nhân người dùng.

---

## Slide 3: Kiến trúc Tổng thể & Hợp đồng Module
- Kiến trúc module hóa theo `src/schemas.py` (đóng băng sau Ngày 3):
  - **M3 (`video_io`, `face_detection`):** Đầu ra chuẩn 100% **RGB `uint8`**, crop `(224, 224, 3)`, nhiều mặt chọn mặt lớn nhất.
  - **M4 (`anti_spoof`):** MiniFASNet pretrained (hai mức: Real/Spoof → Printed/On-screen).
  - **M5 (`deepfake`):** Deepfake detector pretrained (GĐ 2, bật/tắt qua config).
  - **M1 (`decision`, `pipeline`):** Tổng hợp `N` frame + quy tắc ưu tiên **DD6**.
  - **M2 (`evaluation`):** Đo `APCER`, `BPCER`, `ACER`, `AUC`, Confusion Matrix.
  - **M6 (`app`, `tests`, `docs/report`):** Web App Streamlit, bộ kiểm thử & báo cáo.

---

## Slide 4: Quy tắc Quyết định Đa nhánh (DD6 & DD7)
- **Thứ tự ưu tiên DD6:**
  1. Không có khuôn mặt → `No_Face`
  2. Điểm spoof > `τ_s` → `Printed` hoặc `On-screen`
  3. Điểm deepfake > `τ_d` → `Deepfake`
  4. Còn lại → `Real` (nếu điểm sát ngưỡng → bật cảnh báo *"Kết quả chưa chắc chắn"*)
- **Tổng hợp nhiều frame (DD7):** Trung bình xác suất qua `N` frame (`N ∈ {1, 5, 10, 30}`) giúp giảm nhiễu đơn khung hình.

---

## Slide 5: Thiết kế Giao diện Web App (M6)
- **3 chế độ đầu vào:** Upload Ảnh (JPG/PNG), Upload Video ngắn, Webcam (`st.camera_input` + bộ đệm trượt / OpenCV).
- **Tương tác tham số:** Thanh trượt `N` frame, `sample_fps`, ngưỡng `τ_s`, `τ_d`, công tắc GĐ 2.
- **Trực quan hóa kết quả:** Bounding box + nhãn trên khung hình, thẻ kết luận, thanh xác suất 4 lớp, biểu đồ dòng thời gian nhãn theo frame, FPS & độ trễ.
- **An toàn & Minh bạch:** Luôn hiển thị banner giới hạn học thuật; 6 thông báo lỗi chuẩn hóa (Mục II.6); xóa ngay tệp tạm sau phiên xử lý (DD8).

---

## Slide 6: Kết quả Thực nghiệm GĐ 1 — Anti-Spoof (E1, E2, E3)
- **Phạm vi đánh giá hiện tại (`E1–E3`):** Chạy trên **tập con cân bằng $N = 60$ mẫu** (30 `Real`, 30 `Deepfake`, chia đều `val`/`test` trên `kaggle_ffpp`) do giới hạn thời gian và tài nguyên đánh giá toàn bộ tập dữ liệu.
- **Chỉ số tổng hợp trên tập con ($N = 60$):**
  - **Accuracy:** `0.8167` (`test`: `0.8333`, `val`: `0.8000`)
  - **APCER:** `0.0333` (1/30 mẫu `Deepfake` lọt) | **BPCER:** `0.2333` (7/30 mẫu `Real` lệch, chủ yếu sang `On-screen` 5/7 ca) | **ACER:** `0.1333`
  - **ROC-AUC:** `0.625`
- **Lưu ý minh bạch:** Đánh giá đầy đủ trên toàn bộ tập 3 lớp (`Real` / `Printed` / `On-screen`), ma trận nhầm lẫn 3×3 đầy đủ và đối chiếu chéo miền quy mô lớn chưa hoàn tất do thiếu thời gian thực nghiệm.

---

## Slide 7: Ảnh hưởng Số frame `N` & Nhánh Deepfake (E4, E5)
- **E4 (`N ∈ {1, 5, 10, 30}`):** Chưa hoàn tất khảo sát đầy đủ toàn bộ các mức `N` và vẽ đường cong `ACER–latency` do giới hạn thời gian và tài nguyên chạy thực nghiệm.
- **E5 (M5 `Real vs Deepfake`, tập `val` 240 video, 5 frame/video):**
  - `king1oo1/deepfake-model` dẫn đầu trên tập `val` với **ROC-AUC `0.6203`**, **EER `0.4194`**, **Accuracy `0.6333`** tại ngưỡng `0.50`.
  - Các mô hình còn lại trên tập `val`: `prithivMLmods/Deep-Fake-Detector-v2-Model` (`ROC-AUC = 0.5936`), `prithivMLmods/Deepfake-Detect-Siglip2` (`0.4819`), `dima806/deepfake_vs_real_image_detection` (`0.4306`).
  - *Lưu ý:* Đây là kết quả trên tập `val` (chưa phải `test` độc lập) và chưa có ma trận nhầm lẫn 4 lớp đầy đủ.

![So sánh ROC-AUC E5 trên tập validation](../../results/e5_val_roc_auc_comparison.png)

---

## Slide 8: Hiệu năng Hệ thống & Kiểm thử (E6 & Mục II.7)
- **E6 (CPU Performance & Kiểm chứng E2E):**
  - **Suy luận M5 trên CPU (`batch=1`):** đạt **11.37–15.00 FPS** (`66.66–87.93 ms/frame`), `batch=10` đạt **13.72–19.00 FPS**.
  - **Kiểm chứng E2E (`m5_e2e_demo_verification.json`):** đã chạy trên 5 kịch bản video ($N=10$), đạt `5/5` đúng kịch bản với `effective_e2e_fps` từ **3.23 đến 4.54 FPS** (`module_audit` `ready: true` cả 7 module).
  - *Lưu ý:* Đo đầy đủ mọi chế độ (ảnh đơn, video ngắn, webcam) và quét cấu hình phần cứng rộng hơn chưa hoàn tất do hạn chế thời gian và tài nguyên/máy tính.

![FPS suy luận M5 trên CPU, batch 1](../../results/m5_cpu_batch1_fps.png)
- **Kiểm thử (M6):** Repository ghi nhận **75/75 test** pass ở môi trường nhóm; khi kiểm tra lại trong môi trường đóng gói hiện tại ghi nhận **74 passed**, 1 test không chạy do thiếu dependency `streamlit`, và `UI-09` chưa có nhật ký thực thi.

---

## Slide 9: Kịch bản Demo Trực tiếp (Live Demo Script — M6)
1. **Bước 1 (Real):** Đưa khuôn mặt thật qua Webcam/Ảnh → hệ thống trả `Real`, độ tin cậy cao, giải thích thanh xác suất.
2. **Bước 2 (Printed & On-screen):** Đưa ảnh in giấy hoặc quay màn hình điện thoại → hệ thống bắt đúng `Printed` / `On-screen` nhờ ngữ cảnh viền mặt.
3. **Bước 3 (Video Deepfake):** Upload video deepfake ngắn (`N = 10`) → quan sát thanh tiến trình và **dòng thời gian nhãn theo frame**.
4. **Bước 4 (Edge Cases):** Thử ảnh 2 khuôn mặt (cảnh báo chọn mặt lớn nhất) và tệp hỏng (thông báo lỗi chuẩn II.6).

---

## Slide 10: Giới hạn Hệ thống
1. **Ưu tiên DD6:** Video Deepfake chiếu qua màn hình rồi quay lại sẽ bị gán **`On-screen`** (đúng bản chất tấn công vật lý qua màn hình nhưng hạn chế phân tách đồng thời).
2. **Lệch miền (Domain shift):** Nhạy với ánh sáng yếu, ngược sáng, độ phân giải webcam.
3. **Ngữ cảnh crop:** Camera quá sát làm mất viền giấy/màn hình giảm độ chính xác phân biệt `Printed`/`On-screen`.
4. **Giới hạn thời gian, tài nguyên/máy tính & CPU:** Thực nghiệm `E1–E3` mới chạy trên tập con `N = 60`, các quét mở rộng `E4–E6` chưa chạy đầy đủ do hạn chế thời gian và tài nguyên máy tính, đồng thời chạy đồng thời hai nhánh hoặc ở `N = 30` trên CPU làm giảm FPS.

---

## Slide 11: Hướng Phát triển Tương lai — NullSwap
- **Vấn đề:** Mô hình sinh Deepfake mới liên tục xuất hiện khiến bộ phát hiện thụ động dễ bị vượt qua.
- **Định hướng NullSwap:** Chuyển từ phát hiện thụ động sang **bảo vệ chủ động (Proactive Anti-Swapping)**:
  - Tạo nhiễu bảo vệ vô hình lên ảnh chân dung gốc trước khi công khai, làm mô hình hoán đổi khuôn mặt không trích xuất được đặc trưng danh tính (hoặc biến dạng rõ rệt).
  - Tích hợp thêm tab **"Bảo vệ ảnh (NullSwap)"** trực tiếp trên Streamlit App.
- **Cải tiến khác:** Xuất nhãn song song (Physical + Digital), đặc trưng thời gian/rPPG, tối ưu ONNX INT8.

---

## Slide 12: Tổng kết & Q&A
- Hoàn thành hệ thống tích hợp End-to-End **AntiDeepFake-Face** theo đúng quy ước kiến trúc 6 thành viên.
- Mã nguồn module hóa sạch, dễ thay thế model, kèm bộ kiểm thử tự động & tài liệu thực nghiệm minh bạch.
- **Cảm ơn Thầy/Cô và các bạn đã lắng nghe — Mời đặt câu hỏi!**
