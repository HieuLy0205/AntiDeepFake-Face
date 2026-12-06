# BÁO CÁO TỔNG KẾT ĐỀ TÀI 10 — ANTI-DEEPFAKE (FACE)

**Môn học:** Xử lý ảnh — Bài tập lớn  
**Thời gian thực hiện:** 7 ngày (triển khai song song theo lộ trình giai đoạn GĐ 0 – GĐ 3, bám sát cổng kiểm soát kỹ thuật)  
**Phiên bản:** `v1.3` (Hoàn chỉnh trọn vẹn các mục 1–7, gộp đủ cấu trúc dự án, số liệu thực nghiệm `E1–E3` trên tập con `N = 60`, benchmark M5 trên 240 video `val`, kiểm chứng E2E/CPU và xử lý minh bạch các phần `E4–E6` chưa hoàn tất do thời gian/tài nguyên máy)  
**Nhóm thực hiện (6 thành viên — đồng bộ theo Define & Design v2.0):**
- **M1 — Nguyễn Phông:** Integrator (`src/decision/`, `src/pipeline.py`, `configs/`)
- **M2 — Triệu Nguyễn Cát Tường:** Dữ liệu & Đánh giá (`src/evaluation/`, `data/`, `scripts/`, `results/`)
- **M3 — Khoa Phạm:** Lấy frame & Phát hiện mặt (`src/video_io/`, `src/face_detection/`)
- **M4 — Anti-spoof (Printed, On-screen) (`src/anti_spoof/`, `models/`):**
  - **M4.1 — Nguyễn Thanh Hảo:** Tích hợp model Anti-spoof pretrained (MiniFASNet / tương đương), chuẩn hóa crop tỉ lệ rộng (DD4) và wrapper `AntiSpoofModel.predict(crop)`
  - **M4.2 — Triệu Nguyễn Cát Tường:** Xử lý tách nhãn `Printed` và `On-screen` (mức 2), hiệu chỉnh ngưỡng $\tau_s$ trên tập xác thực (`val`) và đồng bộ chỉ số đánh giá 3 lớp
  - **M4.3 — Nguyễn Phông:** Tích hợp luồng Anti-spoof vào pipeline tổng thể, kiểm thử ghép nối và kiểm soát độ ổn định end-to-end
- **M5 — Lê Minh Thành:** Deepfake Detector (`src/deepfake/`, `docs/research/`)
- **M6 — Lý Trọng Hiếu:** UI/UX, Tester & Báo cáo (`app/`, `tests/`, `docs/report/`)

> **Lưu ý nguyên tắc trung thực khoa học (NFR07):** Mọi chỉ số định lượng trong báo cáo này đều được trích xuất trực tiếp từ các tệp kết quả đã chạy thực tế (`results/subset_e1_e3/`, `m5_val_benchmark.json`, `m5_val_predictions.csv`, `m5_e2e_demo_verification.json`). Các thực nghiệm chưa chạy đủ do giới hạn thời gian hoặc ràng buộc máy tính/CPU không được điền số liệu giả định mà được nêu rõ trạng thái, dữ liệu tham chiếu hiện có và lý do kỹ thuật.

---

## 1. Đặt vấn đề & Mục tiêu

Hệ thống xác thực khuôn mặt hiện đại thường đối mặt với hai nhóm tấn công chính:
1. **Tấn công trình diễn (Presentation Attack / Spoofing — GĐ 1):**
   - **Print attack (`Printed`):** Dùng ảnh in trên giấy đưa trước camera.
   - **Replay attack (`On-screen`):** Hiển thị ảnh hoặc video trên màn hình điện thoại, máy tính bảng, laptop rồi quay lại.
2. **Tấn công tổng hợp khuôn mặt (`Deepfake` — GĐ 2):** Hoán đổi khuôn mặt bằng mô hình sinh (`swap face`), bao gồm các họ như `InSwapper` và `UniFace` (có hoặc không kèm `face_enhancer`).

**Mục tiêu đề tài (O1–O6):** Xây dựng ứng dụng Web end-to-end (`AntiDeepFake-Face`) chạy trên CPU laptop ($\ge 5\text{ FPS}$ mục tiêu demo), tích hợp các mô hình pretrained theo lộ trình giai đoạn trong 7 ngày:
- **GĐ 0:** Chốt nhãn, đóng băng interface, khởi động thu thập dữ liệu nội bộ và trích lọc bản cắt 800 video từ `key0303/rtfs-10k` (`random_seed = 42`).
- **GĐ 1:** Hoàn thiện luồng phân loại 3 lớp `Real`, `Printed`, `On-screen` (+ `No_Face`) và đo thực nghiệm E1–E4.
- **GĐ 2:** Mở rộng nhánh `Deepfake` (có thể bật/tắt qua cấu hình) và đánh giá trên bản cắt 800 video `key0303/rtfs-10k` cùng dữ liệu kiểm thử.
- **GĐ 3:** Hoàn tất thực nghiệm E1–E6, phân tích chéo miền, ca sai điển hình và bàn giao báo cáo/demo.

---

## 2. Kiến trúc Hệ thống & Quy ước Interface

### 2.1 Luồng xử lý (Pipeline)
```text
Đầu vào (Ảnh / Video / Webcam)
  └─> [M3] video_io.load_source() / sample_frames() ────> list[np.ndarray] (RGB uint8)
        └─> [M3] face_detection.detect_face() / crop_face() ──> FaceInfo & Crop đa tỉ lệ (RGB uint8)
              ├──> [M4.1–M4.3] AntiSpoofModel.predict(crop_wide) ──> {real, printed, onscreen} (GĐ 1)
              └──> [M5] DeepfakeModel.predict(crop_face) ─────────> float p_fake (GĐ 2, bật/tắt qua config)
                    └─> [M1] decision.decide(frame_results, thresholds) ──> Verdict
                          ├──> [M2] evaluation.evaluate(predictions, labels) ──> results/
                          └──> [M6] app/app.py (Streamlit) ──> Bbox, Nhãn, Xác suất từng nhánh, Timeline, FPS
```

### 2.2 Quy ước đóng băng (Interface Freeze — sau GĐ 0)
- **Hệ màu & kiểu dữ liệu:** Thống nhất 100% `RGB` `np.uint8` ($H \times W \times 3$). Các model tự thực hiện bước resize và chuẩn hóa tiền xử lý riêng bên trong wrapper M4.1 và M5.
- **Crop đa tỉ lệ (DD4):** Nhánh Anti-Spoof sử dụng crop mở rộng để giữ ngữ cảnh viền giấy, khung màn hình và hiệu ứng moiré; nhánh Deepfake sử dụng crop vùng khuôn mặt chuẩn.
- **Tập nhãn chuẩn:** `"Real"`, `"Printed"`, `"On-screen"`, `"Deepfake"`, kèm trạng thái `"No_Face"` và cảnh báo `"Uncertain"` khi điểm sát ngưỡng.
- **Quy tắc quyết định DD6:**
  1. Không có khuôn mặt $\rightarrow$ `"No_Face"`.
  2. Điểm spoof vượt ngưỡng $\tau_s$ $\rightarrow$ `"Printed"` hoặc `"On-screen"` theo phân tách mức 2 (M4.2).
  3. Ngược lại, điểm `p_fake` vượt ngưỡng $\tau_d$ $\rightarrow$ `"Deepfake"`.
  4. Còn lại $\rightarrow$ `"Real"`. Các ca nằm trong vùng biên quanh ngưỡng được gắn cảnh báo *"Kết quả chưa chắc chắn"*.

---

## 3. Dữ liệu, Độ đo & Chính sách Bảo mật

- **Nguồn dữ liệu tự thu thập (GĐ 0–GĐ 1):** Các thành viên tự quay video/ảnh `Real`, `Printed` (ảnh in giấy) và `On-screen` (hiển thị trên điện thoại, máy tính bảng, laptop) trên nhiều thiết bị và điều kiện ánh sáng, có sự đồng ý đầy đủ (NFR05).
- **Nguồn dữ liệu Deepfake công khai (`key0303/rtfs-10k`):**
  - Nguồn gốc: Hugging Face [`key0303/rtfs-10k`](https://huggingface.co/datasets/key0303/rtfs-10k) (giấy phép `CC-BY-SA-4.0`, kịch bản video-call).
  - **Cấu trúc bản cắt 800 video phục vụ nhánh M5:** Trích lọc cố định với `random_seed = 42` qua script `make_subset_local.py` (lưu mẫu tại `data_sampled/`, loại trừ khỏi Git qua `.gitignore`), gồm **200** video gốc (`Real`), **300** video tạo bởi **`inswapper`** (`Deepfake`), và **300** video tạo bởi **`uniface`** (`Deepfake`).
- **Tập con đánh giá pipeline `E1–E3` (`data/metadata_subset.csv`, $N = 60$):** Tập con cân bằng gồm `30` mẫu `Real` và `30` mẫu `Deepfake`, chia đều trên cả hai split `val` và `test` từ nguồn `kaggle_ffpp`, phục vụ chạy thực nghiệm pipeline end-to-end trong điều kiện tài nguyên CPU cục bộ.
- **Tập benchmark nhánh M5 (`m5_val_benchmark.json` & `m5_val_predictions.csv`):** Đánh giá độc lập 4 mô hình deepfake pretrained trên tập `val` gồm `240` video (`60` `Real` và `180` `Deepfake`, chia đều `90` `InSwapper` và `90` `UniFace`), trích `5` khung hình mỗi video (`frames_per_video = 5`).
- **Quản lý metadata & chia tập chống rò rỉ dữ liệu:** Lưu tại `data/metadata.csv` (ghi rõ `filename`, nhãn, mã người/nguồn, thiết bị, ánh sáng, nguồn dữ liệu và split); chia `val` và `test` theo **video gốc / danh tính (`subject/source-disjoint`)**, không chia theo frame.
- **Các độ đo đánh giá định lượng:**
  - `Accuracy`: Tỷ lệ dự đoán đúng trên tổng số mẫu.
  - `APCER` (Attack Presentation Classification Error Rate): Tỷ lệ mẫu giả mạo (`Deepfake` / spoof) bị nhận nhầm thành thật (`Real`).
  - `BPCER` (Bona Fide Presentation Classification Error Rate): Tỷ lệ mẫu thật (`Real`) bị từ chối hoặc nhận nhầm thành giả mạo.
  - `ACER`:
    $$\text{ACER} = \frac{\text{APCER} + \text{BPCER}}{2}$$
  - `ROC-AUC`, `PR-AUC`, `EER` và thông lượng/độ trễ (`ms`, `FPS`).
- **Bảo mật dữ liệu người dùng (DD8, NFR04):** Không đưa dữ liệu cá nhân thô hay thư mục video nặng lên GitHub; Web App xử lý hoàn toàn trong RAM phiên làm việc và không lưu trữ ảnh/video người dùng sau phiên.

---

## 4. Triển khai Giao diện & Kiểm thử (M6)

- **Web App Streamlit (`app/app.py`, `app/components/`, `app/assets/`):**
  - 3 chế độ đầu vào: Upload ảnh (`.jpg`, `.png`), Upload video ngắn (giới hạn dung lượng & độ dài), và Webcam (bộ đệm trượt giữ $N$ frame gần nhất).
  - Thanh điều chỉnh trực tiếp số frame tổng hợp $N \in \{1..30\}$ (mốc đối chứng $\{1, 5, 10, 30\}$), tần suất lấy mẫu, ngưỡng quyết định $\tau_s$, $\tau_d$ và bật/tắt nhánh GĐ 2.
  - Hiển thị khung hình có bounding box + nhãn, thẻ kết luận, điểm xác suất từng nhánh, dòng thời gian nhãn theo frame, FPS/độ trễ và banner giới hạn học thuật.
  - Chuẩn hóa đủ 6 thông báo lỗi/cảnh báo người dùng theo Mục II.6 (tệp sai định dạng, video quá dài/lớn, không thấy mặt, nhiều mặt — chọn mặt lớn nhất, lỗi truy cập webcam, điểm sát ngưỡng).
- **Kiểm thử (`tests/` & `module_audit`):** Unit test độc lập cho các module (`video_io`, `face_detection`, `anti_spoof`, `deepfake`, `decision`, `evaluation`), kiểm thử tích hợp end-to-end cho `run_pipeline` và kiểm thử giao diện theo kịch bản. Ở lượt kiểm tra sẵn sàng (`module_audit`), cả 7 thành phần cốt lõi đều đạt `ready = true`: `M3_video_io`, `M3_face_detection`, `M4_anti_spoof`, `M5_deepfake`, `M1_decision`, `M1_pipeline`, và cú pháp `M6_streamlit_app` (`app/app.py`).

---

## 5. Tổng hợp Kết quả Thực nghiệm (E1–E6)

> **Lưu ý tách bạch phạm vi số liệu:** Kết quả `E1–E3` dưới đây đo trên tập con cân bằng `N = 60` (`results/subset_e1_e3/`). Các số liệu benchmark 240 video (`m5_val_benchmark.json`, `m5_val_predictions.csv`) và kiểm chứng 5 video E2E / CPU (`m5_e2e_demo_verification.json`) thuộc nhánh M5/kiểm chứng độc lập, không gộp chung trực tiếp vào bảng $N = 60$. Các mục `E4–E6` chưa chạy đủ do thiếu thời gian hoặc vướng vấn đề máy tính/tài nguyên CPU được ghi chú rõ trạng thái và sử dụng các số liệu tham chiếu thực tế sẵn có.

### 5.1 E1 & E2 — Kết quả Pipeline trên Tập con Cân bằng ($N = 60$, `results/subset_e1_e3/`)
- **Thiết lập:** Chạy toàn bộ pipeline trên `data/metadata_subset.csv` (`30` `Real`, `30` `Deepfake`, chia đều `val`/`test` trên nguồn `kaggle_ffpp`), hoàn tất trong `1001.93 s`, độ trễ trung bình `16697.77 ms/mẫu`.
- **Kết quả tổng thể E1 ($N = 60$):**
  - Ngưỡng $\tau_s$ tối ưu (chọn trên `val`): Chưa chốt giá trị $\tau_s$ riêng lẻ tách biệt trong bản tóm tắt hiện hành.
  - `Accuracy`: `0.8167` (`49/60` mẫu đúng)
  - `APCER`: `0.0333` (`1/30` mẫu `Deepfake` bị dự đoán nhầm thành `Real`)
  - `BPCER`: `0.2333` (`7/30` mẫu `Real` bị dự đoán nhầm sang nhóm giả mạo)
  - `ACER`: `0.1333`
  - `AUC`: `0.6250`
- **Phân tích lỗi & phân bố lệch trên $N = 60$:**
  - Nhóm `Deepfake` (`30` mẫu): `29/30` mẫu đúng (`APCER = 0.0333`), chỉ lọt `1` mẫu sang `Real`.
  - Nhóm `Real` (`30` mẫu): `23/30` mẫu đúng, `7/30` mẫu bị dự đoán nhầm (`BPCER = 0.2333`), trong đó `5` mẫu lệch sang `On-screen` và `2` mẫu lệch sang `Printed`.
- **Ma trận nhầm lẫn trên tập con $N = 60$ (đối chiếu E2):**

| Nhãn thật \ Dự đoán | `Real` | `Printed` | `On-screen` | Tổng mẫu | Recall từng lớp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Real`** | `23` | `2` | `5` | `30` | `0.7667` |
| **`Printed`** | *Không có trong tập con `metadata_subset.csv` (chỉ có `Real` & `Deepfake`)* | — | — | — | — |
| **`On-screen`** | *Không có trong tập con `metadata_subset.csv` (chỉ có `Real` & `Deepfake`)* | — | — | — | — |

- **Nhận xét E1–E2:** Trên tập con 60 mẫu (`kaggle_ffpp`), hệ thống bắt `Deepfake` khá chặt (`APCER = 0.0333`), nhưng `BPCER = 0.2333` cho thấy người thật vẫn có xu hướng bị nghi ngờ là trình chiếu lại (đặc biệt sang `On-screen` với 5/7 ca lệch), phản ánh độ nhạy ngưỡng anti-spoof và đặc trưng khung hình/ánh sáng. Các lớp `Printed` và `On-screen` tự thu thập chưa được đưa vào chung lượt chạy tập con `N = 60` này.

---

### 5.2 E3 — Đối chiếu theo Split (`test` vs `val`) và Theo Nhãn (`Real` vs `Deepfake`) trên Tập con $N = 60$
- **Thiết lập:** Đối chiếu kết quả `E1–E3` theo phân chia `test` / `val` và theo lớp nhãn trên `data/metadata_subset.csv`.

| Phân nhóm đánh giá ($N = 60$) | Số mẫu | `Accuracy` | `APCER` | `BPCER` | `ACER` | Ghi chú chính |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Split `test` (E2)** | `30` | `0.8333` | `0.0000` | `0.2000` | `0.1000` | Không lọt mẫu `Deepfake` nào (`APCER = 0`), lỗi chủ yếu ở `Real` (`20%`) |
| **Split `val` (E2)** | `30` | `0.8000` | `0.0667` | `0.2667` | `0.1667` | Có `2` mẫu `Deepfake` lọt và `BPCER` cao hơn `test` |

- **Hiệu năng theo nhãn (E3):** Nhãn `Deepfake` đạt `exact_match_rate = 0.8667`, cao hơn so với nhãn `Real` đạt `0.7667`.
- **Kiểm tra chéo miền mở rộng (Dataset công khai vs Tự thu thập):**

| Nguồn dữ liệu / Thiết bị / Điều kiện sáng | Số mẫu | APCER | BPCER | ACER | Trạng thái / Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Tập con `kaggle_ffpp` (`metadata_subset.csv`, `val`+`test`) | `60` | `0.0333` | `0.2333` | `0.1333` | Đã chạy E1–E3; `BPCER` thiên về `On-screen` (5/7 ca) |
| Tập `val` `rtfs-10k` (nhánh M5 độc lập, 5 frame/video) | `240` | Xem bảng E5 | Xem bảng E5 | Xem bảng E5 | Đã có benchmark 4 model M5 (`ROC-AUC` cao nhất `0.6203`) |
| Tự thu thập — Webcam laptop / Camera điện thoại / Ánh sáng | — | *Chưa chạy* | *Chưa chạy* | *Chưa chạy* | Chưa hoàn tất lượt đo chéo miền đầy đủ do thiếu thời gian/tài nguyên |

---

### 5.3 E4 — Ảnh hưởng của Số frame Tổng hợp $N \in \{1, 5, 10, 30\}$
- **Trạng thái thực nghiệm:** **Chưa chạy đủ quét 4 mốc** $N \in \{1, 5, 10, 30\}$ **trên cùng một tập pipeline thống nhất** do giới hạn thời gian và chi phí tính toán khi lặp lại nhiều lần suy luận video trên máy cục bộ.
- **Đánh đổi lý thuyết & dữ liệu tham chiếu hiện có:**
  - Về nguyên lý, tăng $N$ giúp làm mượt dự đoán qua các frame (giảm nhiễu nhất thời do chớp mắt, chuyển động nhanh hoặc lóa sáng đơn khung hình), nhưng làm tăng tổng thời gian xử lý và độ trễ phản hồi trên CPU.
  - Hiện có dữ liệu tham chiếu rời rạc theo từng bối cảnh: mốc `5 frame/video` từ benchmark nhánh M5 trên `240` video `val` (mất `65.38–85.89 s` cho 240 video tùy model) và mốc `10 frame/video` từ kiểm chứng E2E trên `5` video (`2.20–3.10 s/video`, `effective_e2e_fps = 3.23–4.54`).

| Số frame $N$ | ACER (GĐ 1) | Accuracy (4 lớp) | Độ trễ trung bình / video (s) | Trạng thái & nhận xét |
| :---: | :---: | :---: | :---: | :--- |
| `N = 1` | *Chưa chạy* | *Chưa chạy* | *Chưa chạy* | Chưa thực hiện quét $N=1$ do hạn chế thời gian; nhạy với nhiễu đơn frame |
| `N = 5` | *Chưa chạy* | *Chưa chạy* | *Chưa chạy* | Có số liệu benchmark M5 riêng (`240` video `val`, 5 frame/video ở Mục 5.4) |
| `N = 10` | *Chưa chạy* | *Chưa chạy* | `2.20–3.10` (5 video E2E) | Có kiểm chứng 5 video E2E (`m5_e2e_demo_verification.json`); chưa chạy toàn bộ tập |
| `N = 30` | *Chưa chạy* | *Chưa chạy* | *Chưa chạy* | Bỏ qua do thời gian chạy dài và giới hạn tài nguyên máy tính khi thử nghiệm |

---

### 5.4 E5 — Benchmark Nhánh Deepfake (M5 trên Tập `val` 240 Video, 5 Frame/Video) & Hệ thống 4 Lớp
- **Thiết lập:** Benchmark độc lập 4 mô hình deepfake pretrained trên tập `val` (`240` video: `60` `Real`, `180` `Deepfake` chia đều `90` `InSwapper` + `90` `UniFace`; trích `5` frame/video).

| Mô hình (`model_id`) | Tham số | `ROC-AUC` (CI 95%) | `PR-AUC` | `EER` | Ngưỡng $\tau$ (`val`) | Tại `0.50` (`Acc` / `APCER` / `BPCER` / `ACER`) | Tại $\tau$ (`Acc` / `APCER` / `BPCER` / `ACER`) | Thời gian `240` video |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| `king1oo1/deepfake-model` | `92.89M` | `0.6203` (`0.5391–0.7033`) | `0.8310` | `0.4194` | `0.5935` | `0.6333` / `0.2778` / `0.6333` / `0.4556` | `0.6417` / `0.3333` / `0.4333` / `0.3833` | `84.89 s` (load `0.06 s`) |
| `prithivMLmods/Deep-Fake-Detector-v2-Model` | `85.80M` | `0.5936` (`0.5128–0.6678`) | `0.8302` | `0.4667` | `0.6376` | `0.5375` / `0.4889` / `0.3833` / `0.4361` | `0.4583` / `0.6889` / `0.1000` / `0.3944` | `65.38 s` (load `1.13 s`) |
| `prithivMLmods/Deepfake-Detect-Siglip2` | `92.89M` | `0.4819` (`0.3955–0.5649`) | `0.7465` | `0.5417` | `0.0000` | `0.2958` / `0.9111` / `0.0833` / `0.4972` | `0.6708` / `0.1889` / `0.7500` / `0.4694` | `85.89 s` (load `0.21 s`) |
| `dima806/deepfake_vs_real_image_detection` | `85.80M` | `0.4306` (`0.3530–0.5117`) | `0.7198` | `0.4806` | `0.7814` | `0.5083` / `0.4222` / `0.7000` / `0.5611` | `0.5000` / `0.5278` / `0.4167` / `0.4722` | `72.07 s` (load `0.06 s`) |

- **Phân tích theo lát cắt (`generator`, `face_enhancer`, ánh sáng, giới tính):**
  - **Theo generator:** `king1oo1/deepfake-model` mạnh hơn trên `UniFace` (`real_vs_uniface_all`: `ROC-AUC = 0.7128`, `ACER = 0.3222`, `recall_fake = 0.7889`) so với `InSwapper` (`real_vs_inswapper_all`: `ROC-AUC = 0.5278`, `ACER = 0.4500`). Ngược lại, `prithivMLmods/Deep-Fake-Detector-v2-Model` phân tách `InSwapper` tốt hơn (`real_vs_inswapper_all`: `ROC-AUC = 0.6683`, lên `0.7173` khi `no_enhancer`), nhưng yếu trên `UniFace` (`ROC-AUC = 0.5189`).
  - **Tác động của `face_enhancer`:** Khi bật enhancer, `king1oo1/deepfake-model` tăng trên `UniFace` (`ROC-AUC` từ `0.6937` lên `0.7653`, `ACER` giảm từ `0.3379` xuống `0.2792`), còn `Deep-Fake-Detector-v2-Model` giảm trên `InSwapper` (`ROC-AUC` từ `0.7173` xuống `0.5949`, `ACER` tăng từ `0.3185` lên `0.4389`).
  - **Ánh sáng & giới tính:** Trên `lighting_dark` (32 mẫu), `king1oo1/deepfake-model` đạt `ACER = 0.2514` (`APCER = 0.3600`, `BPCER = 0.1429`), trong khi `Deepfake-Detect-Siglip2` gặp `BPCER = 1.0000`. Về giới tính, `dima806` chênh khá rõ giữa `gender_man` (`ACER = 0.3853`) và `gender_woman` (`ACER = 0.5599`), còn `king1oo1` ổn định hơn (`0.3656` so với `0.4110`).
  - **Dao động giữa các frame (`fake_prob_std` trong `m5_val_predictions.csv`):** Nhiều video có độ lệch chuẩn qua 5 frame ở mức `0.20–0.32`, cho thấy dự đoán rời rạc theo từng ảnh dễ biến động khi chuyển động hoặc thay đổi ánh sáng/biểu cảm.
- **Trạng thái đánh giá 4 lớp & phân tích ca sai:** Lượt đánh giá tổng hợp 4 lớp (`Real`, `Printed`, `On-screen`, `Deepfake`) trên tập chung đầy đủ chưa hoàn tất do hạn chế thời gian và tài nguyên máy; hiện nhóm đã có phân tích lỗi chi tiết trên tập con `N = 60` (`BPCER = 0.2333`, 5/7 ca `Real` lệch sang `On-screen`) và biến thiên theo từng slice/frame của nhánh M5.

---

### 5.5 E6 — Hiệu năng Vận hành trên CPU Laptop & Kiểm chứng E2E
- **Trạng thái thực nghiệm & môi trường máy:** Việc đo đủ mọi chế độ ứng dụng (ảnh đơn, video ngắn, webcam trực tiếp) trên cùng một cấu hình chuẩn chưa hoàn tất đầy đủ do giới hạn thời gian và vướng mắc hiệu năng/tài nguyên khi chạy liên tục trên CPU máy cá nhân. Tuy nhiên, nhóm đã có số liệu đo thực tế từ benchmark M5 và bản kiểm chứng E2E.
- **Tốc độ suy luận thuần mô hình trên CPU (từ benchmark 240 video của M5):**
  - `prithivMLmods/Deep-Fake-Detector-v2-Model`: `66.66 ms` (`15.00 FPS`) ở batch 1; `52.64 ms/frame` (`19.00 FPS`) ở batch 10.
  - `dima806/deepfake_vs_real_image_detection`: `74.18 ms` (`13.48 FPS`) ở batch 1; `62.94 ms/frame` (`15.89 FPS`) ở batch 10.
  - `prithivMLmods/Deepfake-Detect-Siglip2`: `79.28 ms` (`12.61 FPS`) ở batch 1; `62.82 ms/frame` (`15.92 FPS`) ở batch 10.
  - `king1oo1/deepfake-model`: `87.93 ms` (`11.37 FPS`) ở batch 1; `72.87 ms/frame` (`13.72 FPS`) ở batch 10.
- **Tốc độ CPU các cấu hình fine-tuned / ensemble (`cpu_benchmarks` trong kiểm chứng M5):** Chỉ `finetuned_efficientnet_b0` đạt `13.05 FPS` (`76.61 ms`) ở batch 1 và `8.91 FPS` (`112.22 ms/frame`) ở batch 10; các cấu hình nặng hơn đạt `2.32 FPS` (`batch 1`) / `2.90 FPS` (`batch 10`) với `finetuned_siglip2`, `1.68 FPS` / `3.86 FPS` với `finetuned_vit`, và `1.47 FPS` / `2.97 FPS` với `finetuned_ensemble_50_50`.
- **Kiểm chứng End-to-End trên 5 video ($N = 10$ frame):** Đúng cả `5/5` kịch bản (`rtfs_original_0006` là `Real`, cùng 4 mẫu `Deepfake` gồm `rtfs_inswapper_0002`, `rtfs_inswapper_0005`, `rtfs_uniface_0001`, `rtfs_uniface_0026`), tổng thời gian `2.20–3.10 s` (`effective_e2e_fps` từ `3.23` đến `4.54 FPS`). Thời gian dồn chủ yếu vào `ms_m5_deepfake` (`~1622.6–2002.7 ms`) và `ms_face_det` (`~333.8–759.5 ms`), tiếp đến là `ms_video_io` (`~190.0–502.1 ms`) và `ms_ui_render` (`~5.0–41.1 ms`); mẫu `rtfs_inswapper_0002` dự đoán đúng `Deepfake` nhưng có kèm cảnh báo độ tin cậy chưa chắc chắn.

| Chế độ đầu vào | Cấu hình chạy | Số frame $N$ | FPS trung bình | Độ trễ / frame (ms) | Trạng thái & đánh giá mục tiêu ($\ge 5\text{ FPS}$) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Ảnh đơn (`JPG/PNG`) | GĐ 1 + GĐ 2 | `1` | *Chưa đo riêng* | *Chưa đo riêng* | Chưa hoàn tất đo riêng chế độ ảnh đơn do thiếu thời gian |
| Video ngắn | Chỉ GĐ 1 (Anti-spoof) | `10` | *Chưa đo riêng* | *Chưa đo riêng* | Chưa hoàn tất đo riêng cấu hình chỉ chạy GĐ 1 |
| Video ngắn | GĐ 1 + GĐ 2 (Đầy đủ) | `10` | `3.23–4.54` (5 mẫu E2E) | *Chưa tách riêng/frame* | Chưa đạt mốc $\ge 5\text{ FPS}$ trên 5 mẫu kiểm chứng E2E của M5 |
| Webcam trực tiếp | Bộ đệm trượt | `5` / `10` | *Chưa đo đủ* | *Chưa đo đủ* | Chưa hoàn tất đo liên tục webcam do giới hạn thời gian/máy tính |

---

## 6. Giới hạn Hệ thống (System Limitations)

1. **Thứ tự ưu tiên khi Deepfake phát qua màn hình (Quy tắc DD6):**
   - Nhánh Anti-Spoof luôn chạy ưu tiên trước nhánh Deepfake. Nếu video Deepfake được phát trên màn hình điện thoại/máy tính rồi đưa vào webcam, hệ thống sẽ bắt đặc trưng viền màn hình / moiré và gán nhãn **`On-screen`** thay vì **`Deepfake`**. Đây là hành vi hợp lý về mặt vật lý tại điểm thu camera, nhưng cần nêu rõ trong báo cáo và kịch bản demo.
2. **Độ nhạy với độ lệch miền (Domain Shift):**
   - Hiệu năng các model pretrained thay đổi khi chuyển từ dữ liệu chuẩn sang camera webcam thực tế, điều kiện thiếu sáng/ngược sáng hoặc video bị nén mạnh.
3. **Phụ thuộc vùng biên khuôn mặt (DD4):**
   - Khi người dùng đưa mặt quá sát camera làm mất phần viền giấy hoặc khung màn hình, khả năng phân tách giữa `Printed` và `On-screen` giảm rõ rệt.
4. **Giới hạn quỹ thời gian, tài nguyên máy tính/CPU và phạm vi tập con đánh giá:**
   - Do giới hạn thời gian 7 ngày và ràng buộc tài nguyên/hiệu năng máy tính khi chạy suy luận trên CPU, thực nghiệm pipeline `E1–E3` hiện mới hoàn tất trên tập con cân bằng `N = 60` (`1001.93 s`), trong khi các lượt đo mở rộng `E4–E6` (quét $N \in \{1, 5, 10, 30\}$, đánh giá 4 lớp đầy đủ và đo đủ mọi chế độ đầu vào/webcam) chưa chạy hoàn chỉnh. Nhánh Deepfake được xây dựng trên bản cắt 800 video (`200` gốc + `300` `inswapper` + `300` `uniface`, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k`, chưa bao quát mặt nạ 3D hay các generator ngoài hai họ trên, và tốc độ E2E trên CPU hiện mới đạt `3.23–4.54 FPS` ở 5 mẫu kiểm chứng ($N = 10$).

---

## 7. Hướng Phát triển Tương lai — NullSwap & Mở rộng Hệ thống

Bên cạnh hướng phát hiện thụ động (passive detection) đã triển khai, nhóm đề xuất hướng mở rộng tiếp theo gắn với bài báo **NullSwap** (`arXiv:2503.18678`) và tối ưu hệ thống:

1. **Tích hợp phòng vệ chủ động theo hướng NullSwap (Proactive Anti-Swapping):**
   - **Bối cảnh:** Khi các mô hình hoán đổi khuôn mặt ngày càng tinh vi, phát hiện hậu kiểm dễ gặp khó khăn trước các generator chưa từng thấy.
   - **Hướng triển khai:** Bổ sung tab **"Bảo vệ ảnh trước Deepfake (NullSwap)"** trên Web App Streamlit (M6), cho phép người dùng nhúng nhiễu bảo vệ vô hình vào ảnh chân dung trước khi đăng tải công khai, làm triệt tiêu hoặc biến dạng đặc trưng danh tính nếu ảnh bị đưa vào mô hình face-swap.
2. **Đầu ra đa nhánh song song (Hierarchical / Multi-label Output):**
   - Hiển thị đồng thời trạng thái vật lý (`Real` / `Printed` / `On-screen`) và trạng thái nội dung số (`Authentic` / `Deepfake`) để nhận diện được cả tình huống video deepfake phát lại qua màn hình.
3. **Khai thác nhất quán thời gian & tín hiệu sinh học (Temporal & rPPG):**
   - Kết hợp đặc trưng chuyển động vi mô, nhịp chớp mắt và tín hiệu rPPG trên chuỗi $N$ frame thay vì chỉ trung bình xác suất từng frame.
4. **Tối ưu hóa mô hình (ONNX Runtime / INT8 Quantization):**
   - Lượng tử hóa các mạng phát hiện mặt, Anti-Spoof và Deepfake sang ONNX INT8 để tăng tốc độ suy luận trên CPU laptop.
