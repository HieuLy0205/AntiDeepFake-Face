# BÀI TẬP LỚN XỬ LÝ ẢNH — TÀI LIỆU DESIGN (PHẦN II — THIẾT KẾ GIẢI PHÁP)
## Web App phát hiện gian lận khuôn mặt: ảnh in, ảnh trên màn hình, deepfake

Tài liệu trả lời cho câu hỏi “Làm như thế nào”: kiến trúc, module, dữ liệu, giao diện, kiểm thử và phân bổ triển khai trong quỹ thời gian 7 ngày.

| Thông tin | Chi tiết |
| :--- | :--- |
| **Môn học** | Xử lý ảnh — Bài tập lớn |
| **Nhóm thực hiện** | 6 sinh viên (Nguyễn Phông, Triệu Nguyễn Cát Tường, Khoa Phạm, Nguyễn Thanh Hảo, Lê Minh Thành, Lý Trọng Hiếu) |
| **Thời gian thực hiện** | 7 ngày (triển khai song song theo lộ trình giai đoạn, không gắn mốc ngày cụ thể cho từng giai đoạn) |
| **Hướng thực hiện** | End-to-end, tích hợp model pretrained (integrated), triển khai tuần tự theo giai đoạn |
| **Nguồn dataset Deepfake** | `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k), `CC-BY-SA-4.0`) — bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) phục vụ nhánh Deepfake (M5) |
| **Phiên bản** | 2.0 — Cập nhật cơ cấu 800 video (200 gốc, 300 inswapper, 300 uniface, `seed = 42`) từ `key0303/rtfs-10k` |

---

## II.1 Nguyên tắc thiết kế

* **Module hoá:** Mỗi module nằm trong một thư mục độc lập, giao tiếp qua interface cố định (Mục II.4); có thể thay đổi model bên trong wrapper mà không sửa module khác.
* **Quy ước dữ liệu thống nhất:** Frame và crop truyền giữa các module đều là ảnh RGB uint8 ($H \times W \times 3$); mỗi model tự thực hiện bước chuẩn hóa tiền xử lý riêng bên trong wrapper.
* **Triển khai theo giai đoạn:** Hoàn thiện luồng GĐ 1 (`Real` / `Printed` / `On-screen`) trước khi bật nhánh deepfake ở GĐ 2; nhánh deepfake có thể bật/tắt linh hoạt bằng file cấu hình.
* **Bảo mật & Hiệu năng:** Không lưu dữ liệu người dùng sau phiên làm việc; model được nạp một lần và cache trong bộ nhớ.
* **Trung thực khoa học (NFR07):** Mọi chỉ số đánh giá đều xuất trực tiếp từ mã nguồn chạy trên dữ liệu thật, kèm ghi nhận rõ bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k`.

---

## II.2 Kiến trúc tổng thể

| Tầng | Công nghệ | Nhiệm vụ |
| :--- | :--- | :--- |
| **Presentation** | Streamlit | Chọn chế độ đầu vào, hiển thị khung mặt, nhãn, điểm từng nhánh và dòng thời gian. |
| **Video I/O** | OpenCV | Đọc ảnh, video, webcam; kiểm tra hợp lệ và lấy mẫu frame. |
| **Face Detection** | Model pretrained (MTCNN hoặc YuNet) | Xác định khuôn mặt chính và thực hiện crop đa tỉ lệ. |
| **Anti-spoof (GĐ 1)** | MiniFASNet (Silent-Face-Anti-Spoofing) / phân loại 2 mức | Phân loại `Real`, `Printed`, `On-screen` cho từng frame. |
| **Deepfake (GĐ 2)** | Deepfake detector pretrained | Phân loại `Real` hoặc `Fake` cho từng frame (đánh giá trên bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k` và mẫu thử). |
| **Decision** | Python | Tổng hợp xác suất nhiều frame, áp ngưỡng và xuất nhãn cuối cùng. |
| **Evaluation** | NumPy, scikit-learn | Tính Confusion matrix, APCER, BPCER, ACER, AUC, EER và FPS. |

* **Mô tả kiến trúc:** Hệ thống theo kiến trúc tích hợp gọn nhẹ chạy trên CPU laptop: Đầu vào (`Streamlit`/`OpenCV`) $\rightarrow$ Lấy mẫu frame $\rightarrow$ Phát hiện & Crop mặt $\rightarrow$ Chạy Anti-Spoof (GĐ 1) và Deepfake Detector (GĐ 2) $\rightarrow$ Bộ quyết định tổng hợp $\rightarrow$ Hiển thị kết quả & Đánh giá Offline.

---

## II.3 Luồng xử lý và các quyết định kỹ thuật

| Bước | Tên bước | Xử lý và dữ liệu |
| :---: | :--- | :--- |
| **1** | Đầu vào | Ảnh (`JPG`/`PNG`), video ngắn (giới hạn độ dài/dung lượng), hoặc luồng webcam. |
| **2** | Lấy frame | Video: lấy mỗi $k$ frame, tối đa $M$ frame. Webcam: bộ đệm trượt giữ $N$ frame gần nhất. Ảnh: 1 frame. |
| **3** | Phát hiện mặt | Mỗi frame trả bounding box và độ tin cậy. 0 mặt: bỏ qua frame. Nhiều mặt: chọn mặt lớn nhất. |
| **4** | Crop đa tỉ lệ | Crop theo tỉ lệ từng model yêu cầu (anti-spoof crop rộng gồm cả viền giấy/màn hình), sau đó resize. |
| **5A** | Anti-spoof (GĐ 1) | Mỗi frame trả xác suất `{Real, Printed, On-screen}`. |
| **5B** | Deepfake (GĐ 2) | Mỗi frame trả xác suất Fake ($p_{\text{fake}}$). |
| **6** | Quyết định | Tổng hợp xác suất qua $N$ frame, áp quy tắc ngưỡng, xuất nhãn cuối và độ tin cậy. |
| **7** | Hiển thị | Vẽ bounding box, nhãn kết luận, điểm từng nhánh, dòng thời gian theo frame và FPS. |

### Các quyết định kỹ thuật đề xuất (DD1 – DD8)

| ID | Quyết định | Nội dung và lý do |
| :---: | :--- | :--- |
| **DD1** | Lấy frame | Video lấy khoảng 5 frame/giây, tối đa khoảng 30 frame mỗi lượt phân tích; webcam dùng bộ đệm trượt. |
| **DD2** | Phát hiện mặt | Chọn một model pretrained nhẹ (`MTCNN` hoặc `YuNet` trong OpenCV) sau khi đối chiếu tốc độ và độ ổn định ở GĐ 0. |
| **DD3** | Anti-spoof hai mức | Mức 1: tách `Real` và `Spoof` bằng MiniFASNet pretrained. Mức 2: tách `Printed` và `On-screen` bằng model Live/Print/Replay hoặc tinh chỉnh lớp cuối trên dữ liệu tự thu thập. |
| **DD4** | Crop đa tỉ lệ | Anti-spoof cần ngữ cảnh quanh mặt (viền giấy, khung màn hình, hiệu ứng moiré) nên crop rộng hơn vùng mặt thuần túy. |
| **DD5** | Deepfake detector | Dùng model pretrained chạy trên crop mặt từng frame; đánh giá trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k)), tích hợp ở GĐ 2. |
| **DD6** | Quy tắc quyết định | (1) Không có mặt $\rightarrow$ “không có mặt”. (2) Điểm spoof vượt $\tau_s$ $\rightarrow$ trả `Printed` hoặc `On-screen` theo mức 2. (3) Ngược lại, điểm fake vượt $\tau_d$ $\rightarrow$ trả `Deepfake`. (4) Còn lại $\rightarrow$ `Real`. Điểm sát ngưỡng $\rightarrow$ “không chắc chắn”. |
| **DD7** | Tổng hợp nhiều frame | Lấy trung bình xác suất (hoặc bỏ phiếu đa số) trên $N$ frame; đối chứng với 1 frame ở thí nghiệm E4. |
| **DD8** | Dữ liệu và model | Không dùng database; ảnh xử lý trong RAM phiên làm việc; model nạp một lần bằng cache của Streamlit. |

---

## II.4 Thiết kế module và hợp đồng giao tiếp (Interface)

| Module | Mục đích | Công nghệ | Đầu vào | Đầu ra | Kiểm thử |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `video_io` | Đọc nguồn, lấy frame | OpenCV | Ảnh, video, webcam | List frame RGB | Video ngắn, file hỏng |
| `face_detection` | Tìm và crop mặt | MTCNN / YuNet | Frame RGB | `FaceInfo`, các crop | 0, 1, nhiều mặt |
| `anti_spoof` | Real / Printed / On-screen | PyTorch / ONNX | Crop rộng | Dict xác suất 3 lớp | Mẫu thật, ảnh in, màn hình |
| `deepfake` | Real / Fake (GĐ 2) | PyTorch | Crop mặt | Xác suất $p_{\text{fake}}$ | Mẫu real và fake (bản cắt 800 video `rtfs-10k`) |
| `decision` | Tổng hợp & nhãn cuối | Python | Kết quả từng frame | `Verdict` | Ca sát ngưỡng, thứ tự DD6 |
| `evaluation` | Tính chỉ số đánh giá | NumPy, scikit-learn | Dự đoán & nhãn thật | Bảng chỉ số, CM | Dữ liệu giả có đáp án |
| `app` | Giao diện Web App | Streamlit | Tương tác người dùng | Trang kết quả | Chạy tay theo kịch bản |

### Hợp đồng hàm giữa các module (đóng băng sau GĐ 0)

| Hàm / Phương thức | Đầu vào $\rightarrow$ Đầu ra | Vị trí |
| :--- | :--- | :--- |
| `load_source(file_or_stream)` | $\rightarrow$ nguồn đã kiểm tra; ném lỗi `InvalidInputError` nếu sai | `src/video_io` |
| `sample_frames(source, k, max_frames)` | $\rightarrow$ `list[np.ndarray]` RGB uint8 | `src/video_io` |
| `detect_face(frame_rgb)` | $\rightarrow$ `FaceInfo` hoặc `None` | `src/face_detection` |
| `crop_face(frame_rgb, face, scale)` | $\rightarrow$ crop RGB uint8 theo tỉ lệ `scale` | `src/face_detection` |
| `AntiSpoofModel.predict(crop)` | $\rightarrow$ `dict {real, printed, onscreen}` | `src/anti_spoof` |
| `DeepfakeModel.predict(crop)` | $\rightarrow$ `float p_fake` | `src/deepfake` |
| `decide(frame_results, thresholds)` | $\rightarrow$ `Verdict` (nhãn, độ tin cậy, chi tiết từng nhánh) | `src/decision` |
| `run_pipeline(source, config)` | $\rightarrow$ `PipelineResult` cho giao diện | `src/pipeline.py` |
| `evaluate(predictions, labels)` | $\rightarrow$ `dict` chỉ số (APCER, BPCER, ACER, accuracy) & confusion matrix | `src/evaluation` |

---

## II.5 Thiết kế dữ liệu & cấu trúc repository

* **Nguồn & quy trình cắt bản Deepfake (800 video):** Sử dụng bộ dữ liệu Hugging Face `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k), `CC-BY-SA-4.0`) và trích lọc bản cắt 800 video (200 video gốc + 300 `inswapper` + 300 `uniface`, `random_seed = 42`, `CC-BY-SA-4.0`) (lưu video mẫu tại thư mục `data_sampled/`) phục vụ nhánh Deepfake (M5) thông qua script có cố định seed (`make_subset_local.py`) trong `scripts/` (hoặc `notebooks/`).
* **Cấu trúc thư mục dữ liệu:** `data/test/<nhãn>/<mã người>/...` với `nhãn` $\in \{\text{real}, \text{printed}, \text{onscreen}, \text{deepfake}\}$; dữ liệu thô, tập tải về và thư mục `data_sampled/` đặt tại `data/raw/` hoặc loại trừ khỏi Git qua `.gitignore` để tránh đẩy file nặng lên GitHub.
* **Metadata & tài liệu nguồn dữ liệu:** Lưu file cấu hình/mô tả `meta.csv` và `data/metadata.csv` ghi đường dẫn/tên tệp (`filename`), nhãn, mã người/nguồn, thiết bị, điều kiện ánh sáng, nguồn dữ liệu (`key0303/rtfs-10k` subset 800: 200 gốc + 300 `inswapper` + 300 `uniface`, `random_seed = 42`) và chia tập `val/test` theo video gốc/danh tính; ghi chú chi tiết nguồn & cách cắt mẫu tại `docs/research/` (hoặc `data/README.md`).
* **Cấu trúc mã nguồn:**

```text
AntiDeepFake-Face/
├── README.md
├── .gitignore
├── requirements.txt
├── configs/              # tham số (k, N, ngưỡng, seed)
├── docs/
│   ├── define/           # Phần I
│   ├── design/           # Phần II
│   ├── research/         # khảo sát model, link dataset & ghi chú cắt 800 video rtfs-10k
│   └── report/
├── src/
│   ├── video_io/         # đọc nguồn, lấy frame
│   ├── face_detection/
│   ├── anti_spoof/       # GĐ 1 (M4.1–M4.3)
│   ├── deepfake/         # GĐ 2 (M5)
│   ├── decision/
│   ├── evaluation/
│   ├── utils/
│   └── pipeline.py
├── app/
│   ├── app.py
│   ├── components/
│   └── assets/
├── models/               # trọng số, ghi nguồn trong README
├── data/
│   ├── raw/
│   ├── test/             # real, printed, onscreen, deepfake
│   └── metadata.csv
├── scripts/              # thu thập, cắt tập 800 video rtfs-10k, chia tập, chạy thí nghiệm
├── results/
├── tests/
├── notebooks/
└── project_management/
```

---

## II.6 Thiết kế giao diện và xử lý lỗi người dùng

* **Thành phần giao diện:** Chọn chế độ đầu vào (`Ảnh` / `Video` / `Webcam`); thanh trượt chỉnh số frame $N$ và ngưỡng quyết định; nút “Phân tích” kèm thanh tiến trình; khu vực hiển thị khung hình có bounding box, thẻ kết luận, điểm xác suất từng nhánh, dòng thời gian nhãn theo frame, FPS và banner giới hạn học thuật.

| Tình huống lỗi | Thông báo hiển thị trên UI |
| :--- | :--- |
| **Tệp không mở được hoặc sai định dạng** | Tệp không hợp lệ. Vui lòng chọn ảnh JPG, PNG hoặc video hợp lệ. |
| **Video quá dài hoặc quá lớn** | Video vượt giới hạn cho phép. Vui lòng chọn video ngắn hơn. |
| **Không tìm thấy khuôn mặt** | Không tìm thấy khuôn mặt. Hãy thử ảnh hoặc video rõ mặt hơn. |
| **Nhiều khuôn mặt trong khung hình** | Phát hiện nhiều khuôn mặt. Hệ thống phân tích khuôn mặt lớn nhất. |
| **Không mở được webcam** | Không truy cập được webcam. Hãy kiểm tra quyền truy cập hoặc dùng chế độ upload. |
| **Điểm dự đoán nằm sát ngưỡng** | Kết quả chưa chắc chắn. Hãy thử thêm frame hoặc cải thiện ánh sáng. |

---

## II.7 Kế hoạch kiểm thử và thực nghiệm (E1 – E6)

| ID | Mục đích | Thiết lập thực nghiệm | Đầu ra |
| :---: | :--- | :--- | :--- |
| **E1** | GĐ 1: Real so với Spoof | Dữ liệu tự thu thập; chọn ngưỡng trên tập xác thực | APCER, BPCER, ACER |
| **E2** | GĐ 1: Real, Printed, On-screen | Đánh giá phân loại ba lớp trên tập test | Confusion matrix 3 lớp |
| **E3** | Kiểm tra chéo miền | Dataset công khai (bao gồm bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`) so với dữ liệu tự thu thập theo thiết bị & ánh sáng | Bảng so sánh chéo miền |
| **E4** | Ảnh hưởng số frame tổng hợp | Thay đổi $N \in \{1, 5, 10, 30\}$ | Đường cong chỉ số theo $N$ |
| **E5** | GĐ 2: Nhận diện Deepfake | Đánh giá Real so với Fake trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) (từ `key0303/rtfs-10k`, tách theo video gốc/danh tính) và kết hợp hệ thống bốn lớp | AUC, EER, confusion matrix |
| **E6** | Hiệu năng vận hành | Đo FPS và độ trễ trung bình theo từng chế độ đầu vào trên CPU | Bảng thời gian & FPS |

---

## II.8 Bảng phân công nhiệm vụ M1–M6 & lộ trình triển khai 7 ngày

| Mã | Họ và tên | MSSV | Vai trò chính |
| :--- | :--- | :---: | :--- |
| **M1** | Nguyễn Phông | ........................ | Integrator |
| **M2** | Triệu Nguyễn Cát Tường | ........................ | Dữ liệu & Đánh giá |
| **M3** | Khoa Phạm | ........................ | Lấy frame & Phát hiện mặt |
| **M4 (M4.1 / M4.2 / M4.3)** | M4.1: Nguyễn Thanh Hảo<br>M4.2: Cát Tường<br>M4.3: Nguyễn Phông | ........................ | Anti-spoof (Printed, On-screen) |
| **M5** | Lê Minh Thành | ........................ | Deepfake Detector |
| **M6** | Lý Trọng Hiếu | ........................ | UI/UX, Tester & Báo cáo |

### Chi tiết phân chia nhánh M4 (M4.1 / M4.2 / M4.3)

| Mã tiểu mục | Phụ trách | Phạm vi công việc cụ thể | Đầu ra bàn giao |
| :---: | :--- | :--- | :--- |
| **M4.1** | Nguyễn Thanh Hảo | Tích hợp model Anti-spoof pretrained (MiniFASNet / tương đương), chuẩn hóa crop tỉ lệ rộng (DD4) và wrapper `AntiSpoofModel.predict(crop)` theo đúng hợp đồng II.4. | `src/anti_spoof/wrapper`, cấu hình crop tỉ lệ rộng, trọng số & ghi chú model. |
| **M4.2** | Cát Tường (Triệu Nguyễn Cát Tường) | Xử lý tách nhãn Printed và On-screen (mức 2), hiệu chỉnh ngưỡng $\tau_s$ trên tập xác thực và đồng bộ nhãn/chỉ số đánh giá 3 lớp. | Logic phân tách Printed/On-screen, ngưỡng $\tau_s$ và bộ số liệu/nhãn đối chiếu. |
| **M4.3** | Nguyễn Phông | Tích hợp luồng Anti-spoof vào pipeline tổng thể, kiểm thử ghép nối module và rà soát độ ổn định khi chạy end-to-end. | Tích hợp pipeline nhánh anti-spoof, kịch bản kiểm thử tích hợp & kiểm soát merge. |

### Lộ trình thực hiện 7 ngày theo thứ tự phụ thuộc (không gắn mốc ngày cụ thể cho từng giai đoạn)

| Giai đoạn | Hạng mục công việc trọng tâm | Phụ trách | Đầu ra & Cổng kiểm soát |
| :--- | :--- | :--- | :--- |
| **GĐ 0: Chuẩn bị & Khảo sát** | Dựng môi trường, chạy thử model phát hiện mặt, anti-spoof và deepfake pretrained trên mẫu nhỏ; khởi động thu thập dữ liệu & tạo bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k)); chốt Define, Design và đóng băng interface II.4. | Nguyễn Phông (M1), Cát Tường (M2), Khoa Phạm (M3), Thanh Hảo (M4.1), Minh Thành (M5), Trọng Hiếu (M6) | Tài liệu Define/Design duyệt; interface đóng băng; môi trường & bản cắt 800 video sẵn sàng. |
| **GĐ 1A: Xây dựng các module nền tảng** | Hoàn thiện `video_io` & `face_detection` (Khoa Phạm — M3), wrapper anti-spoof & crop rộng (Nguyễn Thanh Hảo — M4.1), luật quyết định `decision` v1 và tích hợp nhánh (Nguyễn Phông — M1, M4.3), khung đánh giá & dữ liệu (Cát Tường — M2, M4.2). | Khoa Phạm (M3), Nguyễn Thanh Hảo (M4.1), Cát Tường (M2, M4.2), Nguyễn Phông (M1, M4.3) | Các module chạy độc lập; vượt qua toàn bộ unit test nền tảng. |
| **GĐ 1B: Hoàn thiện Anti-spoof 3 lớp & UI** | Hoàn thiện phân tách Printed/On-screen và ngưỡng $\tau_s$ (Cát Tường — M4.2), ghép pipeline end-to-end (Nguyễn Phông — M1, M4.3), dựng giao diện Streamlit & kiểm thử UI (Lý Trọng Hiếu — M6) và đo thực nghiệm E1–E4. | Cát Tường (M2, M4.2), Nguyễn Phông (M1, M4.3), Lý Trọng Hiếu (M6) | Cổng kiểm soát 1: Prototype GĐ 1 chạy end-to-end và có bảng số liệu E1–E4 sơ bộ. |
| **GĐ 2: Tích hợp nhánh Deepfake** | Tích hợp deepfake detector pretrained (Lê Minh Thành — M5) và đánh giá trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) (`key0303/rtfs-10k`), ghép vào pipeline (Nguyễn Phông — M1), mở rộng quy tắc quyết định 4 lớp (DD6) và cập nhật giao diện hiển thị xác suất từng nhánh (Lý Trọng Hiếu — M6). | Lê Minh Thành (M5), Nguyễn Phông (M1), Lý Trọng Hiếu (M6) | Cổng kiểm soát 2: Pipeline 4 lớp chạy thông suốt trên ảnh, video và webcam. |
| **GĐ 3: Đánh giá cuối & Bàn giao** | Chạy đầy đủ bộ thực nghiệm E1–E6, phân tích chéo miền và các ca sai điển hình (Cát Tường — M2), hoàn thiện báo cáo & kiểm thử (Lý Trọng Hiếu — M6), rà soát repo & demo (Nguyễn Phông — M1). | Toàn nhóm (Cát Tường tổng hợp số liệu, Lý Trọng Hiếu báo cáo/tester, Nguyễn Phông rà soát repo) | Sản phẩm bàn giao hoàn chỉnh, báo cáo trung thực và bài thuyết trình demo. |

---

## II.9 Checklist kiểm soát trước và trong triển khai

| Hạng mục | Phụ trách | Mục tham chiếu | Giai đoạn |
| :--- | :--- | :---: | :---: |
| Problem statement, mục tiêu và phạm vi theo giai đoạn | Nguyễn Phông (M1) | I.1, I.3, I.4, I.5 | GĐ 0 |
| Định nghĩa nhãn, metadata, bản cắt `rtfs-10k` (800 video) & kế hoạch dữ liệu | Triệu Nguyễn Cát Tường (M2) | I.6, II.5 | GĐ 0 |
| Yêu cầu chức năng, phi chức năng và giao diện UI | Nguyễn Phông (M1), Lý Trọng Hiếu (M6) | I.7, I.8, II.6 | GĐ 0 |
| Kiến trúc tổng thể, quyết định kỹ thuật và cấu trúc repo | Nguyễn Phông (M1) | II.2, II.3, II.5 | GĐ 0 |
| Thiết kế interface module và phân công M4.1–M4.3 | Nguyễn Phông, Cát Tường, Thanh Hảo, Khoa Phạm, Minh Thành | II.4, II.8 | GĐ 0 |
| Triển khai nhánh Anti-spoof 3 lớp (M4.1, M4.2, M4.3) & thực nghiệm E1–E2 | Nguyễn Thanh Hảo, Cát Tường, Nguyễn Phông | II.3, II.7, II.8 | GĐ 1 |
| Triển khai nhánh Deepfake (bản cắt 800 video `rtfs-10k`) & thực nghiệm E5 | Lê Minh Thành (M5), Triệu Nguyễn Cát Tường (M2) | II.4, II.5, II.7 | GĐ 2 |
| Tổng hợp chỉ số đánh giá (E1–E6), báo cáo & kiểm thử | Triệu Nguyễn Cát Tường (M2), Lý Trọng Hiếu (M6) | I.9, II.7 | GĐ 1–3 |