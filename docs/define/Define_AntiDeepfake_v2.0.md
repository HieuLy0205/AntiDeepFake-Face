# BÀI TẬP LỚN XỬ LÝ ẢNH — TÀI LIỆU DEFINE (PHẦN I — XÁC ĐỊNH BÀI TOÁN)
## Web App phát hiện gian lận khuôn mặt: ảnh in, ảnh trên màn hình, deepfake

Tài liệu trả lời cho câu hỏi “Làm cái gì, cho ai, đến đâu, đo bằng gì”, với tổng thời gian thực hiện 7 ngày và lộ trình triển khai tuần tự theo giai đoạn.

| Thông tin | Chi tiết |
| :--- | :--- |
| **Môn học** | Xử lý ảnh — Bài tập lớn |
| **Nhóm thực hiện** | 6 sinh viên (Nguyễn Phông, Triệu Nguyễn Cát Tường, Khoa Phạm, Nguyễn Thanh Hảo, Lê Minh Thành, Lý Trọng Hiếu); phân chia rõ M4.1, M4.2, M4.3 cho nhánh Anti-spoof |
| **Thời gian thực hiện** | 7 ngày (triển khai song song các module theo lộ trình giai đoạn, không chia cứng mốc ngày trong từng giai đoạn) |
| **Hướng thực hiện** | End-to-end, tích hợp model pretrained (integrated), triển khai tuần tự theo giai đoạn |
| **Định hướng giảng viên** | Demo gồm Web App, frame detection, model pretrained; xử lý ba loại gian lận: printed, on-screen, deepfake. Làm từng phần, ưu tiên printed và on-screen trước. |
| **Tài liệu & Dataset** | NullSwap (`arXiv:2503.18678`) làm bối cảnh/hướng phát triển; Dataset Deepfake chính: `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k), `CC-BY-SA-4.0`), bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) |
| **Phiên bản** | 2.0 — Cập nhật cơ cấu 800 video (200 gốc, 300 inswapper, 300 uniface, `seed = 42`) từ `key0303/rtfs-10k` |

---

## I.1 Bối cảnh và phát biểu bài toán

* **Bối cảnh:** Hệ thống nhận diện khuôn mặt có thể bị đánh lừa bằng cách đưa vào camera một khuôn mặt giả thay cho người thật. Ba hình thức phổ biến nhóm xử lý là: ảnh in (`printed`), ảnh hoặc video hiển thị trên màn hình rồi quay lại (`on-screen`, hay `replay`), và `deepfake` (hoán đổi khuôn mặt bằng AI, `swap face`). Hai hình thức đầu thuộc nhóm tấn công trình chiếu 2D (presentation attack); deepfake là nội dung được tạo bằng mô hình sinh.
* **Phát biểu bài toán:** Cho một ảnh, một video ngắn hoặc luồng webcam chứa khuôn mặt, hệ thống gán nhãn cho khuôn mặt chính là `Real`, `Printed`, `On-screen` hoặc `Deepfake`, kèm độ tin cậy, và hiển thị kết quả trên Web App.
* **Cách tiếp cận theo lộ trình:**
  * **Bước 1:** Xác định và phân loại các loại spoof cần xử lý (`printed`, `on-screen`, `deepfake`).
  * **Bước 2:** Thu thập dataset tự thu thập và dataset công khai tương ứng với từng loại để kiểm thử.
  * **Bước 3:** Xây dựng và thử nghiệm từng nhánh qua Web App và model có sẵn: hoàn thiện trình chiếu 2D (`printed`, `on-screen`) trước, tích hợp `deepfake` sau.
* **Quan hệ với NullSwap:** NullSwap là phòng vệ chủ động (biến đổi ảnh trước khi bị lạm dụng), còn hệ thống của nhóm là phát hiện thụ động (phân loại ảnh đã xuất hiện trước camera). NullSwap không nằm trong phạm vi triển khai; nhóm dùng nó làm bối cảnh và hướng phát triển.

---

## I.2 Hướng tiếp cận Integrated, đóng góp và phân công thành viên

`Integrated` nghĩa là lắp ghép các model đã được kiểm chứng (phát hiện mặt, anti-spoof, deepfake detector) thành một hệ thống chạy được từ đầu vào đến kết quả, và tự xây dựng phần xử lý dữ liệu, luật quyết định, giao diện và đánh giá. Trong quỹ thời gian 7 ngày, nhóm không thiết kế hay huấn luyện kiến trúc mới từ đầu; chỉ tinh chỉnh nhẹ (ví dụ lớp cuối) khi dữ liệu tự thu thập cho phép.

| ID | Đóng góp của nhóm |
| :---: | :--- |
| **C1** | Pipeline end-to-end: lấy frame, phát hiện mặt, crop đa tỉ lệ, phân loại, tổng hợp nhiều frame, hiển thị. |
| **C2** | Bộ phân loại bốn nhãn: cơ chế ghép nhánh anti-spoof 2D và deepfake, quy tắc quyết định và ngưỡng chọn trên tập xác thực. |
| **C3** | Bộ dữ liệu kiểm thử gồm dữ liệu tự thu thập (có đồng ý) và dataset công khai (bao gồm bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`), gắn nhãn và metadata thống nhất. |
| **C4** | Web App Streamlit hỗ trợ ảnh, video và webcam với thông báo lỗi và thanh điều chỉnh tham số. |
| **C5** | Đánh giá trung thực, gồm kiểm tra chéo miền (dữ liệu tự thu thập so với dataset công khai) và phân tích ca sai. |

### Bảng phân công nhân sự và vai trò chính (M1 – M6)

| Mã | Họ và tên | MSSV | Vai trò chính |
| :--- | :--- | :---: | :--- |
| **M1** | Nguyễn Phông | ........................ | Integrator |
| **M2** | Triệu Nguyễn Cát Tường | ........................ | Dữ liệu & Đánh giá |
| **M3** | Khoa Phạm | ........................ | Lấy frame & Phát hiện mặt |
| **M4 (M4.1 / M4.2 / M4.3)** | M4.1: Nguyễn Thanh Hảo<br>M4.2: Cát Tường<br>M4.3: Nguyễn Phông | ........................ | Anti-spoof (Printed, On-screen) |
| **M5** | Lê Minh Thành | ........................ | Deepfake Detector |
| **M6** | Lý Trọng Hiếu | ........................ | UI/UX, Tester & Báo cáo |

---

## I.3 Phạm vi theo lộ trình giai đoạn (trong quỹ thời gian 7 ngày)

Toàn bộ đồ án thực hiện trong 7 ngày, được tổ chức theo các giai đoạn tuần tự dựa trên cổng kiểm soát kỹ thuật (không chia cứng mốc ngày trong từng giai đoạn). Chỉ chuyển sang giai đoạn tiếp theo khi giai đoạn trước đã chạy thông suốt.

| Giai đoạn | Trọng tâm triển khai | Điều kiện chuyển sang giai đoạn sau |
| :--- | :--- | :--- |
| **GĐ 0 — Khởi tạo & Khảo sát** | Chốt nhãn và phạm vi; khởi động thu thập dữ liệu, tải dataset (bao gồm `key0303/rtfs-10k` và tạo bản cắt 800 video gồm 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`); kiểm thử model phát hiện mặt, anti-spoof và deepfake pretrained trên mẫu nhỏ; chốt kiến trúc và interface. | Duyệt Define & Design; đóng băng interface; model phát hiện mặt và anti-spoof chạy được trên mẫu thử. |
| **GĐ 1 — Chống giả mạo 2D (Printed & On-screen)** | Hoàn thiện `video_io`, `face_detection`, wrapper anti-spoof (M4.1–M4.3), luật quyết định v1, Web App (ảnh, video, webcam) và đo sơ bộ E1–E4. | Prototype chạy end-to-end ba lớp (`Real` / `Printed` / `On-screen`) và có số liệu thực nghiệm sơ bộ (Cổng kiểm soát 1). |
| **GĐ 2 — Tích hợp Deepfake** | Tích hợp nhánh deepfake detector pretrained (Lê Minh Thành — M5), đánh giá trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k`, mở rộng bộ quyết định bốn nhãn (`Real` / `Printed` / `On-screen` / `Deepfake`) và cập nhật giao diện hiển thị điểm từng nhánh. | Nhánh deepfake chạy ổn định trong pipeline chung và đo được chỉ số trên tập kiểm thử (Cổng kiểm soát 2). |
| **GĐ 3 — Đánh giá toàn diện & Bàn giao** | Chạy đầy đủ thí nghiệm E1–E6, phân tích lệch miền và ca sai, hoàn thiện tài liệu báo cáo, repo tái lập và kịch bản demo. | Hoàn tất sản phẩm bàn giao, báo cáo trung thực và demo trực tiếp. |

> **Quy tắc dự phòng phạm vi:** Do quỹ thời gian thực hiện là 7 ngày, nếu GĐ 2 không đạt chất lượng kỳ vọng, nhóm bàn giao GĐ 1 hoàn chỉnh cùng kết quả thử nghiệm deepfake trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k` ở mức tham khảo, kèm phân tích nguyên nhân kỹ thuật. Nhóm tuyệt đối không thay bằng số liệu đặt trước.

---

## I.4 Mục tiêu và tiêu chí đo lường

| ID | Mục tiêu | Tiêu chí đo (ngưỡng khởi điểm) |
| :---: | :--- | :--- |
| **O1** | Web App nhận ảnh, video và webcam, trả nhãn và độ tin cậy. | Chạy end-to-end không lỗi trên $\ge 90\%$ mẫu hợp lệ. |
| **O2** | GĐ 1: phân biệt `Real` với spoof (`Printed` hoặc `On-screen`) trên dữ liệu tự thu thập. | Báo cáo APCER, BPCER, ACER; mục tiêu ACER thấp hơn rõ rệt so với đoán theo lớp đa số. |
| **O3** | GĐ 1: phân biệt `Printed` với `On-screen`. | Confusion matrix ba lớp; báo cáo rõ cả điểm mạnh và điểm yếu. |
| **O4** | GĐ 2: nhận diện `Deepfake`. | AUC và accuracy trên dữ liệu thử (bao gồm bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`); báo cáo riêng kết quả trong cùng miền và khác miền. |
| **O5** | Đáp ứng tốc độ vận hành khi demo. | Xử lý $\ge 5$ frame/giây trên CPU laptop (ngưỡng sơ bộ). |
| **O6** | Báo cáo trung thực khoa học. | $100\%$ số liệu do code đo thật, nêu rõ giới hạn và các trường hợp sai. |

---

## I.5 Phạm vi chi tiết

| Trong phạm vi | Ngoài phạm vi |
| :--- | :--- |
| Ảnh tĩnh, video ngắn và webcam; xử lý một khuôn mặt chính | Mặt nạ 3D, trang điểm hoặc hoá trang đánh lừa |
| Ba loại gian lận: `printed`, `on-screen`, `deepfake` (swap face) | Nhận dạng hoặc xác thực danh tính (face recognition, verification) |
| Phát hiện mặt bằng model pretrained | Huấn luyện lại model lớn từ đầu |
| Anti-spoof và deepfake detector pretrained, tinh chỉnh nhẹ nếu cần | Triển khai an ninh thực tế, cam kết chống mọi tấn công |
| Bộ test tự thu thập và dataset công khai (bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`) | Dữ liệu người khác không có sự đồng ý |
| Chạy trên laptop cá nhân (CPU, GPU nếu có) | NullSwap và bảo vệ chủ động (hướng phát triển) |

---

## I.6 Định nghĩa nhãn và dữ liệu

Chất lượng dữ liệu quyết định độ tin cậy của đánh giá; với thời gian thực hiện 7 ngày, công tác quay dữ liệu nội bộ và tải dataset công khai sẵn có được khởi động ngay từ GĐ 0 (phụ trách chính: Triệu Nguyễn Cát Tường — M2).

| Nhãn | Định nghĩa | Nguồn tự thu thập | Nguồn công khai (kiểm tra điều khoản) |
| :--- | :--- | :--- | :--- |
| **Real** | Khuôn mặt thật, quay trực tiếp. | Mỗi thành viên quay video thật ở nhiều điều kiện sáng. | Các dataset anti-spoof (phần live) & 200 video gốc trong bản cắt `key0303/rtfs-10k` |
| **Printed** | Ảnh in giấy đưa trước camera. | In ảnh thành viên trên giấy, quay lại trước camera. | Các dataset anti-spoof (print) |
| **On-screen** | Ảnh hoặc video hiển thị trên điện thoại, máy tính bảng, laptop rồi quay lại. | Quay màn hình các thiết bị hiển thị khác nhau. | Các dataset anti-spoof (replay) |
| **Deepfake** | Khuôn mặt hoán đổi bằng AI, đưa vào hệ thống dưới dạng file ảnh hoặc video. | Tạo từ ảnh thành viên đồng ý (nếu điều kiện cho phép). | Hugging Face `key0303/rtfs-10k` ([https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k), `CC-BY-SA-4.0`) — bản cắt 800 video (200 gốc, 300 inswapper, 300 uniface, `random_seed = 42`) |

* **Dataset chính & tham khảo:** Nguồn Deepfake chính sử dụng bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ bộ dữ liệu [https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k) (`key0303/rtfs-10k`, kịch bản video-call với 1.636 video gốc, 2.000 ảnh nguồn và 9.772 video deepfake gồm 4.875 `inswapper` + 4.897 `uniface`), kết hợp các bộ tham khảo MSU-MFSD, Replay-Attack, OULU-NPU, SiW-M (anti-spoof) và FaceForensics++, Celeb-DF (deepfake). Dữ liệu tự thu thập là nguồn chính cho đánh giá cuối để phản ánh đúng camera của nhóm.
* **Quy tắc cắt mẫu, chia tập & metadata:** Bản cắt 800 video (200 video gốc, 300 `inswapper`, 300 `uniface`) phục vụ nhánh Deepfake (M5) được trích lọc với `random_seed = 42` và lưu metadata thống nhất (`nhãn`, `mã người/nguồn`, `thiết bị`, `ánh sáng`, `nguồn`, `trạng thái subset`). Chia tập `val/test` theo video gốc/danh tính (`subject/source-disjoint`), tuyệt đối không chia theo frame để tránh rò rỉ dữ liệu; đồng thời nêu rõ giới hạn quy mô 800 video khi báo cáo.
* **Trường hợp biên:** Video deepfake phát trên màn hình rồi quay lại vừa mang đặc trưng Deepfake vừa mang đặc trưng On-screen; bộ test chính tách riêng trường hợp này và ghi nhận trong phần giới hạn.

---

## I.7 Yêu cầu chức năng (FR01 – FR11)

| ID | Chức năng | Mô tả | Giai đoạn | Module |
| :---: | :--- | :--- | :---: | :--- |
| **FR01** | Nhận đầu vào | Upload ảnh, upload video, hoặc webcam. | GĐ 1 | `app` |
| **FR02** | Kiểm tra hợp lệ | Định dạng, dung lượng, độ dài video, ảnh mở được. | GĐ 1 | `video_io` |
| **FR03** | Lấy frame | Lấy mỗi $k$ frame, tối đa $M$ frame; webcam giữ $N$ frame gần nhất. | GĐ 1 | `video_io` |
| **FR04** | Phát hiện mặt | Xác định mặt chính; xử lý 0, 1 và nhiều mặt. | GĐ 1 | `face_detection` |
| **FR05** | Crop mặt | Crop ở các tỉ lệ cần cho từng model, resize. | GĐ 1 | `face_detection` |
| **FR06** | Anti-spoof | Phân loại Real, Printed, On-screen cho mỗi frame. | GĐ 1 | `anti_spoof` |
| **FR07** | Quyết định nhiều frame | Tổng hợp kết quả các frame, ngưỡng, nhãn “không chắc chắn”. | GĐ 1 | `decision` |
| **FR08** | Hiển thị kết quả | Khung mặt, nhãn, độ tin cậy, điểm từng nhánh, dòng thời gian. | GĐ 1 | `app` |
| **FR09** | Deepfake detector | Phân loại Real hoặc Fake cho mỗi frame; ghép vào quyết định. | GĐ 2 | `deepfake` |
| **FR10** | Thí nghiệm hàng loạt | Chạy bộ test, xuất CSV và confusion matrix. | GĐ 1–2 | `evaluation` |
| **FR11** | Chỉnh tham số | $N$ frame, ngưỡng quyết định. | GĐ 1 | `app` |

---

## I.8 Yêu cầu phi chức năng (NFR01 – NFR07)

| ID | Nhóm | Yêu cầu |
| :---: | :--- | :--- |
| **NFR01** | Hiệu năng | Ít nhất 5 frame/giây trên CPU laptop khi demo (ngưỡng sơ bộ); model nạp một lần và cache. |
| **NFR02** | Khả dụng | Giao diện một trang; thông báo lỗi rõ ràng; có chế độ ảnh đơn giản cho demo nhanh. |
| **NFR03** | Tái lập | Cố định seed (kể cả bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`); `requirements.txt` có phiên bản; `README` chạy bằng một lệnh; ghi nguồn và phiên bản từng model và dataset. |
| **NFR04** | Riêng tư | Xử lý trong bộ nhớ, không lưu ảnh hoặc video người dùng sau phiên. |
| **NFR05** | Dữ liệu & đạo đức | Chỉ dùng dữ liệu có sự đồng ý hoặc dataset công khai theo điều khoản (`CC-BY-SA-4.0`); không đưa dữ liệu cá nhân hay thư mục video nặng lên repo công khai. |
| **NFR06** | Bảo trì | Module độc lập, interface rõ ràng, có unit test. |
| **NFR07** | Trung thực khoa học | Mọi chỉ số do code đo thật trên dữ liệu thật; không hard-code kết quả; mô tả kết quả luôn nêu giới hạn (bao gồm việc dùng bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`). |

---

## I.9 Chỉ số và thiết kế đánh giá

| ID | Chỉ số | Ý nghĩa | Giai đoạn |
| :---: | :--- | :--- | :---: |
| **M1** | Confusion matrix (ba rồi bốn lớp) | Nhìn rõ sự nhầm lẫn giữa Real, Printed, On-screen và Deepfake. | GĐ 1–2 |
| **M2** | APCER, BPCER, ACER | Chỉ số chuẩn presentation attack (`ISO/IEC 30107-3`): tỉ lệ bỏ lọt tấn công, tỉ lệ chặn nhầm người thật, và trung bình hai tỉ lệ. | GĐ 1 |
| **M3** | Accuracy, AUC (và EER nếu cần) | Chất lượng phân loại nhị phân và đa lớp. | GĐ 1–2 |
| **M4** | Kết quả theo miền | Dataset công khai (bao gồm bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k`) so với dữ liệu tự thu thập, theo thiết bị và ánh sáng. | GĐ 1–2 |
| **M5** | FPS và độ trễ mỗi frame | Tính khả thi vận hành trên CPU khi demo. | GĐ 1–2 |

* **Nguyên tắc thực nghiệm:** Chia tập `val/test` theo video gốc/danh tính; ngưỡng chọn trên tập xác thực và khóa trước khi chạy tập test; đối chứng với đoán theo lớp đa số và so sánh 1 frame với $N$ frame tổng hợp; kiểm tra chéo miền, nêu rõ phạm vi bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) (từ `key0303/rtfs-10k`) và liệt kê minh họa các ca sai điển hình.

---

## I.10 Ràng buộc, giả định và rủi ro (cập nhật nhân sự M4.1–M4.3, quỹ 7 ngày & bản cắt 800 video)

* **Ràng buộc & Giả định:** Chạy trên laptop cá nhân, tổng thời gian thực hiện 7 ngày, nhóm 6 thành viên với phân công M1 (Nguyễn Phông), M2 (Triệu Nguyễn Cát Tường), M3 (Khoa Phạm), M4 (M4.1: Nguyễn Thanh Hảo, M4.2: Cát Tường, M4.3: Nguyễn Phông), M5 (Lê Minh Thành), M6 (Lý Trọng Hiếu); dữ liệu phải có sự đồng ý hoặc đúng điều khoản (tập dữ liệu deepfake dùng bản cắt 800 video: 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` từ `key0303/rtfs-10k` — [https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k)). Các model pretrained được kiểm chứng khả năng tải và chạy ngay trong GĐ 0.

| ID | Rủi ro | Mức | Biện pháp giảm thiểu | Phụ trách |
| :---: | :--- | :---: | :--- | :--- |
| **R1** | Không tìm được deepfake detector pretrained phù hợp, kết quả kém khi đổi nguồn hoặc bị ảnh hưởng do dùng bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) thay vì toàn bộ `key0303/rtfs-10k`. | Cao | Khảo sát và chạy thử ở GĐ 0; giữ GĐ 2 ở dạng mở rộng; ghi rõ cơ cấu 800 video và báo cáo trung thực kể cả khi kém. | Lê Minh Thành (M5) & Triệu Nguyễn Cát Tường (M2) |
| **R2** | Model anti-spoof pretrained chỉ tách Real/Spoof, chưa tách rõ Printed và On-screen. | Cao | Triển khai hai mức: Real/Spoof trước, phân loại Printed/On-screen sau; tinh chỉnh nhẹ lớp cuối trên dữ liệu tự thu thập. | Nguyễn Thanh Hảo (M4.1), Cát Tường (M4.2) |
| **R3** | Lệch miền: model giảm độ chính xác trên camera và ánh sáng thực tế của nhóm. | Cao | Thu thập dữ liệu đa dạng thiết bị/ánh sáng; hiệu chỉnh ngưỡng trên tập xác thực; báo cáo chéo miền. | Cát Tường (M2, M4.2), Nguyễn Phông (M4.3) |
| **R4** | Thu thập hoặc xin quyền dataset công khai chậm so với quỹ 7 ngày. | Cao | Khởi động ngay từ GĐ 0; dùng bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k` và dữ liệu tự thu thập làm nguồn chính. | Triệu Nguyễn Cát Tường (M2) |
| **R5** | Cài đặt thư viện lỗi hoặc xung đột phiên bản giữa các nhánh. | TB | Kiểm thử môi trường từ GĐ 0; cố định phiên bản `requirements.txt`; có model dự phòng. | Nguyễn Phông (M1, M4.3) |
| **R6** | Webcam realtime chậm hoặc không ổn định trên CPU. | TB | Giảm độ phân giải, lấy mẫu frame thưa; luôn sẵn sàng chế độ ảnh và video để demo. | Khoa Phạm (M3), Lý Trọng Hiếu (M6) |
| **R7** | Phình phạm vi sang các dạng tấn công ngoài kế hoạch. | TB | Giữ đúng ba loại gian lận; chỉ mở giai đoạn tiếp theo khi đạt cổng kiểm soát. | Nguyễn Phông (M1) |
| **R8** | Rủi ro dữ liệu cá nhân và đạo đức. | Cao | Chỉ dùng dữ liệu có đồng ý, không đẩy dữ liệu thô lên repo công khai. | Triệu Nguyễn Cát Tường (M2) |

---

## I.11 Tiêu chí hoàn thành (Definition of Done)

* **GĐ 1:** Web App chạy end-to-end với ảnh, video, webcam; trả nhãn `Real`, `Printed`, `On-screen`; có bảng `APCER/BPCER/ACER` và confusion matrix ba lớp trên dữ liệu thật.
* **GĐ 2:** Nhánh deepfake chạy được trong pipeline chung, đánh giá trên bản cắt 800 video (200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0`) từ `key0303/rtfs-10k` và có bảng số liệu thực nghiệm (hoặc báo cáo trung thực phân tích lý do chưa đạt).
* **Báo cáo & Repo:** Nêu rõ giới hạn (lệch miền, loại tấn công chưa xử lý, trường hợp deepfake phát trên màn hình, quy mô bản cắt 800 video gồm 200 video gốc + 300 inswapper + 300 uniface, `random_seed = 42`, `CC-BY-SA-4.0` của [https://huggingface.co/datasets/key0303/rtfs-10k](https://huggingface.co/datasets/key0303/rtfs-10k)); repo tái lập được với `README`, `requirements.txt`, script cắt dữ liệu và nguồn model/dataset rõ ràng; mỗi thành viên nắm vững và demo được phần việc mình phụ trách.