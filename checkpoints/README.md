# Checkpoint

Firmware và `tools/infer_pc.py` chỉ dùng một bộ model: `ov7670/`.

| File | Nội dung |
|---|---|
| `ov7670/det_int8.tflite` | Detection INT8, 324.536 byte, input `1x240x320x3`, output `1x30x40x12` |
| `ov7670/textcnn_int8.tflite` | Phân loại câu hỏi INT8, 67.056 byte, input `1x32` int32, output `1x5` int8 |
| `ov7670/vocab.cc`, `vocab.h` | Từ điển 291 từ, `vocab[k]` có id `k+2` |
| `ov7670/config.json` | Hậu xử lý: ngưỡng 0,3, NMS 0,6, top-2 class, tâm box `(2*sigmoid(t) - 0.5 + cell) / grid` |

`manifest.json` lưu SHA-256 và kích thước để phát hiện file thiếu/hỏng sau khi sao chép
(`python tools/verify_models.py`). Ngưỡng 0,3 dùng để xem ảnh; `--conf 0.001` dùng ngưỡng thấp
phục vụ đánh giá.

Hai bộ cũ `v13/` và `baseline/` đã gỡ khỏi repo ngày 28/11. Cần lại thì lấy từ commit đầu:
`git checkout 038b613 -- checkpoints/v13 checkpoints/baseline`.

## Bộ `ov7670` (28/11/2026)

- **Detection:** MobileNetV2 cải biến `mbv2HX_bb1`, 199.916 tham số. Fine-tune từ v13 cho ảnh
  OV7670 thật (tối, tương phản thấp, ám xám), sau đó QAT INT8. Kiến trúc, 45 operator và shape
  mọi tensor giống hệt v13, nên dùng chung arena (3.691 KB) và kernel `main/dw_conv.cc`. Chỉ
  trọng số và scale/zero-point của output khác; firmware đọc hai giá trị này từ tensor khi khởi động.
- **TextCNN:** 56.773 tham số, vocab 291 từ, cùng operator với v13. Train lại trên dữ liệu BTC cộng
  câu tự viết theo kiểu câu hỏi chung kết, để `Trong ảnh có gì?` hay `Kể tên các đồ vật` ra `LIST`.
- **Tham số:** detection 199.916 + TextCNN 56.773 = 256.689 (mỗi model ≤ 200K, tổng ≤ 400K).
- **Dữ liệu ngoài khi fine-tune detection:** Open Images V7 (kể cả lon "Tin can" gán `bottle`),
  YCB-Video và HomebrewedDB (bản BOP), Kaggle Drinking Waste Classification (lon nhôm, CC0) và
  Kaggle Object Detection: Batteries, Dice, and Toy Cars (CC0). Khởi tạo từ v13; distill từ teacher
  ResNet-50 của đội chỉ trên ảnh tổng hợp BTC. Ảnh OV7670 của đội chỉ dùng để đánh giá, không dùng để train.

Kết quả trên 20 ảnh OV7670 có nhãn tay của đội (lon tính là `bottle`), chạy đúng pipeline firmware
(`tools/infer_pc.py`, ngưỡng 0,3). Ảnh này cũng dùng để chọn model nên điểm có thể cao hơn thực tế.

| Chỉ số | v13 (trước đây) | ov7670 |
|---|---:|---:|
| mAP50 | 0,364 | **0,605** |
| Box đúng / thừa / sót | 47 / 126 / 66 | 55 / 29 / 58 |
| Câu COUNT đúng (lớp có trong ảnh) | 27,2% | 38,3% |
| Câu EXIST đúng (7 lớp × 20 ảnh) | 60,0% | 69,3% |
| Câu LOCATION đúng (trái/giữa/phải) | 48,1% | 55,6% |
| TextCNN, 44 câu kiểu chung kết tự viết | 34/44 | 43/44 |
| TextCNN, 44 câu challenge BTC | 44/44 | 43/44 |

Còn yếu: lon thường có score dưới 0,3, lớp `box` gần như chưa nhận được, đôi khi gọi sổ trắng
hoặc hộp nhựa là `bottle`. Chưa nạp lên ESP32-S3; tốc độ dự kiến như v13 vì graph giống hệt,
cần chạy lại phần kiểm thử ở README gốc, mục 12.

Firmware kế thừa từ [clbpioneer/edge-ai-challenge-2026-baseline](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline).
Checkpoint lấy từ bộ model đã train của dự án, không kèm model teacher hay dữ liệu train.
