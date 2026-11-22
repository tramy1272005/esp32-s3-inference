# Checkpoint đi kèm

| Bộ | Detection | TextCNN | Sử dụng |
|---|---|---|---|
| `baseline/` | 42.208 byte, output `1x15x20x12` | 15.696 byte | Chọn được trong firmware; ~1,1 s/ảnh trên ESP32-S3 |
| `v13/` | 324.536 byte, output `1x30x40x12` | 65.776 byte | Mặc định của firmware; ~3,8 s/ảnh trên ESP32-S3 |

Mỗi bộ có hai file `.tflite`, từ điển `vocab.cc/.h` và `config.json` mô tả hậu xử lý.
Firmware (`main/CMakeLists.txt`) và `tools/infer_pc.py` đều đọc trực tiếp các file này.
`manifest.json` lưu SHA-256 và kích thước để phát hiện file thiếu/hỏng sau khi sao chép.

V13 là MobileNetV2 cải biến `mbv2HX_bb1`, 199.916 tham số, sau QAT.
File `v13/mbv2HX_bb1_qat2_full.pth` là state dict detection dùng để lưu trữ;
các công cụ inference trong gói đọc `.tflite`, không cần cài PyTorch để chạy.
Gói không chứa kiến trúc PyTorch hay công cụ train/export để nạp lại state dict này.

Hai bộ có quy tắc decode tâm box khác nhau, ghi trong `config.json`.
Cả hai đã chạy trên ESP32-S3 và cho box/intent khớp công cụ PC (README gốc, mục 12).
Ngưỡng mặc định là 0,3 để xem ảnh; `--conf 0.001` dùng ngưỡng thấp phục vụ đánh giá.

Firmware kế thừa từ [clbpioneer/edge-ai-challenge-2026-baseline](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline).
Checkpoint v13 lấy từ bộ model đã train của dự án, không kèm model teacher hay dữ liệu train.
