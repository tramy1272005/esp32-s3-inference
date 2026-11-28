# ESP32-S3 N16R8 + OV7670 — Inference

Firmware C/C++ chạy detection và phân loại câu hỏi bằng TFLite Micro trên
ESP32-S3, kèm công cụ Python để gửi ảnh tới ESP hoặc chạy checkpoint trên CPU.
Thư mục này có thể dùng làm thư mục gốc của một repository GitHub độc lập.

## 1. Chọn cách chạy

| Nhu cầu | Cách chạy | Model thực thi ở đâu? |
|---|---|---|
| Có ESP32-S3, muốn thử qua trình duyệt | Build/nạp firmware, mở trang web ESP | ESP32-S3 |
| Có ESP32-S3, muốn gửi ảnh bằng Python | `tools/infer_esp.py` | ESP32-S3; Python chỉ chuẩn bị/gửi ảnh |
| Chưa có board, muốn thử checkpoint | `tools/infer_pc.py` | CPU máy tính |

**Firmware dùng một bộ model duy nhất: `checkpoints/ov7670/`** (từ 28/11). Detection fine-tune
từ v13 cho ảnh OV7670 thật, kèm TextCNN mới hiểu câu LIST kiểu chung kết. Graph detection giống
hệt v13 nên tốc độ dự kiến như v13 (~3,8 s/ảnh), nhưng chưa đo lại trên board.
Kết quả trên ảnh OV7670 có nhãn: [checkpoints/README.md](checkpoints/README.md).

Phần cứng đã kiểm thử: **ESP32-S3 N16R8, 16 MB flash, 8 MB PSRAM Octal, OV7670**.
Môi trường đã chạy thật: Ubuntu, ESP-IDF **v5.5**, Python **3.11**.
Windows 11 + ESP-IDF **v5.5.6** (bộ cài Windows): đã build thành công theo mục 6.

Gói chỉ gồm inference, checkpoint và hướng dẫn. Dữ liệu train, notebook, model
teacher, log nghiên cứu và thư viện đã build không nằm trong gói.

## 2. Cấu trúc

```text
esp32-s3-inference/
├── README.md
├── LICENSE
├── CMakeLists.txt
├── sdkconfig.defaults
├── dependencies.lock
├── requirements.txt
├── main/
│   ├── main.c                  # Wi-Fi, web server, POST /run
│   ├── infer.cc / infer.h      # TFLite Micro: nạp/chạy hai model
│   ├── dw_conv.cc / dw_conv.h  # DEPTHWISE_CONV_2D chạy ESP-NN cả khi dilation > 1
│   ├── logic.c / logic.h       # Decode box, NMS, tokenize, ghép đáp án
│   ├── cam.c / cam.h           # OV7670, stream MJPEG
│   ├── model_config.h         # Arena, danh sách operator
│   ├── embed_aligned.cmake     # Nhúng .tflite thành mảng căn hàng 16 byte
│   ├── Kconfig.projbuild       # Chọn model, Wi-Fi/camera qua menuconfig
│   ├── idf_component.yml
│   └── index.html             # Giao diện web nhúng trong ESP
├── partitions.csv              # App 3 MB, vừa flash 4 MB
├── checkpoints/                # Firmware và công cụ PC đều đọc trực tiếp từ đây
│   ├── README.md
│   ├── manifest.json          # SHA-256 của checkpoint/config/vocab
│   └── ov7670/                # Bộ model duy nhất: hai model TFLite + vocab + config
├── tools/
│   ├── common.py
│   ├── infer_esp.py           # Gửi ảnh tới ESP qua HTTP
│   ├── infer_pc.py            # Inference CPU bằng đúng bộ model của firmware
│   └── verify_models.py       # Kiểm tra checksum, không cần thư viện Python ngoài
└── test/
    └── test_logic.c
```

`build/`, `managed_components/`, `sdkconfig`, `.venv*/`, `results/` và
`input_images/` được bỏ qua bởi `.gitignore`. Máy mới sẽ tự tạo chúng khi cần.
Giữ `sdkconfig.defaults` và `dependencies.lock` trong Git để tái lập cấu hình.
Build bằng bản ESP-IDF 5.5.x khác (ví dụ 5.5.6) sẽ làm dòng `idf: version` trong
`dependencies.lock` đổi theo; thay đổi này vô hại, các component vẫn giữ phiên bản đã khóa.

## 3. Phần cứng và nối OV7670

- Board ESP32-S3 có PSRAM; bản mặc định dành cho **N16R8/N8R8 dùng PSRAM Octal**.
- OV7670 **không FIFO**, xuất dữ liệu song song 8 bit.
- Cáp USB có truyền dữ liệu; dây camera ngắn, nguồn ổn định.
- Chưa nối camera vẫn có thể thử inference bằng ảnh tải lên web.

Nối theo đúng `CAM_PIN_*` trong [main/cam.c](main/cam.c):

| Chân OV7670 | Chân ESP32-S3 |
|---|---|
| 3.3V | 3V3 |
| GND | GND |
| SDA / SIOD | GPIO16 |
| SCL / SIOC | GPIO17 |
| XCLK | GPIO12 |
| PCLK | GPIO13 |
| HREF | GPIO15 |
| VSYNC | GPIO14 |
| D0 | GPIO4 |
| D1 | GPIO5 |
| D2 | GPIO6 |
| D3 | GPIO7 |
| D4 | GPIO8 |
| D5 | GPIO9 |
| D6 | GPIO10 |
| D7 | GPIO11 |
| RST | 3V3 |
| PWDN | GND |

GPIO19/20 dành cho USB native; bộ chân camera trên tránh hai chân này.
Đổi dây nối thì sửa `main/cam.c` tương ứng trước khi build.

## 4. Ubuntu — cài môi trường

Các lệnh trong mục Ubuntu chạy bằng Bash. Đặt ESP-IDF và repository ở đường
dẫn ngắn, không có dấu cách, ví dụ `~/esp/esp-idf` và `~/esp/esp32-s3-inference`.

### 4.1. Cách dùng Python hệ thống

Nếu đang ở Conda và muốn theo cách này, chạy `conda deactivate` trước.

```bash
sudo apt update
sudo apt install git wget flex bison gperf python3 python3-pip python3-venv \
  cmake ninja-build ccache libffi-dev libssl-dev dfu-util libusb-1.0-0

mkdir -p ~/esp
cd ~/esp
git clone -b v5.5 --recursive https://github.com/espressif/esp-idf.git
cd ~/esp/esp-idf
./install.sh esp32s3
source ./export.sh
idf.py --version
```

Nếu đã có đúng ESP-IDF v5.5 thì dùng lại, không clone đè lên thư mục cũ.
Mỗi terminal mới cần chạy `source ~/esp/esp-idf/export.sh`.
Xem thêm [hướng dẫn cài Linux của Espressif](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/get-started/linux-macos-setup.html).

### 4.2. Dùng Conda thay cho Python hệ thống

Đây là lựa chọn thay cho mục 4.1, đã thử với Python 3.11:

```bash
conda create -n esp32 -c conda-forge python=3.11 pip git cmake ninja -y
conda activate esp32

sudo apt update
sudo apt install flex bison gperf ccache libffi-dev libssl-dev dfu-util libusb-1.0-0

mkdir -p ~/esp
cd ~/esp
git clone -b v5.5 --recursive https://github.com/espressif/esp-idf.git
cd ~/esp/esp-idf
./install.sh esp32s3
source ./export.sh
```

Conda cung cấp Python/công cụ host; `install.sh` tải compiler Xtensa và tạo môi
trường Python riêng cho ESP-IDF trong `~/.espressif/`. Giữ lại env Conda `esp32`
vì môi trường ESP-IDF được tạo từ Python của env này.

Những lần mở terminal sau:

```bash
conda activate esp32
source ~/esp/esp-idf/export.sh
```

### 4.3. Nhận USB và cấp quyền

Cắm board rồi chạy:

```bash
lsusb
ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null
python -m serial.tools.list_ports -v
```

USB native thường là `/dev/ttyACM0`; USB-UART có thể là `/dev/ttyUSB0`.
Dùng cổng thực tế của máy bạn trong mọi lệnh dưới đây.

Nếu chưa có quyền đọc/ghi serial:

```bash
sudo usermod -aG dialout "$USER"
```

Đăng xuất Ubuntu rồi đăng nhập lại. Hoặc mở shell nhận nhóm ngay bằng:

```bash
newgrp dialout
id -nG
```

Kết quả phải có `dialout`. Sau `newgrp`, kích hoạt Conda/ESP-IDF lại nếu cần.
Xem [quyền serial trên Linux](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/get-started/establish-serial-connection.html#adding-user-to-dialout-or-uucp-on-linux).

## 5. Ubuntu — lấy code, build, nạp

Nếu tải ZIP từ GitHub, giải nén sao cho `CMakeLists.txt` nằm ngay trong thư mục
gốc bạn sẽ chạy `idf.py`. Nếu dùng Git, thay `URL_REPOSITORY_CUA_BAN` bằng URL thật:

```bash
cd ~/esp
git clone URL_REPOSITORY_CUA_BAN esp32-s3-inference
cd ~/esp/esp32-s3-inference
```

Trong terminal đã kích hoạt ESP-IDF:

```bash
python tools/verify_models.py
idf.py set-target esp32s3
idf.py menuconfig   # tùy chọn, xem bên dưới
idf.py build
```

`set-target` dùng khi khởi tạo project hoặc đổi chip; lệnh này xóa `build/` và
tạo lại `sdkconfig` từ `sdkconfig.defaults`. Các lần build tiếp chỉ cần `idf.py build`.
Mỗi lúc chỉ chạy một lệnh `idf.py` trong thư mục project.

Máy ít RAM (khoảng 8 GB) có thể bị đơ ở lần build đầu, vì Ninja chạy cùng lúc
(số luồng CPU + 2) tiến trình biên dịch. Khi đó, sau `set-target`, thay `idf.py build` bằng:

```bash
cmake --build build -j 4
```

Kết quả giống `idf.py build`, chỉ giới hạn 4 tiến trình; máy vẫn lag thì dùng `-j 2`.

`menuconfig` là tùy chọn: `sdkconfig.defaults` đã đặt sẵn PSRAM Octal
80 MHz, CPU 240 MHz và SSID trống (ESP tự phát AP). Chỉ mở khi cần điền
Wi-Fi nhà hoặc dùng board PSRAM Quad. Model không chọn trong `menuconfig`: firmware
luôn nhúng `checkpoints/ov7670/` (log boot in `model ov7670`). Trong `menuconfig`:

- `ESP32-S3 Infer`: để trống WiFi SSID để ESP tự phát AP, hoặc điền mạng 2,4 GHz.
- `Component config → ESP PSRAM`: PSRAM bật, **Octal**, 80 MHz cho N16R8.
- CPU mặc định: 240 MHz; camera mặc định QVGA 320×240 RGB565.
- Console phụ USB Serial/JTAG có sẵn trên cấu hình ESP32-S3 mặc định của IDF 5.5.
- **Không đổi mục `Build type`** (mục đầu tiên của menu): giữ
  `Default (binary application + 2nd stage bootloader)`. Chọn nhầm
  `Build app runs entirely in RAM` sẽ làm lỗi link bootloader (xem mục 13).

Flash mặc định chỉ sử dụng vùng 4 MB theo cấu hình đã thử; board N16R8 vẫn có
16 MB flash phần cứng. `partitions.csv` cấp 3 MB cho app; firmware khoảng 1,5 MB.

Giữ SSID trống là cách thử nhanh, không cần đưa mật khẩu Wi-Fi nhà vào code.
Cấu hình Wi-Fi cá nhân nằm trong file `sdkconfig` đã được Git bỏ qua.

Build thành công sẽ có `build/esp32s3_infer.bin`, bootloader và partition table.
Nạp đủ các thành phần bằng:

```bash
idf.py -p /dev/ttyACM0 flash monitor
```

Thoát monitor bằng **Ctrl+]**. Đóng monitor trước khi nạp ở terminal khác.

## 6. Windows — cài, build và nạp

### 6.1. Cài ESP-IDF v5.5

1. Mở [ESP-IDF Tools Installer cho Windows](https://dl.espressif.com/dl/esp-idf/).
2. Chọn bộ cài cho **ESP-IDF v5.5**. Online Installer tải các thành phần cần
   thiết; Offline Installer phù hợp khi cần tải trước trên máy khác.
3. Cài ở đường dẫn ngắn, không dấu cách, ví dụ `C:\Espressif`.
4. Chọn target ESP32-S3 nếu bộ cài hỏi target.
5. Sau khi cài, mở **ESP-IDF 5.5 PowerShell** (hoặc **ESP-IDF 5.5 CMD**) từ Start Menu.
   Dùng cửa sổ này để build và nạp.
6. Chạy `idf.py --version` và kiểm tra phiên bản 5.5.

PowerShell thông thường và terminal VS Code (kể cả khi Conda hiện `(base)`) không có
`idf.py` và sẽ báo `The term 'idf.py' is not recognized`. Muốn dùng terminal đang mở,
chạy hai dòng sau mỗi lần mở terminal mới (bộ cài mặc định ở `C:\Espressif`):

```powershell
$idfId = (Get-Content -Raw C:\Espressif\esp_idf.json | ConvertFrom-Json).idfSelectedId
. C:\Espressif\Initialize-Idf.ps1 -IdfId $idfId
```

Giữ dấu `. ` ở đầu dòng thứ hai, thiếu nó thì `idf.py` vẫn không dùng được. Sau đó
đừng chạy `conda activate` trong cùng terminal, vì Python của Conda sẽ đè lên Python
của ESP-IDF.

Tham khảo [hướng dẫn Windows chính thức](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/get-started/windows-setup.html).
Các lệnh bên dưới viết cho PowerShell native Windows.

### 6.2. Lấy code và xác định cổng COM

Tải ZIP repository rồi giải nén vào `C:\esp\esp32-s3-inference`, hoặc clone:

```powershell
New-Item -ItemType Directory -Force C:\esp | Out-Null
Set-Location C:\esp
git clone URL_REPOSITORY_CUA_BAN esp32-s3-inference
Set-Location C:\esp\esp32-s3-inference
```

Cắm ESP vào USB. Trong **Device Manager → Ports (COM & LPT)**, xem cổng vừa xuất
hiện, ví dụ `COM5`. Cũng có thể chạy trong ESP-IDF PowerShell:

```powershell
python -m serial.tools.list_ports -v
```

Nếu dùng cổng USB-UART, driver phụ thuộc chip USB-UART trên board. USB native
và USB-UART là hai cách kết nối khác nhau; chọn đúng cổng xuất hiện khi cắm board.

### 6.3. Build và nạp

Trong ESP-IDF PowerShell (hoặc terminal đã nạp ESP-IDF như mục 6.1), ở thư mục chứa `CMakeLists.txt`:

```powershell
python tools/verify_models.py
idf.py set-target esp32s3
idf.py menuconfig   # tùy chọn
idf.py build
idf.py -p COM5 flash monitor
```

Thay `COM5` bằng cổng thật. Thiết lập PSRAM/Wi-Fi giống mục Ubuntu; `menuconfig`
có thể bỏ qua và không được đổi mục `Build type` (mục 5). Máy khoảng 8 GB RAM:
thay `idf.py build` bằng `cmake --build build -j 4` để máy không bị đơ.
Thoát monitor bằng **Ctrl+]**. Firmware và checkpoint dùng chung giữa hai hệ điều hành.

## 7. Khi `Connecting...` rồi báo `No serial data received`

Lệnh đã mở cổng nhưng chưa bắt tay được với ROM bootloader. Thực hiện:

1. Giữ **BOOT**.
2. Trong lúc giữ BOOT, nhấn rồi thả **RST/EN**.
3. Thả BOOT.
4. Kiểm tra cổng lại: USB có thể đổi từ `ttyACM0` sang `ttyACM1`, hoặc sang COM khác.

Sau đó nạp từ thư mục `build`, bỏ bước tự reset trước khi nạp.
Các lệnh dưới dùng cú pháp **esptool 4.x đi kèm ESP-IDF 5.5**:

Ubuntu:

```bash
cd build
python -m esptool --chip esp32s3 -p /dev/ttyACM0 -b 115200 --before no_reset --after hard_reset write_flash "@flash_args"
cd ..
idf.py -p /dev/ttyACM0 monitor
```

Windows PowerShell:

```powershell
Set-Location build
python -m esptool --chip esp32s3 -p COM5 -b 115200 --before no_reset --after hard_reset write_flash "@flash_args"
Set-Location ..
idf.py -p COM5 monitor
```

Giữ dấu nháy quanh `"@flash_args"`, đặc biệt trong PowerShell. File này do IDF
tạo, chứa đúng offset và đường dẫn của bootloader, app, partition table.
Chỉ một file app `.bin` chưa thay thế được cả bộ file cần cho lần nạp đầu.

Nếu monitor hiện `DOWNLOAD(USB/UART0)` và `waiting for download`, thả BOOT hoàn
toàn rồi nhấn riêng **RST/EN** để chạy ứng dụng. Nếu vẫn kẹt ở chế độ nạp qua USB
native, có thể dùng `--after watchdog_reset` thay `--after hard_reset` khi nạp;
kiểm tra lại cổng sau khi thiết bị kết nối lại.

Nguồn: [chọn boot mode](https://docs.espressif.com/projects/esptool/en/release-v4/esp32s3/advanced-topics/boot-mode-selection.html),
[reset modes và @file](https://docs.espressif.com/projects/esptool/en/release-v4/esp32s3/esptool/advanced-options.html).

## 8. Thử bằng trình duyệt

Nếu để trống WiFi SSID trong menuconfig:

| Thông tin | Giá trị mặc định |
|---|---|
| Tên Wi-Fi ESP phát | `ESP32S3-INFER` |
| Mật khẩu AP | `12345678` |
| Trang chính | `http://192.168.4.1/` |
| Stream OV7670 | `http://192.168.4.1:81/stream` |

1. Kết nối máy tính/điện thoại vào mạng ESP (bằng biểu tượng Wi-Fi hoặc lệnh bên dưới).
2. Mạng này không cung cấp Internet. Nếu hệ điều hành hỏi, chọn giữ kết nối.
3. Mở trang chính, tải ảnh lên, nhập câu hỏi rồi bấm **Run**.
4. Xem bounding box, intent, đáp án và thời gian chạy trên chip.

Kết nối Wi-Fi ESP bằng lệnh. Ubuntu:

```bash
nmcli device wifi connect ESP32S3-INFER password 12345678
```

Windows PowerShell: tạo profile WPA2 một lần, các lần sau chỉ cần dòng `netsh wlan connect` cuối:

```powershell
$ssid = 'ESP32S3-INFER'; $pass = '12345678'
$xml = "$env:TEMP\wifi-$ssid.xml"
@"
<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
  <name>$ssid</name>
  <SSIDConfig><SSID><name>$ssid</name></SSID></SSIDConfig>
  <connectionType>ESS</connectionType>
  <connectionMode>manual</connectionMode>
  <MSM><security>
    <authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption><useOneX>false</useOneX></authEncryption>
    <sharedKey><keyType>passPhrase</keyType><protected>false</protected><keyMaterial>$pass</keyMaterial></sharedKey>
  </security></MSM>
</WLANProfile>
"@ | Set-Content -Encoding ASCII $xml
netsh wlan add profile filename="$xml" user=current
netsh wlan connect name="$ssid"
```

Thành công khi `netsh` in `Connection request was completed successfully`. Nếu đã đổi
`SSID cua AP du phong` / `Mat khau AP du phong` trong menuconfig thì sửa `$ssid` / `$pass`.
Quay lại Wi-Fi nhà: `netsh wlan connect name="TEN_WIFI_NHA"` (Ubuntu: `nmcli connection up TEN_WIFI_NHA`).

Máy chỉ có một card Wi-Fi sẽ mất Internet trong lúc nối vào ESP. Muốn vừa có Internet
vừa dùng ESP, điền Wi-Fi nhà vào `ESP32-S3 Infer → WiFi SSID / WiFi password` rồi mở IP in trong log.

Ví dụ câu hỏi:

- `Có bao nhiêu chai trong ảnh?`
- `Có cốc trong ảnh không?`
- `Trong ảnh có những đồ vật gì?`
- `Điện thoại ở đâu?`
- `Hôm nay thời tiết thế nào?`

Đây là ví dụ kiểm tra hành vi, không bảo đảm model sẽ trả đúng mọi câu/ảnh.
Nếu cấu hình ESP vào Wi-Fi nhà, dùng **IP được in trong log**, thay vì IP AP trên.
ESP32-S3 dùng Wi-Fi 2,4 GHz; máy tính và ESP cần có đường kết nối đến nhau.

Log nên có `detection OK`, `textcnn OK`; nếu camera có mặt sẽ có
`Detected OV7670 camera` và `Camera stream: ...`. USB kết nối lại trong lúc boot
có thể làm mất các dòng log đầu; nhấn RST khi monitor đã mở để xem lại.

**Camera trong firmware hiện chỉ dùng để stream/chụp ảnh xem trước.** Nút Run
chạy ảnh tải lên trình duyệt. Chưa có luồng camera → detection tự động và chưa
có endpoint `/ask`. Muốn nối camera trực tiếp phải chuyển frame RGB565 sang
RGB888 rồi gọi `infer_detect()`; vẫn cần trả framebuffer cho driver.

Từ lúc `/run` bắt đầu nhận ảnh đến khi trả kết quả, stream tạm dừng rồi tự chạy lại: mã hóa JPEG song song
làm detection chậm từ ~3,9 s lên ~12,3 s, vượt giới hạn 10 s.

## 9. Công cụ Python — chuẩn bị trên Ubuntu và Windows

Các công cụ không cần GPU, CUDA hoặc PyTorch. Có thể tạo env riêng bằng Python
đang có trong terminal ESP-IDF; dùng terminal riêng cho công cụ để thuận tiện
giữ môi trường build ESP-IDF ở cửa sổ khác.

Ubuntu, tại thư mục gốc repository:

```bash
python -m venv .venv-infer
.venv-infer/bin/python -m pip install -r requirements.txt
```

Windows, tại thư mục gốc repository trong ESP-IDF PowerShell:

```powershell
python -m venv .venv-infer
.\.venv-infer\Scripts\python.exe -m pip install -r requirements.txt
```

Các lệnh dùng trực tiếp executable trong env nên không cần thay ExecutionPolicy
của PowerShell. Gói Python được ghim phiên bản trong `requirements.txt`;
LiteRT 2.4.0 có wheel cho Python 3.11 trên Linux và Windows x64
([các bản phân phối](https://pypi.org/project/ai-edge-litert/2.4.0/#files)).

### 9.1. Gửi ảnh tới ESP

Đặt ảnh tự chuẩn bị vào `input_images/`. Kết nối máy vào Wi-Fi ESP hoặc dùng
IP ESP trên mạng LAN. Cài dependency Python trước khi chuyển sang AP không có Internet.

Ubuntu:

```bash
.venv-infer/bin/python tools/infer_esp.py --image input_images/1.jpg --question "Có bao nhiêu chai trong ảnh?"
.venv-infer/bin/python tools/infer_esp.py --images input_images --question "Trong ảnh có những đồ vật gì?" --url http://192.168.4.1
```

Windows:

```powershell
.\.venv-infer\Scripts\python.exe tools/infer_esp.py --image input_images/1.jpg --question "Có bao nhiêu chai trong ảnh?"
.\.venv-infer\Scripts\python.exe tools/infer_esp.py --images input_images --question "Trong ảnh có những đồ vật gì?" --url http://192.168.4.1
```

Script đổi ảnh về RGB888 320×240, bỏ dấu câu hỏi giống trang web, rồi gọi `/run`
tuần tự từng ảnh. **Detection và TextCNN vẫn chạy trên ESP**, không chạy trên PC.
Kết quả JSON và PNG có bounding box nằm trong `results/esp32/`.

### 9.2. Inference checkpoint trên CPU, không cần ESP

Ubuntu:

```bash
.venv-infer/bin/python tools/infer_pc.py --images input_images --question "Trong ảnh có gì?"
.venv-infer/bin/python tools/infer_pc.py --image input_images/1.jpg --question "Có bao nhiêu chai?"
```

Windows:

```powershell
.\.venv-infer\Scripts\python.exe tools/infer_pc.py --images input_images --question "Trong ảnh có gì?"
.\.venv-infer\Scripts\python.exe tools/infer_pc.py --image input_images/1.jpg --question "Có bao nhiêu chai?"
```

Công cụ dùng đúng bộ `checkpoints/ov7670/` mà firmware nhúng. Kết quả nằm trong `results/pc/ov7670/`.
Các trường `ms_det`, `ms_intent` ở chế độ này đo **trên CPU máy tính**, không phải ESP.
Dùng `--conf 0.5` để tăng ngưỡng confidence hoặc `--output DUONG_DAN` để đổi nơi lưu.
`--conf 0.001` tạo nhiều box yếu hơn; không đồng nghĩa model tốt hơn trên ảnh thật.

## 10. API của firmware

```text
GET  /                Giao diện web
POST /run             Inference từ RGB888 + câu hỏi ASCII
POST /run?img=<số>    Hỏi tiếp trên ảnh đã gửi: body chỉ có câu hỏi
GET  :81/stream       Camera MJPEG
```

Body `/run` không phải JSON hay JPEG: **230.400 byte RGB888** (320×240×3,
theo hàng, R-G-B) nối với câu hỏi ASCII không dấu, tối đa 512 byte.
`tools/infer_esp.py` xử lý định dạng này tự động.

Phản hồi minh họa định dạng, không phải kết quả cố định:

```json
{
  "ms_det": 3780,
  "ms_intent": 2,
  "det": "run",
  "img": 1,
  "dets": [{"c": "phone", "s": 0.8, "b": [0.2, 0.3, 0.5, 0.7]}],
  "intent": "COUNT",
  "answer": "Có 1 điện thoại."
}
```

Luồng `/run` bỏ các bước thừa nhưng giữ nguyên đáp án:

- `det` = `run` (vừa chạy detection), `cache` (ảnh giống hệt từng byte ảnh trước, dùng lại box
  đã tính; model tất định nên kết quả giống chạy lại) hoặc `skip` (intent `OUT_OF_SCOPE`,
  đáp án không dùng box nên không chạy detection, `dets` rỗng nếu ảnh chưa có box).
- `img` là số thứ tự ảnh ESP đang giữ. Trang web hỏi tiếp trên cùng ảnh bằng
  `POST /run?img=<số>` chỉ kèm câu hỏi, khỏi tải lại 230 KB. ESP khởi động lại hoặc
  máy khác gửi ảnh khác thì số không khớp, ESP trả lỗi 400 và trang web gửi lại cả ảnh.
- Stream MJPEG tạm dừng ngay từ lúc nhận ảnh, không chỉ lúc chạy model, để nhường Wi-Fi và CPU.

`b` là `[x1,y1,x2,y2]` chuẩn hóa 0..1. Class theo thứ tự:
`bottle cup phone book mouse box toy_car`. Intent:
`COUNT EXIST LIST LOCATION OUT_OF_SCOPE`.

## 11. Checkpoint và thay model

Xem [checkpoints/README.md](checkpoints/README.md) để biết kích thước, nguồn dữ liệu và kết quả đánh giá.

Firmware nhúng bộ duy nhất `checkpoints/ov7670/` khi build:

- `det_int8.tflite`, `textcnn_int8.tflite` được nhúng thành mảng căn hàng 16 byte.
- `vocab.cc/.h` được biên dịch thẳng.
- `config.json` cấp ngưỡng, NMS và cách decode, cùng file `tools/infer_pc.py` đọc,
  nên firmware và PC luôn dùng một hậu xử lý.

| Mục | Giá trị |
|---|---|
| Detection input | `1×240×320×3`, int8, NHWC |
| Tiền xử lý | RGB/255, quantize bằng scale/zero-point của tensor |
| Detection output | `1×30×40×12`, int8 |
| Decode tâm box | `(2*sigmoid(t) - 0.5 + cell) / grid` |
| Score | top-2 class mỗi ô, `sigmoid(obj) * p(class)` |
| Ngưỡng / NMS IoU / tối đa box | 0,3 / 0,6 / 100 |
| Tensor arena | 3.691 KB (đo với v13 trên board; cùng graph 45 operator) |
| TextCNN input / output | `1×32` int32 / `1×5` int8 |
| Token | 0 = padding, 1 = unknown, `vocab[k]` có id `k+2` (291 từ) |

Mọi ô vượt ngưỡng đều được giữ lại, sắp xếp theo score rồi mới NMS và cắt còn số box tối đa.

Detection có 4 lớp depthwise conv dilation 2. Kernel ESP-NN của esp-tflite-micro chỉ
tăng tốc dilation 1, các lớp này rơi về kernel tham chiếu và mất 12,1 s / 15,3 s.
`main/dw_conv.cc` tách mỗi lớp thành 4 conv thường trên 4 lưới con rồi chạy
ESP-NN, kết quả giống từng bit. ESP-NN cũng được bật chế độ hai lõi.

Thay model: chép file mới đè lên `checkpoints/ov7670/` (giữ nguyên tên 5 file), sửa
`config.json` nếu cách decode khác, cập nhật SHA-256 trong `checkpoints/manifest.json` rồi chạy
`tools/verify_models.py`. Model khác kiến trúc cần đo lại arena (log `arena dung ... KB`)
và sửa `DET_ARENA_KB`. Nếu thiếu operator, `AllocateTensors` sẽ báo lỗi; khi đó thêm
vào `REGISTER_OPS` trong `main/model_config.h`.
Bật `ESP32-S3 Infer → Log thoi gian tung loai op` để xem thời gian từng op qua serial.

## 12. Kết quả kiểm thử đã có

Trên ESP32-S3 N16R8 + OV7670, ESP-IDF 5.5, 4 ảnh thật (chạy ảnh nhúng sẵn, đọc kết quả qua serial).
Số đo với model v13 trước đây; `ov7670` có cùng graph detection nên dự kiến cùng tốc độ:

| Chỉ số | v13 |
|---|---|
| Detection, không Wi-Fi/camera | 3,52 s |
| Detection, Wi-Fi AP + camera bật | 3,78 s |
| Như trên, stream MJPEG đang mở và tạm dừng khi chạy | 3,89 s |
| Stream mở và không tạm dừng (trước bản sửa) | 12,3 s |
| TextCNN | 9–11 ms |
| Box, class, thứ tự, intent so với `tools/infer_pc.py` | khớp 4/4 ảnh |

Trước khi thêm `dw_conv.cc`, detection mất 15,4 s/ảnh.

Đây là kiểm thử khả năng chạy, **không phải độ chính xác detection trên dataset có nhãn**.
Độ chính xác trên 20 ảnh OV7670 có nhãn nằm ở [checkpoints/README.md](checkpoints/README.md).

`ov7670` chưa nạp lên board. Đã kiểm trên PC ngày 28/11 với 20 ảnh OV7670 và 10.088 câu hỏi
(BTC train/test, challenge, câu kiểu chung kết):

| Khâu của firmware | So với model gốc (TFLite, `tools/infer_pc.py`) |
|---|---|
| TFLite Micro (runtime của firmware, kernel tham chiếu), detection | Output int8 giống hệt, 20/20 ảnh |
| TFLite Micro, TextCNN | Lệch ±1 mức lượng tử ở 22/10.088 câu, không câu nào đổi intent |
| `main/logic.c` biên dịch trên máy tính: LUT input | 256/256 giá trị |
| Decode + NMS | 20/20 ảnh cùng box, class, thứ tự; tọa độ/score lệch ≤ 1,2e-7 |
| Tokenize (chuỗi từ trang web và từ `infer_esp.py`) | 10.088/10.088 câu |
| `make_answer` | 880/880 câu trả lời (20 ảnh × 44 câu) |

Kernel ESP-NN tối ưu cho ESP32-S3 chỉ kiểm được trên board; v13 (cùng graph) đã khớp PC 4/4 ảnh
qua serial. Sau khi nạp `ov7670`, chạy `tools/infer_esp.py` trên vài ảnh, so với `tools/infer_pc.py`
và đo lại thời gian ở bảng trên.

TextCNN của v13 từng phân loại sai một số câu LIST tự nhiên (`Trong ảnh có những đồ vật gì?`,
`Trong ảnh có gì?`, `Kể tên các đồ vật` ra `OUT_OF_SCOPE`). TextCNN hiện tại trả `LIST` cho
các câu này; đúng 43/44 câu kiểu chung kết tự viết (v13: 34/44).

## 13. Lỗi thường gặp

| Hiện tượng | Kiểm tra / cách xử lý |
|---|---|
| `idf.py: command not found` / `The term 'idf.py' is not recognized` | Ubuntu: activate Conda nếu dùng, rồi source `export.sh`; Windows: mở ESP-IDF 5.5 PowerShell/CMD, hoặc chạy hai dòng nạp môi trường ở mục 6.1 |
| `cmake must be available` | Ubuntu Conda: activate đúng env trước khi source IDF; kiểm tra `cmake --version` |
| `PermissionError: [WinError 32]` với `build\.ninja_deps` | Một lệnh `idf.py`/build khác đang chạy trong cùng thư mục; chờ nó xong hoặc đóng nó rồi chạy lại |
| `undefined reference to bootloader_utility_...` khi link `bootloader.elf` | `Build type` trong `sdkconfig` đã bị đổi sang `Build app runs entirely in RAM`. Xóa `sdkconfig` (Windows `del sdkconfig`, Ubuntu `rm sdkconfig`) rồi chạy `idf.py set-target esp32s3` |
| Máy đơ, hết RAM khi build | Build bằng `cmake --build build -j 4` (hoặc `-j 2`) thay cho `idf.py build`, xem mục 5 |
| Cổng `not readable`, `Permission denied` | Ubuntu: thêm `dialout`, mở phiên nhận nhóm mới, kích hoạt môi trường lại |
| Không thấy cổng | Kiểm tra cáp dữ liệu/cổng USB; dùng `serial.tools.list_ports`, kiểm tra lại sau BOOT+RST |
| `No serial data received` | Vào download mode và dùng `--before no_reset` như mục 7 |
| `waiting for download` | Thả BOOT, nhấn riêng RST; hoặc rút/cắm lại USB khi BOOT đã được thả |
| `port busy` | Đóng serial monitor/IDE khác đang giữ cổng |
| `Failed to connect to component registry` | Lần build đầu cần Internet để tải component; kiểm tra DNS/proxy rồi chạy lại build |
| `AllocateTensors loi` / thiếu operator | Kiểm tra `REGISTER_OPS`, `RESOLVER_SIZE`, model đúng phiên bản và dung lượng arena |
| Detection chậm hơn bảng mục 12 | Bật log thời gian từng op (mục 11); kernel tham chiếu thường chậm hơn ESP-NN hàng chục lần |
| Không cấp phát được PSRAM | Kiểm tra module có PSRAM, đúng Octal/Quad và `CONFIG_SPIRAM` |
| I2C NACK khi boot camera | Đọc các dòng sau: nếu nhận OV7670 và `cam config ok`, thử stream; nếu không nhận, kiểm tra SDA/SCL/nguồn/reset/dây |
| RF calibration fallback lần đầu | Driver sẽ thử hiệu chỉnh lại; đọc log sau đó để biết Wi-Fi đã lên chưa |
| `/run` trả 400 | Body phải là RGB888 230.400 byte + câu hỏi ASCII, không gửi trực tiếp JPEG/JSON |
| Python bị timeout tới ESP | Máy chưa ở AP ESP hoặc sai IP LAN; mở trang ESP trong trình duyệt để kiểm tra đường kết nối |
| `Returned from app_main()` | Bình thường: HTTP và camera tiếp tục chạy trong các task đã tạo |

## 14. Kiểm tra trước khi chia sẻ

Kiểm tra model, không cần cài dependency Python ngoài:

```bash
python tools/verify_models.py
```

Kiểm thử logic C trên Ubuntu có GCC:

```bash
gcc -I main test/test_logic.c main/logic.c -lm -o /tmp/esp32-infer-logic-test
/tmp/esp32-infer-logic-test
```

Build sạch từ máy mới là kiểm tra quan trọng cho firmware. `dependencies.lock`
đi kèm khóa phiên bản component; không cần copy `managed_components/` từ máy cũ.

## 15. Đưa lên GitHub

Tạo một repository trống trên GitHub. Trong **thư mục này**, thay
`URL_REPOSITORY_CUA_BAN` bằng URL thật rồi chạy bằng Git Bash/Bash hoặc PowerShell:

```bash
git init -b main
git add .
git status --short
git commit -m "Add ESP32-S3 inference firmware and checkpoints"
git remote add origin URL_REPOSITORY_CUA_BAN
git push -u origin main
```

Kiểm tra danh sách `git status` trước commit: chỉ đưa source, checkpoint và tài
liệu của gói lên repository. File `sdkconfig` có thể chứa mật khẩu Wi-Fi cá nhân
và đã nằm trong `.gitignore`. Người clone tạo lại file này từ `sdkconfig.defaults`.
Các checkpoint hiện đều nhỏ hơn 1 MB/file, có thể lưu bằng Git thông thường.

## Nguồn

- Firmware kế thừa [Edge AI Challenge baseline](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline), giữ giấy phép [MIT](LICENSE).
- [ESP-IDF 5.5](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/).
- [Espressif TFLite Micro / ESP-NN](https://github.com/espressif/esp-tflite-micro).
- [Driver esp32-camera](https://github.com/espressif/esp32-camera).
- [LiteRT Python runtime](https://pypi.org/project/ai-edge-litert/2.4.0/).
