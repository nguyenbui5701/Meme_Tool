# OpenReel OCR + ProPainter - Gói chuyển máy Windows

Gói này chứa code để chạy hai bước:

```text
Video -> PaddleOCR -> JSON + ZIP frame/mask
Video + JSON + ZIP frame/mask -> ProPainter -> video sạch chữ Trung
```

Gói không chứa thư viện Python, môi trường `.venv`, model PaddleOCR, weights
ProPainter, mã nguồn ProPainter chính thức, CUDA, cuDNN, FFmpeg hoặc driver
NVIDIA. Những thành phần này phụ thuộc máy đích và được cài theo hướng dẫn dưới
đây. Không cần cài OpenReel hoặc Node.js để chạy hai bước này.

## Yêu cầu máy đích

- Windows 10/11 x64.
- GPU NVIDIA. Cấu hình đã kiểm tra: CUDA 11.8, PyTorch 2.1.2 và Paddle GPU 2.6.1.
- Python 3.10 x64.
- Internet cho lúc cài và tải model/weights lần đầu.
- Khoảng 15 GB ổ đĩa trống cho hai môi trường, source và weights.

ProPainter dùng giấy phép phi thương mại của tác giả. Xem giấy phép trong repo
được tải về tại `third-party\ProPainter\LICENSE`.

## 1. Kiểm tra file nén

Sau khi chép ZIP sang máy mới:

```powershell
Get-FileHash -Algorithm SHA256 .\openreel-ocr-propainter-windows.zip
Get-Content .\openreel-ocr-propainter-windows.zip.sha256
```

Hai mã SHA256 phải giống nhau. Giải nén vào đường dẫn ngắn, ví dụ:

```text
D:\openreel-ocr-clean
```

Không chạy trực tiếp các file `.cmd` bên trong ZIP.

## 2. Cài phần mềm hệ thống

### Python và Git

Cài Python 3.10 x64 từ:

<https://www.python.org/downloads/release/python-31011/>

Trong trình cài, bật `Install launcher for all users` và `Add Python to PATH`.
Cài Git bằng một trong hai cách:

```powershell
winget install --id Git.Git -e
```

hoặc tải tại <https://git-scm.com/download/win>.

Mở terminal mới và kiểm tra:

```bat
py -3.10 --version
git --version
nvidia-smi
```

### FFmpeg

```powershell
winget install --id Gyan.FFmpeg -e
```

Mở terminal mới rồi kiểm tra:

```bat
ffmpeg -version
ffprobe -version
```

### CUDA và cuDNN cho PaddleOCR

1. Cài CUDA Toolkit 11.8:
   <https://developer.nvidia.com/cuda-11-8-0-download-archive>.
2. Cài cuDNN 8 cho CUDA 11.x:
   <https://developer.nvidia.com/rdp/cudnn-archive>.
3. Chép các thư mục `bin`, `include`, `lib` của cuDNN vào:

```text
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
```

4. Kiểm tra ba DLL:

```text
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\cudnn64_8.dll
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\cudnn_ops_infer64_8.dll
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\zlibwapi.dll
```

Nếu CUDA nằm ở đường dẫn khác, đặt biến trong cửa sổ Command Prompt trước khi
chạy setup hoặc run:

```bat
set "CUDA_PATH=D:\NVIDIA\CUDA\v11.8"
```

PyTorch CUDA được cài từ wheel `cu118`; nó vẫn cần NVIDIA driver tương thích,
nhưng không cần một bản CUDA Toolkit thứ hai.

## 3. Tạo môi trường PaddleOCR

Mở Command Prompt trong thư mục đã giải nén:

```bat
setup-ocr-gpu-cu118.cmd
```

Script tạo `.venv-ocr` và cài:

```text
PaddlePaddle GPU 2.6.1 (CUDA 11.8)
PaddleOCR 2.9.1
NumPy 1.26.4
OpenCV headless 4.10.0.84
Pillow 11.0.0
```

Máy không có NVIDIA có thể chạy `setup-ocr-cpu.cmd`, nhưng OCR video sẽ chậm.
ProPainter vẫn được khuyến nghị chạy trên NVIDIA GPU.

Tải model Chinese PP-OCRv4 trong lần đầu:

```bat
download-ocr-models.cmd
```

Model được lưu trong cache của người dùng tại `%USERPROFILE%\.paddleocr`.

## 4. Cài ProPainter

```bat
setup-propainter-cu118.cmd
```

Script này tải đúng revision ProPainter đã được kiểm tra, tạo môi trường riêng
tại `third-party\ProPainter\.venv`, rồi cài:

```text
PyTorch 2.1.2 + CUDA 11.8
Torchvision 0.16.2 + CUDA 11.8
NumPy 1.26.4
OpenCV 4.10.0.84
các dependency trong requirements.txt chính thức của ProPainter
```

Weights `raft-things.pth`, `recurrent_flow_completion.pth` và `ProPainter.pth`
được tự tải trong lần chạy xóa chữ đầu tiên và lưu tại
`third-party\ProPainter\weights`.

Kiểm tra hai môi trường:

```bat
verify-ocr.cmd
verify-propainter.cmd
```

## 5. Chạy PaddleOCR

Nên thử 10 giây trước:

```bat
run-video-ocr.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.first10.json" ^
  --inpaint-assets-zip "D:\video\input.first10.inpaint-assets.zip" ^
  --start-time 0 ^
  --end-time 10 ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --motion-keyframe-density adaptive ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

Sau khi kiểm tra, chạy toàn video:

```bat
run-video-ocr.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.json" ^
  --inpaint-assets-zip "D:\video\input.inpaint-assets.zip" ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --motion-keyframe-density adaptive ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

`--inpaint-assets-zip` là tùy chọn. Bỏ argument này nếu chỉ cần JSON và không
muốn lưu frame/mask. Nếu sẽ chạy ProPainter, nên giữ ZIP vì mask trong đó được
tạo trực tiếp từ kết quả OCR đã duyệt.

Mặc định các creator handle dạng `@...`/meme credit có CJK bị loại. Dùng
`--keep-watermark-handles` nếu muốn giữ chúng thành segment OCR.

## 6. Kiểm tra kế hoạch và xóa chữ bằng ProPainter

Kiểm tra input, task và số chunk mà chưa chạy model:

```bat
run-video-clean.cmd "D:\video\input.mp4" "D:\video\input.json" ^
  --output "D:\video\input.clean.mp4" ^
  --inpaint-assets-zip "D:\video\input.inpaint-assets.zip" ^
  --performance-profile balanced ^
  --plan-only
```

Chạy thật:

```bat
run-video-clean.cmd "D:\video\input.mp4" "D:\video\input.json" ^
  --output "D:\video\input.clean.mp4" ^
  --inpaint-assets-zip "D:\video\input.inpaint-assets.zip" ^
  --engine propainter ^
  --device cuda:0 ^
  --fp16 ^
  --performance-profile balanced
```

Wrapper đặt fallback mặc định là OpenCV để không yêu cầu LaMa. Có thể truyền
`--fallback-engine none` nếu muốn dừng ngay khi một ROI không chạy được bằng
ProPainter. Exit code `3` nghĩa là video đã được tạo nhưng có ít nhất một chunk
dùng fallback; exit code `2` là lỗi input hoặc môi trường.

Không cần activate môi trường. Hai file `run-*.cmd` luôn chọn đúng Python.

## Lỗi thường gặp

- `No matching distribution`: đang dùng sai Python; kiểm tra `py -3.10` và bản
  Python x64.
- `cudnn_ops_infer64_8.dll` hoặc `zlibwapi.dll`: cài/chếp thiếu cuDNN vào CUDA
  11.8 hoặc `CUDA_PATH` trỏ sai.
- `CUDA devices: 0`: driver/GPU chưa hoạt động; kiểm tra `nvidia-smi`.
- `ffmpeg was not found`: mở terminal mới sau khi cài FFmpeg hoặc thêm thư mục
  chứa `ffmpeg.exe` và `ffprobe.exe` vào PATH.
- `ProPainter entrypoint not found`: chạy lại `setup-propainter-cu118.cmd` trong
  đúng thư mục gói.
- Lần ProPainter đầu đứng lâu ở phần load/download: chờ ba weights tải xong;
  những lần sau dùng lại cache trong `third-party\ProPainter\weights`.
- CUDA OOM: giữ `--fp16`, thử `--performance-profile fast`, hoặc giảm
  `--chunk-frames 32 --propainter-subvideo-length 12`.
