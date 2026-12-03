# OpenReel Step 1 OCR - Gói Chuyển Máy Windows

Gói này chỉ chạy bước 1:

```text
Video -> PaddleOCR -> *.keyframes.gpu.timeline.json
```

Nó không bao gồm bước dịch Ollama hoặc tạo `draft_content.json` cho CapCut.

## Thành phần đã đóng gói

- Script OCR canonical `video_ocr_timeline_v4_smooth_fix3_no_flicker.py`.
- Script cài CPU/GPU và kiểm tra môi trường.
- Model Chinese PP-OCRv4 detection/recognition và angle classifier, nếu file
  `PACKAGE-MANIFEST.json` ghi `bundledChineseModels: true`.

Không đóng gói `.venv`, Python, NVIDIA driver, CUDA hoặc cuDNN vì các thành phần
này phụ thuộc hệ điều hành, driver và phần cứng của máy đích.

Sau khi chép ZIP sang máy đích, có thể đối chiếu checksum đi kèm bằng:

```powershell
Get-FileHash -Algorithm SHA256 .\openreel-step1-ocr-windows.zip
```

## Cách 1: Chạy bằng CPU

1. Cài Python 3.10 x64 từ <https://www.python.org/downloads/release/python-31011/>.
   Khi cài, bật `Install launcher for all users` và `Add Python to PATH`.
2. Giải nén gói vào đường dẫn ngắn, ví dụ `D:\openreel-step1-ocr`.
3. Mở Command Prompt trong thư mục đã giải nén và chạy:

```bat
setup-cpu.cmd
```

CPU dễ cài hơn nhưng OCR video dài sẽ chậm đáng kể.

## Cách 2: Chạy bằng NVIDIA GPU (CUDA 11.8)

Máy đích cần GPU NVIDIA và driver hoạt động. Kiểm tra trước:

```bat
nvidia-smi
```

Sau đó cài lần lượt:

1. Python 3.10 x64.
2. CUDA Toolkit 11.8 từ NVIDIA CUDA Toolkit Archive:
   <https://developer.nvidia.com/cuda-11-8-0-download-archive>.
3. cuDNN 8.6 cho CUDA 11.x từ NVIDIA cuDNN Archive:
   <https://developer.nvidia.com/rdp/cudnn-archive>.
4. Giải nén cuDNN và chép nội dung các thư mục `bin`, `include`, `lib` vào các
   thư mục tương ứng của:

```text
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
```

5. Đảm bảo hai file sau tồn tại:

```text
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\cudnn_ops_infer64_8.dll
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\zlibwapi.dll
```

`zlibwapi.dll` là dependency Windows của cuDNN. Làm theo mục zlib trong hướng
dẫn cài cuDNN của NVIDIA nếu gói cuDNN tải về chưa có file này:
<https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-860/install-guide/index.html>.

6. Chạy:

```bat
setup-gpu-cu118.cmd
```

Script sẽ tạo `.venv` cục bộ và cài đúng bộ đang dùng ở máy nguồn:

```text
Python 3.10 x64
PaddlePaddle GPU 2.6.1 (CUDA 11.8)
PaddleOCR 2.9.1
NumPy 1.26.4
OpenCV headless 4.10.0.84
Pillow 11.0.0
```

Nguồn wheel Paddle GPU là index CUDA 11.8 chính thức của PaddlePaddle:
<https://www.paddlepaddle.org.cn/packages/stable/cu118/paddlepaddle-gpu/>.

Nếu CUDA nằm ở thư mục khác, đặt biến trước khi setup:

```bat
set "CUDA_PATH=D:\NVIDIA\CUDA\v11.8"
setup-gpu-cu118.cmd
```

## Kiểm tra

```bat
verify-environment.cmd
```

GPU đúng sẽ in:

```text
PaddlePaddle GPU: 2.6.1
CUDA build: True
CUDA devices: 1
Environment verification passed.
```

Nếu gói không có model, máy đích cần Internet trong lần đầu và chạy:

```bat
download-models.cmd
```

## Chạy OCR

Nên thử 10 giây trước:

```bat
run-video-ocr.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.first10.keyframes.gpu.timeline.json" ^
  --start-time 0 ^
  --end-time 10 ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --motion-keyframe-density adaptive ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

Sau khi kiểm tra kết quả, bỏ `--start-time` và `--end-time` để chạy toàn video:

```bat
run-video-ocr.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.keyframes.gpu.timeline.json" ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --motion-keyframe-density adaptive ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

Nếu cần chuẩn bị frame và mask cho bước xóa chữ bằng ProPainter, thêm
`--inpaint-assets-zip` ngay trong lần OCR này:

```bat
run-video-ocr.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.keyframes.gpu.timeline.json" ^
  --inpaint-assets-zip "D:\video\input.inpaint-assets.zip" ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --motion-keyframe-density adaptive ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

ZIP có cấu trúc:

```text
frames/0000.jpg
frames/0001.jpg
masks/0000.png
masks/0001.png
manifest.json
```

Mask không có chữ là ảnh đen. Mask có chữ là ảnh đen với vùng OCR cần xóa tô
trắng và được nới thêm 2 px. Tên file trong ZIP luôn bắt đầu từ `0000`;
`manifest.json` lưu frame gốc tương ứng khi chỉ OCR một khoảng bằng
`--start-time/--end-time`.

Frame mặc định là JPEG quality 95 để giảm dung lượng. Dùng
`--inpaint-frame-format png` nếu cần frame lossless. Không truyền
`--inpaint-assets-zip` thì luồng OCR và JSON hoạt động y như trước.

Không cần kích hoạt `.venv`; `run-video-ocr.cmd` luôn dùng Python nằm trong gói.

## Lỗi thường gặp

- `No matching distribution`: phải dùng Python 3.10 x64 và chạy đúng file
  `setup-gpu-cu118.cmd`; không dán URL ở dạng Markdown `[https://...]`.
- `Could not locate cudnn_ops_infer64_8.dll`: cuDNN chưa được chép vào CUDA
  `bin`, hoặc `CUDA_PATH` đang trỏ sai.
- `Could not locate zlibwapi.dll`: thiếu zlib dependency của cuDNN trong CUDA
  `bin`.
- `CUDA build: False`: đang cài Paddle CPU. Xóa `.venv` của gói rồi chạy lại
  `setup-gpu-cu118.cmd`.
- Không có `nvidia-smi`: cài/cập nhật NVIDIA driver trước khi cài CUDA.
