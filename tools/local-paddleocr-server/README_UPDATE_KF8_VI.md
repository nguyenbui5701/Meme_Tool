# OpenReel OCR KF8 - Goi cap nhat code Windows

Day la goi **cap nhat code**, khong phai bo cai dat day du. Goi khong chua Python,
venv, model PaddleOCR, CUDA hay cuDNN. May dich phai da chay duoc buoc 1 bang
phien ban cu.

## Cap nhat tu dong

1. Giai nen ZIP vao mot thu muc rieng.
2. Dong cac cua so OCR dang chay.
3. Mo Command Prompt trong thu muc vua giai nen va chay:

```bat
install-kf8-update.cmd "D:\duong-dan\toi\thu-muc-tool-OCR-cu"
```

Thu muc dich la noi dang co file
`video_ocr_timeline_v4_smooth_fix3_no_flicker.py`. Installer tao ban sao luu:

```text
video_ocr_timeline_v4_smooth_fix3_no_flicker.pre-kf8.py
```

sau do chep code KF8 va chay kiem tra. Installer khong xoa model, venv hoac JSON
cu.

Moi truong da kiem thu: Python 3.10, PaddleOCR 2.9.1, PaddlePaddle GPU 2.6.1
(CUDA 11.8), NumPy 1.26.4, OpenCV headless 4.10.0.84 va Pillow 11.0.0.
`requirements-kf8.txt` chi la moc doi chieu cho thu vien Python; no khong chua
PaddlePaddle GPU va installer khong tu dong chay pip.

Neu Python cua PaddleOCR nam o vi tri rieng, dat bien nay truoc khi cai/kiem tra:

```bat
set "OPENREEL_OCR_PYTHON=D:\duong-dan\venv\Scripts\python.exe"
install-kf8-update.cmd "D:\duong-dan\toi\thu-muc-tool-OCR-cu"
```

## Kiem tra

Trong thu muc tool da cap nhat:

```bat
verify-kf8-update.cmd
```

Ket qua dung co dong:

```text
Pipeline: KF8
KF8 update verification passed.
```

## Chay mot video

```bat
run-video-ocr-kf8.cmd "D:\video\input.mp4" ^
  --output "D:\video\input.kf8.json" ^
  --tracking-mode keyframes ^
  --motion-profile smooth ^
  --sample-step-frames 1 ^
  --ocr-scale 1.0
```

Wrapper tu tim Python theo thu tu: `OPENREEL_OCR_PYTHON`, `.venv` canh tool,
venv repo OpenReel, roi `python` trong PATH. Neu co model trong thu muc `models`,
wrapper tu truyen duong dan model; neu khong, PaddleOCR tiep tuc dung model cache
cu cua may.

## Chay nhieu video tuan tu

Mo `run_ocr_batch_kf8.cmd`, them cac dong trong khu vuc job list:

```bat
call :run "D:\video\a.mp4" "D:\video\a.kf8.json"
call :run "D:\video\b.mp4" "D:\video\b.kf8.json"
```

Sau do chay:

```bat
run_ocr_batch_kf8.cmd
```

Moi output da ton tai se bi tu choi, khong bi ghi de. Mot job loi khong xoa ket
qua cua cac job da thanh cong.

## Tao project CapCut (tuy chon)

Goi co kem builder va batch runner, nhung **khong kem template CapCut**. Tren may
dich, tao mot template bang chinh CapCut cua may do, dong CapCut, sau do sua:

```bat
set "TEMPLATE_PROJECT=..."
```

trong `build_capcut_projects_batch.cmd`. Them job gom OCR JSON, translation JSON,
video chinh xac va ten project moi. Builder can `ffprobe` trong PATH va Python co
Pillow. Co the chi dinh Python rieng bang:

```bat
set "OPENREEL_PROJECT_PYTHON=D:\duong-dan\venv\Scripts\python.exe"
build_capcut_projects_batch.cmd
```

Khong mang nguyen template/project identity tu may nguon sang may dich. Template
phai mo duoc tren CapCut cua may dich.

## Noi dung KF8 chinh

- Ghep caption nhieu dong va dong cuoi ngan on dinh hon.
- Khong lam mat ky tu lap nhu `记记记` khi ghep cac bbox canh nhau.
- Neo motion vao phan chu van con nhin thay o mep frame, tranh keyframe troi xa.
- Doc lai co dieu kien cho bang ten xoay va cau nhieu ky hieu.
- Bao ve label ngan co bang chung OCR moi quanh flash cut.
- Khong thay doi schema JSON, buoc dich, ProPainter hay background CapCut.
