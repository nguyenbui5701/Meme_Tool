# Install on a New Windows Machine

## Prerequisites

- Windows 10/11 x64; Python 3.10 x64 and Git.
- FFmpeg AND ffprobe on PATH. Verify with `ffmpeg -version` and `ffprobe -version`.
- CapCut Desktop and a locally created template for building projects.
- GPU OCR: compatible NVIDIA driver, CUDA 11.8, cuDNN 8 and zlibwapi.dll.
  The existing tested setup expects the cuDNN/zlib DLLs in CUDA's `bin` folder.
  Do not upgrade a working driver/CUDA stack just to install this repository.
- Ollama is optional; install/pull the model only for local translation.

Use the same PowerShell session for environment variables and launchers:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$Python310 = 'C:\Path\To\Python310\python.exe'
./setup.ps1 -Component control -Python $Python310
./setup.ps1 -Component ocr-gpu -Python $Python310
# OR CPU-only OCR, not both backends in one environment:
# ./setup.ps1 -Component ocr-cpu -Python $Python310
./smoke.ps1
```

Environments are created only under `.venvs`. `requirements-runtime.txt` pins
the lightweight CLI/test dependencies. `requirements-kf8.txt` pins PaddleOCR's
Python dependencies; setup installs the CPU or GPU Paddle wheel separately.
The legacy server's `requirements.txt` installs CPU Paddle and is NOT the GPU
environment's requirements file. Never install both Paddle wheels together.

Run `./.venvs/ocr/Scripts/python.exe -m pip check`. For GPU validation:

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
& './.venvs/ocr/Scripts/python.exe' -c "import paddle; print(paddle.__version__, paddle.device.cuda.device_count()); paddle.utils.run_check()"
```

`OPENREEL_OCR_PYTHON` can point to an existing compatible OCR environment;
`OPENREEL_PROJECT_PYTHON` selects the batch builder's environment;
`OPENREEL_PYTHON` selects the cleaning orchestrator. These overrides are optional.
Model weights download at first inference. They are not in Git.

## Optional ProPainter

```powershell
./setup.ps1 -Component propainter -Python $Python310
```

This clones upstream ProPainter to `third-party/ProPainter`, pinned to
`e870e79321c31b733e2031af5aa2fb1fe3ac7eec`, and installs dependencies into its own
`.venvs/propainter` environment. It does not reuse the Paddle environment.
An existing different checkout is refused rather than reset.

`PROPAINTER_ROOT` and `PROPAINTER_PYTHON` override those paths. LaMa is optional;
install `simple-lama-inpainting` in a separate environment and set `LAMA_PYTHON`
only if that fallback is wanted. OpenCV fallback has different visual quality.

ProPainter has its own non-commercial license. Read the upstream LICENSE before
use; this repository's license does not relicense models, source films, fonts,
music or generated output rights. No model/third-party source is vendored here.

## Acceptance on Your Machine

Smoke tests are necessary but do not certify the installed GPU stack or CapCut.
Run OCR on a 10-second clip, inspect bbox/keyframes, translate it, build a new
CapCut project, and check its render. Test cleaning separately if needed.
Do not upload personal clips, CapCut projects, cache, credentials or virtualenvs.
