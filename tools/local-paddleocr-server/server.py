from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from paddleocr import PaddleOCR


app = FastAPI(title="OpenReel Local PaddleOCR Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ocr")
async def ocr(
    image: UploadFile = File(...),
    language: str = Form("chi_sim"),
) -> dict[str, list[dict[str, Any]]]:
    suffix = Path(image.filename or "frame.png").suffix or ".png"
    image_bytes = await image.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(image_bytes)
        image_path = Path(temp_file.name)

    try:
        width, height = Image.open(image_path).size
        reader = get_reader(map_language(language))
        raw_result = reader.ocr(str(image_path), cls=True)
        return {"results": normalize_results(raw_result, width, height)}
    finally:
        image_path.unlink(missing_ok=True)


@lru_cache(maxsize=8)
def get_reader(language: str) -> PaddleOCR:
    return PaddleOCR(use_angle_cls=True, lang=language, show_log=False)


def map_language(language: str) -> str:
    if "chi_tra" in language:
        return "chinese_cht"
    if "chi_sim" in language or language == "auto":
        return "ch"
    if "jpn" in language:
        return "japan"
    if "kor" in language:
        return "korean"
    return "en"


def normalize_results(
    raw_result: Any,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for page in raw_result or []:
        for item in page or []:
            if not item or len(item) < 2:
                continue

            points = item[0]
            text_payload = item[1]
            if not points or not text_payload:
                continue

            text = str(text_payload[0]).strip()
            confidence = float(text_payload[1]) if len(text_payload) > 1 else 1.0
            if not text:
                continue

            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            left = min(xs)
            top = min(ys)
            right = max(xs)
            bottom = max(ys)

            entries.append(
                {
                    "text": text,
                    "sourceText": text,
                    "confidence": confidence,
                    "bbox": {
                        "x": clamp01(left / width),
                        "y": clamp01(top / height),
                        "width": clamp01((right - left) / width),
                        "height": clamp01((bottom - top) / height),
                    },
                }
            )

    return entries


def clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))
