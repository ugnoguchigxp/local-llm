"""PaddleOCR detection and recognition using only the local model pair."""

import io

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from paddleocr import PaddleOCR
from PIL import Image, ImageOps

from local_models.catalog import OCR, OCR_MODELS, OCR_ROOT


def create_app(name: str):
    prefix = OCR_MODELS[name]
    engine = PaddleOCR(
        text_detection_model_name=prefix + "_det",
        text_detection_model_dir=str(OCR_ROOT / (prefix + "_det")),
        text_recognition_model_name=prefix + "_rec",
        text_recognition_model_dir=str(OCR_ROOT / (prefix + "_rec")),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        cpu_threads=4,
        enable_mkldnn=False,
    )
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ready": True}

    @app.post(OCR)
    def recognize(image: bytes = Body(media_type="application/octet-stream")):
        try:
            with Image.open(io.BytesIO(image), formats=["PNG", "JPEG", "WEBP"]) as source:
                if source.width * source.height > 25_000_000:
                    raise HTTPException(413, "Image exceeds 25 megapixels")
                rgb = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Use a valid PNG, JPEG or WebP image") from exc
        result = engine.predict(np.asarray(rgb)[:, :, ::-1].copy())[0]
        lines = [
            {"text": text, "confidence": float(score), "box": box.tolist()}
            for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"])
        ]
        return {"model": name, "text": "\n".join(result["rec_texts"]), "lines": lines}

    return app
