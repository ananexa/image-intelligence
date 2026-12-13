import logging
from time import perf_counter

import easyocr
import numpy as np
import torch
from PIL import Image

from app.config import OCR_LANGUAGES, OCR_THRESHOLD


logger = logging.getLogger(__name__)


class OCREngine:
    """Optimized OCR engine for CPU inference."""

    def __init__(self):
        self.use_gpu = torch.cuda.is_available()

        self.reader = easyocr.Reader(
            OCR_LANGUAGES,
            gpu=self.use_gpu,
            quantize=True,
        )

        logger.info(
            "OCR engine initialized. GPU: %s",
            self.use_gpu,
        )

    def extract(self, image: Image.Image) -> list[dict]:
        """Extract text with optimized OCR settings."""

        start = perf_counter()

        image_array = np.array(image)

        results = self.reader.readtext(
            image_array,
            detail=1,
            decoder="greedy",
            batch_size=1,
            workers=0,
            canvas_size=960,
            mag_ratio=1.0,
            paragraph=False,
        )

        extracted_text = []

        for bbox, text, confidence in results:
            if confidence < OCR_THRESHOLD:
                continue

            extracted_text.append({
                "text": text,
                "confidence": round(float(confidence), 4),
                "bbox": [
                    [float(x), float(y)]
                    for x, y in bbox
                ],
            })

        logger.info(
            "OCR completed in %.2f seconds",
            perf_counter() - start,
        )

        return extracted_text