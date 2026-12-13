import logging
from time import perf_counter

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

from app.config import DETECTION_THRESHOLD


logger = logging.getLogger(__name__)


class ObjectDetector:
    """Lightweight object detection for CPU inference."""

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.weights = (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        )

        self.model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=self.weights,
            box_score_thresh=DETECTION_THRESHOLD,
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = self.weights.transforms()
        self.categories = self.weights.meta["categories"]

        logger.info(
            "MobileNetV3 detector loaded on %s",
            self.device,
        )

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[dict]:
        """Run optimized object detection."""

        start = perf_counter()

        tensor = self.transform(image).to(self.device)

        prediction = self.model([tensor])[0]

        boxes = prediction["boxes"].cpu().tolist()
        labels = prediction["labels"].cpu().tolist()
        scores = prediction["scores"].cpu().tolist()

        detections = []

        for box, label, score in zip(
            boxes,
            labels,
            scores,
        ):
            detections.append({
                "label": self.categories[label],
                "confidence": round(score, 4),
                "bbox": box,
            })

        logger.info(
            "Object detection completed in %.2f seconds",
            perf_counter() - start,
        )

        return detections