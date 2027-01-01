"""Frontal face proposals and square BGR crops for Day 2 preprocessing."""
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np

from .image_processor import preprocess_image, validate_image


@dataclass
class Face:
    box: tuple[int, int, int, int]  # detector x, y, width, height
    crop: np.ndarray


def square_crop(image, box, margin=0.15):
    """Pad beyond the frame edges by replicating the closest pixel."""
    validate_image(image)
    x, y, w, h = map(int, box)
    height, width = image.shape[:2]
    if not 0 <= margin <= 1 or min(w, h) <= 0:
        raise ValueError("Invalid margin or box size")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("Box outside frame")
    side = math.ceil(max(w, h) * (1 + 2 * margin))
    left, top = x - (side - w) // 2, y - (side - h) // 2
    right, bottom = left + side, top + side
    patch = image[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
    return cv2.copyMakeBorder(
        patch, max(-top, 0), max(bottom - height, 0),
        max(-left, 0), max(right - width, 0), cv2.BORDER_REPLICATE
    )


class FaceDetector:
    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("This detector requires OpenCV 4.x with Haar cascades")
        model = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(str(model))
        if self.classifier.empty():
            raise RuntimeError(f"Missing cascade: {model}")

    def detect(self, bgr):
        validate_image(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = self.classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
        )
        result = []
        for raw in boxes:
            box = tuple(map(int, raw))
            result.append(Face(box, square_crop(bgr, box)))
        return sorted(result, key=lambda f: f.box[:2])

    def inputs(self, bgr, device=None):
        """Yield one box and one NCHW tensor per detection."""
        for face in self.detect(bgr):
            yield face.box, preprocess_image(face.crop, device=device)
