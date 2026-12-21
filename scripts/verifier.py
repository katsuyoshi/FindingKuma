#!/usr/bin/env python3
"""
FindingKuma - Bear verifier: scores how bear-like a detected object is.

A small classifier (yolov8n-cls, classes "bear" / "not_bear") looks at a
square crop around a candidate detection. Trained by scripts/verifier_data.py
on COCO bears (dark/brown only) and false positives from Akita cameras.
"""

import io
import os
import sys

_real_stdout = sys.stdout
sys.stdout = io.StringIO()
from ultralytics import YOLO
sys.stdout = _real_stdout

os.environ["YOLO_VERBOSE"] = "false"

CROP_MARGIN = 0.15  # Extra context around a box, per side
IMGSZ = 224


def square_crop(img, bbox, margin=CROP_MARGIN):
    """Crop a square around bbox (with margin) so center-cropping keeps the object."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = max(min(side, w, h), 1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx = int(min(max(cx - side / 2, 0), w - side))
    sy = int(min(max(cy - side / 2, 0), h - side))
    return img[sy:sy + int(side), sx:sx + int(side)]


class BearVerifier:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.bear_index = next(i for i, n in self.model.names.items() if n == "bear")

    def score(self, img, bbox):
        """Probability (0-1) that the object in bbox is a bear."""
        result = self.model(square_crop(img, bbox), imgsz=IMGSZ, verbose=False)[0]
        return round(float(result.probs.data[self.bear_index]), 4)
