#!/usr/bin/env python3
"""
FindingKuma - Light-source check for candidate detections.

At night, street lights, car lights and strands glowing in the infrared
light near the lens are often detected as "cat" or "horse". A light is the
bright thing itself: the middle of its box is blown out (saturated) and the
box is much brighter than its surroundings. A bear is the opposite: dark fur
in the middle of the box. Both conditions must hold, so a bear in front of
snow or sky (bright background, dark middle) is not treated as a light.

Checked on 1,167 COCO dark/brown bears: none matched.
"""

import cv2
import numpy as np

SATURATED = 240          # Gray level counted as blown out
MIN_CENTER_SATURATED = 0.15  # Fraction of the box middle that is blown out
MIN_RELATIVE_BRIGHTNESS = 1.3  # Box median / surrounding median


def light_features(img, bbox):
    """Return (fraction of the box middle that is saturated, box/surroundings brightness)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return 0.0, 0.0

    # Middle half of the box (where the object itself is)
    middle = gray[y1 + bh // 4:y2 - bh // 4, x1 + bw // 4:x2 - bw // 4]
    center_saturated = float((middle >= SATURATED).mean()) if middle.size else 0.0

    # Surroundings: one box size around it on each side, minus the box
    X1, Y1, X2, Y2 = max(x1 - bw, 0), max(y1 - bh, 0), min(x2 + bw, w), min(y2 + bh, h)
    ring = gray[Y1:Y2, X1:X2].astype(np.float32)
    inside = np.zeros(ring.shape, bool)
    inside[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = True
    surround = ring[~inside]
    if surround.size == 0:
        return center_saturated, 0.0
    relative = float(np.median(gray[y1:y2, x1:x2])) / (float(np.median(surround)) + 5)
    return center_saturated, relative


def is_light(img, bbox):
    center_saturated, relative = light_features(img, bbox)
    return center_saturated >= MIN_CENTER_SATURATED and relative >= MIN_RELATIVE_BRIGHTNESS
