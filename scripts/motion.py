#!/usr/bin/env python3
"""
FindingKuma - Frame differencing to find regions where something changed.

Compares an image with the previous frame (5 minutes earlier) and returns
bounding boxes of changed regions. Detection is then run only on crops
around those regions, so a small animal fills more of the model input and
static scenery (text overlays, bridges, trees) is ignored.

If too much of the frame changed (weather, day/night switch, exposure jump,
camera fault), the frame is skipped entirely.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# Width the frames are resized to before differencing (speed + noise reduction)
WORK_WIDTH = 640
BLUR_KSIZE = 7               # Gaussian blur kernel (on the work-size image)
DIFF_THRESHOLD = 30          # Per-pixel absolute difference to count as changed (0-255)
MIN_REGION_AREA = 40         # Minimum changed-blob area in work-size pixels
GLOBAL_CHANGE_RATIO = 0.15   # Skip the frame if more than this fraction changed
CROP_MARGIN = 1.0            # Margin around a region, as a multiple of its size
MIN_CROP_SIZE = 192          # Minimum crop side in original pixels
MIN_BOX_CHANGE = 0.15        # A detection must have this fraction of its box changed
MAX_REGIONS = 60             # Too many separate regions (snow, rain) → treat as global change


def _prepare(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    scale = WORK_WIDTH / w
    small = cv2.resize(gray, (WORK_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (BLUR_KSIZE, BLUR_KSIZE), 0), scale


def _match_brightness(src, ref):
    """Shift/scale src so its mean and std match ref (cancels exposure changes)."""
    s_mean, s_std = float(src.mean()), float(src.std()) or 1.0
    r_mean, r_std = float(ref.mean()), float(ref.std()) or 1.0
    out = (src.astype(np.float32) - s_mean) * (r_std / s_std) + r_mean
    return np.clip(out, 0, 255).astype(np.uint8)


@dataclass
class ChangeResult:
    """Outcome of comparing a frame with the previous one.

    status: "ok"     - `regions` holds changed boxes [x1,y1,x2,y2] in original pixels
            "global" - too much changed (weather, day/night, camera fault); skip frame
            "none"   - nothing changed
            "size"   - frame sizes differ (camera switched); skip frame
    """
    status: str
    regions: list = field(default_factory=list)
    ratio: float = 0.0
    mask: np.ndarray = None
    scale: float = 1.0

    def box_change(self, bbox):
        """Fraction of a box (original pixels) whose pixels changed."""
        if self.mask is None:
            return 0.0
        h, w = self.mask.shape
        x1 = min(max(int(bbox[0] * self.scale), 0), w - 1)
        y1 = min(max(int(bbox[1] * self.scale), 0), h - 1)
        x2 = min(max(int(bbox[2] * self.scale) + 1, x1 + 1), w)
        y2 = min(max(int(bbox[3] * self.scale) + 1, y1 + 1), h)
        return float(np.count_nonzero(self.mask[y1:y2, x1:x2])) / ((x2 - x1) * (y2 - y1))

    def is_moving(self, bbox):
        return self.box_change(bbox) >= MIN_BOX_CHANGE


def find_changed_regions(prev_img, curr_img):
    """Compare two frames and return a ChangeResult."""
    if prev_img is None or curr_img is None:
        return ChangeResult("size")
    if prev_img.shape[:2] != curr_img.shape[:2]:
        return ChangeResult("size")

    prev, scale = _prepare(prev_img)
    curr, _ = _prepare(curr_img)
    prev = _match_brightness(prev, curr)

    diff = cv2.absdiff(prev, curr)
    _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))

    ratio = float(np.count_nonzero(mask)) / mask.size
    if ratio > GLOBAL_CHANGE_RATIO:
        return ChangeResult("global", ratio=ratio)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_REGION_AREA:
            continue
        regions.append([x / scale, y / scale, (x + w) / scale, (y + h) / scale])

    if not regions:
        return ChangeResult("none", ratio=ratio)
    if len(regions) > MAX_REGIONS:
        return ChangeResult("global", ratio=ratio)
    return ChangeResult("ok", regions, ratio, mask, scale)


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def regions_to_crops(regions, img_w, img_h):
    """Expand changed regions into square-ish crop boxes and merge overlapping ones."""
    crops = []
    for x1, y1, x2, y2 in regions:
        w, h = x2 - x1, y2 - y1
        side = max(w, h) * (1 + 2 * CROP_MARGIN)
        side = max(side, MIN_CROP_SIZE)
        side = min(side, img_w, img_h)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cx1 = min(max(cx - side / 2, 0), img_w - side)
        cy1 = min(max(cy - side / 2, 0), img_h - side)
        crops.append([cx1, cy1, cx1 + side, cy1 + side])

    merged = True
    while merged:
        merged = False
        out = []
        for c in crops:
            for o in out:
                if _overlaps(c, o):
                    o[0], o[1] = min(o[0], c[0]), min(o[1], c[1])
                    o[2], o[3] = max(o[2], c[2]), max(o[3], c[3])
                    merged = True
                    break
            else:
                out.append(list(c))
        crops = out

    return [[int(v) for v in c] for c in crops]
