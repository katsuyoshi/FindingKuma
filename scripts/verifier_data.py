#!/usr/bin/env python3
"""
FindingKuma - Build an image-classification dataset for the bear verifier.

The verifier is a small classifier that looks at a crop around each
candidate detection and answers "bear" or "not_bear". Classes:

  bear      Bear boxes from COCO 2017 (real photos). By default only dark or
            brown bears are kept: Akita only has Asian black bears, so polar
            bears and pandas would teach the model that white things are bears.
  not_bear  (a) Notified detections saved in FindingKuma-dataset, which are
                nearly all false positives (text overlays, trees, cobwebs).
            (b) Animal-class detections mined at low confidence from river
                camera images, which contain no bears.

Negatives are split by camera so that test cameras are never seen in
training (otherwise the model just memorises fixed false positives).

Output: <out>/{train,val,test}/{bear,not_bear}/*.jpg  (Ultralytics classify layout)

Usage:
    python3 scripts/verifier_data.py --coco datasets/coco \\
        --samples ../FindingKuma-dataset/samples --mine-dir images \\
        --out datasets/verifier
"""

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from monitor import CLASS_PRESETS, YOLO, detect_full

COCO_BEAR_CATEGORY = 23
CROP_MARGIN = 0.15        # Extra context around a box, per side
MIN_BOX_SIDE = 24         # Skip boxes smaller than this (pixels)
TEST_CAMERA_FRACTION = 0.2
WHITE_V = 170             # HSV value above which a pixel counts as white
DARK_V = 70               # HSV value below which a pixel counts as dark


def bear_color(img, segmentation):
    """Classify a COCO bear by its own pixels: "white", "panda" or "dark"."""
    mask = np.zeros(img.shape[:2], np.uint8)
    for poly in segmentation:
        cv2.fillPoly(mask, [np.array(poly).reshape(-1, 2).astype(np.int32)], 255)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][mask > 0]
    if v.size == 0:
        return "dark"
    white, dark = (v > WHITE_V).mean(), (v < DARK_V).mean()
    if white > 0.5:
        return "white"
    if white > 0.25 and dark > 0.25:
        return "panda"
    return "dark"


def square_crop(img, bbox, margin=CROP_MARGIN):
    """Crop a square around bbox (with margin) so center-cropping keeps the object."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = min(side, w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx = int(min(max(cx - side / 2, 0), w - side))
    sy = int(min(max(cy - side / 2, 0), h - side))
    return img[sy:sy + int(side), sx:sx + int(side)]


def is_test_camera(camera_id):
    digest = hashlib.sha1(camera_id.encode()).digest()[0]
    return digest < 256 * TEST_CAMERA_FRACTION


def coco_bears(coco_dir, split):
    """Yield (image_url, file_name, [(bbox xyxy, segmentation)]) for COCO images with bears."""
    ann = json.loads((Path(coco_dir) / "annotations" / f"instances_{split}.json").read_text())
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    boxes = {}
    for a in ann["annotations"]:
        if a["category_id"] == COCO_BEAR_CATEGORY and not a.get("iscrowd"):
            x, y, w, h = a["bbox"]
            if min(w, h) >= MIN_BOX_SIDE:
                seg = a["segmentation"] if isinstance(a["segmentation"], list) else []
                boxes.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], seg))
    for image_id, bxs in sorted(boxes.items()):
        name = files[image_id]
        yield f"http://images.cocodataset.org/{split}/{name}", name, bxs


def download(url, dest):
    if dest.exists():
        return True
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            dest.write_bytes(resp.read())
        return True
    except OSError:
        return False


def save(out, split, cls, name, crop):
    d = Path(out) / split / cls
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    parser = argparse.ArgumentParser(description="Build the bear verifier dataset")
    parser.add_argument("--coco", required=True, help="Dir with annotations/instances_*.json")
    parser.add_argument("--samples", required=True, help="FindingKuma-dataset samples dir")
    parser.add_argument("--mine-dir", action="append", default=[],
                        help="Dir of river images <site>_<YYYYmmddHHMM>.jpg to mine negatives from")
    parser.add_argument("--mine-confidence", type=float, default=0.1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-bears", action="store_true",
                        help="Keep polar bears and pandas as positives (default: dark/brown only)")
    args = parser.parse_args()

    random.seed(args.seed)
    counts = {}

    def count(split, cls):
        counts[(split, cls)] = counts.get((split, cls), 0) + 1

    # --- Positives: COCO bears (train2017 -> train/val, val2017 -> test) ---
    img_dir = Path(args.coco) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for coco_split in ("train2017", "val2017"):
        items = list(coco_bears(args.coco, coco_split))
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda it: download(it[0], img_dir / it[1]), items))
        for url, name, bxs in items:
            img = cv2.imread(str(img_dir / name))
            if img is None:
                continue
            if coco_split == "val2017":
                split = "test"
            else:
                split = "val" if random.random() < 0.1 else "train"
            for i, (b, seg) in enumerate(bxs):
                if not args.all_bears and seg and bear_color(img, seg) != "dark":
                    count(split, "skipped_non_dark")
                    continue
                save(args.out, split, "bear", f"coco_{Path(name).stem}_{i}.jpg", square_crop(img, b))
                count(split, "bear")

    def negative_split(camera_id):
        if is_test_camera(camera_id):
            return "test"
        return "val" if random.random() < 0.1 else "train"

    # --- Negatives (a): notified false positives in FindingKuma-dataset ---
    for meta_path in sorted(Path(args.samples).rglob("*.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("label") == "bear":
            continue
        img = cv2.imread(str(meta_path.with_suffix(".jpg")))
        if img is None:
            continue
        split = negative_split(meta["camera_id"])
        for i, d in enumerate(meta["detections"]):
            if not d.get("notified"):
                continue
            x1, y1, x2, y2 = d["bbox"]
            if min(x2 - x1, y2 - y1) < MIN_BOX_SIDE:
                continue
            save(args.out, split, "not_bear", f"fp_{meta_path.stem}_{i}.jpg", square_crop(img, d["bbox"]))
            count(split, "not_bear")

    # --- Negatives (b): low-confidence animal detections on river images ---
    if args.mine_dir:
        models = [(YOLO("yolov8n.pt"), False)]
        animals = CLASS_PRESETS["wildlife"]
        for mine_dir in args.mine_dir:
            for path in sorted(Path(mine_dir).glob("*_*.jpg")):
                camera_id, _, stamp = path.stem.partition("_")
                if not (camera_id.isdigit() and stamp.isdigit()):
                    continue
                img = cv2.imread(str(path))
                if img is None:
                    continue
                dets = detect_full(models, img, animals, args.mine_confidence)
                split = negative_split(camera_id)
                for i, d in enumerate(dets):
                    x1, y1, x2, y2 = d["bbox"]
                    if min(x2 - x1, y2 - y1) < MIN_BOX_SIDE:
                        continue
                    save(args.out, split, "not_bear", f"mine_{path.stem}_{i}.jpg",
                         square_crop(img, d["bbox"]))
                    count(split, "not_bear")

    for split in ("train", "val", "test"):
        print(f"{split:5s} bear={counts.get((split, 'bear'), 0):5d} "
              f"not_bear={counts.get((split, 'not_bear'), 0):5d} "
              f"(skipped white/panda bears: {counts.get((split, 'skipped_non_dark'), 0)})")


if __name__ == "__main__":
    main()
