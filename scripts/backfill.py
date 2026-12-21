#!/usr/bin/env python3
"""
FindingKuma - Build training samples from the river camera archive.

Re-scans archived river images (the server keeps about 4 weeks) with the
old whole-image method and saves every image that would have been notified,
in the same format as monitor.py --dataset-dir. These are almost all false
positives, i.e. useful "not a bear" examples.

To limit near-duplicates, a detection with the same camera, class and
position (IoU >= 0.5) is saved at most once per day.

Sources (pick one):
    --start/--end    every --step-minutes on the server archive, all river sites
    --list FILE      "<site_id> <YYYYmmddHHMM>" per line, fetched from the server
    --local-dir DIR  local images named <site_id>_<YYYYmmddHHMM>.jpg

Usage:
    python3 scripts/backfill.py --dataset-dir ../FindingKuma-dataset \\
        --start 2026-11-25 --end 2026-12-21 --step-minutes 60
    python3 scripts/backfill.py --dataset-dir ../FindingKuma-dataset --local-dir images \\
        --origin backfill-local
"""

import argparse
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from monitor import (JST, RIVER_IMAGE_BASE, CLASS_PRESETS, STATIC_IOU_THRESHOLD,
                     YOLO, compute_iou, detect_full, fetch_river_sites, save_sample)

import cv2
import numpy as np


def fetch(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=20) as resp:
            data = resp.read()
        if len(data) > 1000:
            return data
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Build training samples from the camera archive")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--start", help="First day (YYYY-MM-DD, JST)")
    parser.add_argument("--end", help="Last day, inclusive (YYYY-MM-DD, JST)")
    parser.add_argument("--list", help='File of "<site_id> <YYYYmmddHHMM>" lines to fetch')
    parser.add_argument("--local-dir", help="Local images named <site_id>_<YYYYmmddHHMM>.jpg")
    parser.add_argument("--origin", default="backfill-full-frame", help="Value of the 'origin' field")
    parser.add_argument("--step-minutes", type=int, default=60, help="Sampling interval (multiple of 5)")
    parser.add_argument("--classes", default="japan")
    parser.add_argument("--notify-classes", default="bear,wildlife")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--workers", type=int, default=16, help="Parallel downloads")
    args = parser.parse_args()

    target_classes = CLASS_PRESETS[args.classes]
    notify_ids = set()
    for name in args.notify_classes.split(","):
        notify_ids.update(CLASS_PRESETS[name.strip()])

    models = [(YOLO(args.model), args.model != "yolov8n.pt")]
    sites = {site["id"]: site for site in fetch_river_sites()}

    def parse_time(stamp):
        return datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=JST)

    def url_for(site_id, t):
        return f"{RIVER_IMAGE_BASE}/{t:%Y%m%d}/{site_id}/image_{site_id}_{t:%Y%m%d%H%M}.jpg"

    # Each job: (site_id, time, loader) where loader() returns JPEG bytes or None
    if args.local_dir:
        jobs = []
        for path in sorted(Path(args.local_dir).glob("*_*.jpg")):
            site_id, _, stamp = path.stem.partition("_")
            if not (site_id.isdigit() and stamp.isdigit() and len(stamp) == 12):
                continue  # not a <site_id>_<YYYYmmddHHMM>.jpg archive image
            jobs.append((site_id, parse_time(stamp), path.read_bytes))
    elif args.list:
        jobs = []
        for line in Path(args.list).read_text().split("\n"):
            if line.strip():
                site_id, stamp = line.split()
                t = parse_time(stamp)
                jobs.append((site_id, t, lambda u=url_for(site_id, t): fetch(u)))
    elif args.start and args.end:
        start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=JST)
        end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=JST) + timedelta(days=1)
        jobs = []
        t = start
        while t < end:
            for site_id in sites:
                jobs.append((site_id, t, lambda u=url_for(site_id, t): fetch(u)))
            t += timedelta(minutes=args.step_minutes)
    else:
        parser.error("give --start/--end, --list or --local-dir")

    print(f"{len(jobs)} images", flush=True)

    seen = {}  # (site_id, day) -> list of {class, bbox}
    scanned = saved = missing = 0

    with tempfile.TemporaryDirectory() as tmpdir, ThreadPoolExecutor(args.workers) as pool:
        results = pool.map(lambda j: (j, j[2]()), jobs)
        for i, ((site_id, t, _), data) in enumerate(results, 1):
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)} scanned={scanned} saved={saved} missing={missing}", flush=True)
            if data is None:
                missing += 1
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                missing += 1
                continue
            scanned += 1

            dets = detect_full(models, img, target_classes, args.confidence)
            notify = [d for d in dets if d["class_id"] in notify_ids]
            day_seen = seen.setdefault((site_id, t.date()), [])
            new = [d for d in notify
                   if not any(d["class"] == s["class"] and
                              compute_iou(d["bbox"], s["bbox"]) >= STATIC_IOU_THRESHOLD
                              for s in day_seen)]
            day_seen.extend(notify)
            if not new:
                continue

            img_path = Path(tmpdir) / "img.jpg"
            img_path.write_bytes(data)
            site = sites.get(site_id, {})
            cam_name = f"{site.get('river', '')} {site.get('name', '')}".strip()
            save_sample(args.dataset_dir, site_id, cam_name, "river",
                        t, img_path, dets, new, extra={"origin": args.origin})
            saved += 1

    print(f"Done: scanned={scanned} saved={saved} missing={missing}")


if __name__ == "__main__":
    main()
