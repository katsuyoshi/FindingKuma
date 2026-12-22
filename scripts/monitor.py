#!/usr/bin/env python3
"""
FindingKuma - Periodic monitoring script for bear detection.

Self-contained Python script for GitHub Actions / cron use.
Fetches camera images, runs YOLOv8 detection, and sends
Discord notifications on wildlife detections.

Usage:
    python3 scripts/monitor.py --discord-webhook URL
    python3 scripts/monitor.py --discord-webhook URL --hours 1
    python3 scripts/monitor.py --source all --dry-run

Environment variables:
    DISCORD_WEBHOOK_URL  - Discord webhook URL (alternative to --discord-webhook)
"""

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
from pathlib import Path

_real_stdout = sys.stdout
sys.stdout = io.StringIO()
from ultralytics import YOLO
sys.stdout = _real_stdout

os.environ["YOLO_VERBOSE"] = "false"

import cv2

# Import detection logic from detect.py
sys.path.insert(0, str(Path(__file__).parent))
from detect import (CLASS_PRESETS, COCO_NAMES, CLASS_COLORS, DEFAULT_COLOR,
                     merge_detections, compute_iou, STATIC_IOU_THRESHOLD)
from motion import find_changed_regions, regions_to_crops
from verifier import BearVerifier
from light import is_light

# A previous frame older than this is not used as the comparison baseline
MAX_BASELINE_GAP = timedelta(minutes=15)

# A detection matching one notified within this period (same camera, class and
# position) is not notified again. Seeing it again extends the period, so a
# recurring false positive (e.g. a cobweb lit up every night) stays silent.
NOTIFY_HISTORY_PERIOD = timedelta(days=7)

JST = timezone(timedelta(hours=9))

# --- Camera sources ---

RIVER_SITES_URL = "https://kasen.pref.akita.lg.jp/pc/data/itv.json"
RIVER_IMAGE_BASE = "https://kasenimg.pref.akita.lg.jp/cameraDataWeb/itv"

ROAD_CAMERAS = {
    "r7c1":  "国道7号 小砂川",
    "r7c2":  "国道7号 竹嶋",
    "r7c3":  "国道7号 三川",
    "r7c4":  "国道7号 勝手",
    "r7c5":  "国道7号 中野",
    "r7c6":  "国道7号 三倉鼻",
    "r7c7":  "国道7号 真坂",
    "r13c1": "国道13号 船沢",
    "r13c2": "国道13号 雨池沢",
    "r13c3": "国道13号 上淀川C",
    "r46c1": "国道46号 刺巻",
    "r46c2": "国道46号 小松",
    "r46c4": "国道46号 荒川",
    "r46c7": "国道46号 木滝沢",
    "r46c10": "国道46号 須神",
    "r46c12": "国道46号 仙岩トンネル岩手側",
}
ROAD_IMAGE_BASE = "https://www.thr.mlit.go.jp/akita/douro/ROMEN/photo"


def fetch_river_sites():
    """Fetch river camera site list from JSON API."""
    req = urllib.request.Request(RIVER_SITES_URL)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
    text = raw.decode("shift_jis")
    data = json.loads(text)
    data.pop("date", None)

    sites = []
    for site_id, info in data.items():
        sites.append({
            "id": site_id.zfill(3),
            "name": info.get("an", ""),
            "river": info.get("rn", ""),
            "source": "river",
        })
    return sorted(sites, key=lambda s: s["id"])


def build_river_schedule(site_id, hours, extra=0):
    """Build list of (timestamp, url) for the past N hours at 5-min intervals.

    Newest first. `extra` adds that many older slots (used as diff baselines).
    """
    now = datetime.now(JST)
    rounded_min = (now.minute // 5) * 5
    current = now.replace(minute=rounded_min, second=0, microsecond=0)
    sn = site_id.zfill(3)

    schedule = []
    slots = int(hours * 12) + extra  # 12 slots per hour (every 5 min)
    for i in range(slots):
        t = current - timedelta(minutes=i * 5)
        date_str = t.strftime("%Y%m%d")
        time_str = t.strftime("%Y%m%d%H%M")
        url = f"{RIVER_IMAGE_BASE}/{date_str}/{sn}/image_{sn}_{time_str}.jpg"
        schedule.append((t, url))

    return schedule


def download_image(url, dest_path):
    """Download an image from URL. Returns True on success."""
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                data = resp.read()
                if len(data) > 1000:  # skip tiny error responses
                    with open(dest_path, "wb") as f:
                        f.write(data)
                    return True
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    return False


def send_discord_notification(webhook_url, camera_name, detections, image_path,
                              source_type, timestamp=None):
    """Send a Discord webhook notification with detection results."""
    def describe(d):
        text = f"**{d['class']}** ({d['confidence']:.0%})"
        if "bear_score" in d:
            text += f" クマらしさ {d['bear_score']:.0%}"
        return text

    det_list = ", ".join(describe(d) for d in detections)
    ts_str = timestamp.strftime("%Y/%m/%d %H:%M") if timestamp else datetime.now(JST).strftime("%Y/%m/%d %H:%M")

    content = (
        f"🐻 **検知アラート** - {ts_str} JST\n"
        f"📍 {camera_name} ({source_type})\n"
        f"🔍 {det_list}"
    )

    # Discord webhook with file upload
    boundary = "----FindingKumaBoundary"
    body = []

    # JSON payload part
    payload = json.dumps({"content": content})
    body.append(f"--{boundary}")
    body.append('Content-Disposition: form-data; name="payload_json"')
    body.append("Content-Type: application/json")
    body.append("")
    body.append(payload)

    # File part
    if image_path and Path(image_path).exists():
        with open(image_path, "rb") as f:
            file_data = f.read()
        body.append(f"--{boundary}")
        body.append(f'Content-Disposition: form-data; name="file"; filename="{Path(image_path).name}"')
        body.append("Content-Type: image/jpeg")
        body.append("")

        # Build multipart body as bytes
        text_part = "\r\n".join(body).encode("utf-8") + b"\r\n"
        end_part = f"\r\n--{boundary}--\r\n".encode("utf-8")
        full_body = text_part + file_data + end_part
    else:
        body.append(f"--{boundary}--")
        full_body = "\r\n".join(body).encode("utf-8")

    req = urllib.request.Request(
        webhook_url,
        data=full_body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "FindingKuma/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status in (200, 204)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"  Discord notification failed: {e}", file=sys.stderr)
        return False


def annotate_image(image_path, detections, save_path, regions=None):
    """Draw detection boxes (and changed regions, if given) on image and save."""
    img = cv2.imread(str(image_path))
    if img is None:
        return

    for x1, y1, x2, y2 in regions or []:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 1)

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf = det["confidence"]
        cls_name = det["class"]
        color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imwrite(str(save_path), img)


def run_detection(model, image, target_classes, confidence, is_custom=False, offset=(0, 0)):
    """Run YOLO detection on an image path or BGR array.

    `offset` is added to box coordinates (used when `image` is a crop).
    """
    ox, oy = offset
    source = str(image) if isinstance(image, (str, Path)) else image
    results = model(source, conf=confidence, verbose=False)
    detections = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            if not is_custom and cls_id not in target_classes:
                continue
            if is_custom:
                cls_name = model.names.get(cls_id, f"class_{cls_id}")
            else:
                cls_name = COCO_NAMES.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            detections.append({
                "class": cls_name,
                "class_id": cls_id,
                "confidence": round(conf, 4),
                "bbox": [round(x1 + ox, 1), round(y1 + oy, 1), round(x2 + ox, 1), round(y2 + oy, 1)],
            })
    return detections


def detect_full(models, image, target_classes, confidence):
    """Run all models on a whole image and merge results."""
    detections = []
    for model, is_custom in models:
        detections = merge_detections(
            detections, run_detection(model, image, target_classes, confidence, is_custom))
    return detections


def detect_changed(models, prev_img, curr_img, target_classes, confidence):
    """Run detection only on objects that changed since the previous frame.

    Returns (change, detections). `change` is a motion.ChangeResult;
    detections is empty unless change.status == "ok".
    """
    change = find_changed_regions(prev_img, curr_img)
    if change.status != "ok":
        return change, []

    # Whole-frame pass: keep only detections on changed pixels (drops static
    # false positives such as text overlays and trees)
    detections = [d for d in detect_full(models, curr_img, target_classes, confidence)
                  if change.is_moving(d["bbox"])]

    # Crop pass: small, distant animals get more pixels in the model input
    h, w = curr_img.shape[:2]
    for x1, y1, x2, y2 in regions_to_crops(change.regions, w, h):
        crop = curr_img[y1:y2, x1:x2]
        for model, is_custom in models:
            dets = run_detection(model, crop, target_classes, confidence, is_custom, offset=(x1, y1))
            dets = [d for d in dets if change.is_moving(d["bbox"])]
            detections = merge_detections(detections, dets)
    return change, detections


def load_notify_history(path):
    """Load {camera_id: [{class, bbox, last}]} and drop expired entries."""
    if not path or not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    cutoff = datetime.now(JST) - NOTIFY_HISTORY_PERIOD
    history = {}
    for cam_id, entries in data.items():
        kept = [e for e in entries if datetime.fromisoformat(e["last"]) >= cutoff]
        if kept:
            history[cam_id] = kept
    return history


def save_notify_history(path, history):
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(history, ensure_ascii=False, indent=1))


def filter_repeats(history, cam_id, dets, seen_at):
    """Return detections not already notified for this camera, and record all of them.

    Matching entries get their `last` time refreshed; new ones are added.
    """
    entries = history.setdefault(cam_id, [])
    new_dets = []
    for det in dets:
        match = next((e for e in entries
                      if e["class"] == det["class"]
                      and compute_iou(det["bbox"], e["bbox"]) >= STATIC_IOU_THRESHOLD), None)
        if match:
            match["last"] = max(match["last"], seen_at.isoformat())
        else:
            entries.append({"class": det["class"], "bbox": det["bbox"],
                            "first": seen_at.isoformat(), "last": seen_at.isoformat()})
            new_dets.append(det)
    return new_dets


def save_sample(dataset_dir, cam_id, cam_name, source, timestamp, img_path,
                detections, notified, regions=None, extra=None):
    """Save the original image and its detections for later model training.

    Layout: <dataset_dir>/samples/YYYY/MM/<cam_id>_<YYYYmmddHHMM>.{jpg,json}
    `label` starts as "unreviewed"; nearly all are false positives, so the
    training side treats unreviewed samples as background (no bear).
    """
    if not dataset_dir:
        return
    stem = f"{cam_id}_{timestamp.strftime('%Y%m%d%H%M')}"
    out_dir = Path(dataset_dir) / "samples" / timestamp.strftime("%Y") / timestamp.strftime("%m")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(img_path, out_dir / f"{stem}.jpg")
    meta = {
        "camera_id": cam_id,
        "camera_name": cam_name,
        "source": source,
        "time": timestamp.isoformat(),
        "detections": [dict(d, notified=d in notified) for d in detections],
        "changed_regions": [[round(v, 1) for v in r] for r in regions or []],
        "label": "unreviewed",
        **(extra or {}),
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description="FindingKuma periodic monitor")
    parser.add_argument("--discord-webhook", default=os.environ.get("DISCORD_WEBHOOK_URL"),
                        help="Discord webhook URL")
    parser.add_argument("--source", default="river", choices=["river", "road", "all"],
                        help="Camera source (default: river)")
    parser.add_argument("--hours", type=float, default=1,
                        help="Hours of past images to scan (default: 1)")
    parser.add_argument("--confidence", type=float, default=0.3,
                        help="Detection confidence threshold (default: 0.3)")
    parser.add_argument("--classes", default="japan",
                        help="Class preset (default: japan)")
    parser.add_argument("--notify-classes", default="bear,wildlife",
                        help="Classes to notify on (comma-separated, default: bear,wildlife)")
    parser.add_argument("--results-dir", default=None,
                        help="Directory to save detected images")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Model path (default: yolov8n.pt)")
    parser.add_argument("--dual-model", default=None,
                        help="Second model path for dual-model detection (results merged)")
    parser.add_argument("--full-frame", action="store_true",
                        help="Detect on whole river images instead of only changed regions")
    parser.add_argument("--history", default=None,
                        help="JSON file remembering past notifications, to skip repeats across runs")
    parser.add_argument("--dataset-dir", default=None,
                        help="Directory to save original images + detection metadata of notifications")
    parser.add_argument("--verifier", default=None,
                        help="Bear verifier model; its score is shown in notifications (nothing is suppressed)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run detection but don't send notifications")
    args = parser.parse_args()

    if not args.discord_webhook and not args.dry_run:
        print("Error: --discord-webhook or DISCORD_WEBHOOK_URL required", file=sys.stderr)
        sys.exit(1)

    # Resolve class presets
    target_classes = CLASS_PRESETS.get(args.classes)
    if target_classes is None:
        try:
            target_classes = [int(c) for c in args.classes.split(",")]
        except ValueError:
            print(f"Error: Unknown class preset: {args.classes}", file=sys.stderr)
            sys.exit(1)

    # Build set of notification-worthy class IDs
    notify_class_ids = set()
    for preset_name in args.notify_classes.split(","):
        preset_name = preset_name.strip()
        if preset_name in CLASS_PRESETS:
            notify_class_ids.update(CLASS_PRESETS[preset_name])
        else:
            try:
                notify_class_ids.add(int(preset_name))
            except ValueError:
                pass

    results_dir = Path(args.results_dir) if args.results_dir else None
    if results_dir:
        results_dir.mkdir(parents=True, exist_ok=True)

    # Load model(s)
    is_custom = args.model != "yolov8n.pt"
    print(f"Loading model: {args.model}")
    models = [(YOLO(args.model), is_custom)]

    if args.dual_model:
        dual_is_custom = args.dual_model != "yolov8n.pt"
        print(f"Loading dual model: {args.dual_model}")
        models.append((YOLO(args.dual_model), dual_is_custom))

    verifier = None
    if args.verifier:
        print(f"Loading verifier: {args.verifier}")
        verifier = BearVerifier(args.verifier)

    def add_bear_scores(img, dets):
        if verifier is not None and img is not None:
            for d in dets:
                d["bear_score"] = verifier.score(img, d["bbox"])
                print(f"    bear score {d['class']}: {d['bear_score']:.0%}")

    def drop_lights(img, dets):
        """Split off detections that are a light source (street light, glow), marking them."""
        if img is None:
            return dets, []
        kept, lights = [], []
        for d in dets:
            if is_light(img, d["bbox"]):
                d["light"] = True
                lights.append(d)
                print(f"    -> {d['class']} is a light source, skipped")
            else:
                kept.append(d)
        return kept, lights

    now_str = datetime.now(JST).strftime("%Y/%m/%d %H:%M JST")
    slots = int(args.hours * 12)

    history = load_notify_history(args.history)

    scanned = 0
    detected = 0
    notified = 0
    repeats = 0
    light_skips = 0
    errors = 0
    skipped = {"global": 0, "no_baseline": 0, "size": 0, "none": 0}

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- River cameras: batch scan past N hours ---
        if args.source in ("river", "all"):
            print("Fetching river camera list...")
            try:
                sites = fetch_river_sites()
            except Exception as e:
                print(f"  Failed to fetch river sites: {e}", file=sys.stderr)
                sites = []

            total = len(sites) * slots
            print(f"  {len(sites)} sites x {slots} images = {total} images")
            print(f"  Range: past {args.hours}h (5-min intervals)")
            print(f"  Mode: {'full image' if args.full_frame else 'changed regions only'}")
            print()

            count = 0

            for site in sites:
                # Oldest first; two extra older slots serve as the first baseline
                # (the second covers a missing image, e.g. none at 00:00)
                extra = 0 if args.full_frame else 2
                schedule = list(reversed(build_river_schedule(site["id"], args.hours, extra=extra)))
                cam_name = f"{site['river']} {site['name']}"
                prev_img, prev_t = None, None

                for i, (t, url) in enumerate(schedule):
                    is_baseline_only = i < extra
                    if not is_baseline_only:
                        count += 1
                    time_label = t.strftime("%H:%M")
                    fname = f"{site['id']}_{t.strftime('%Y%m%d%H%M')}.jpg"
                    img_path = Path(tmpdir) / fname

                    if not download_image(url, str(img_path)):
                        if not is_baseline_only:
                            errors += 1
                        continue

                    curr_img = cv2.imread(str(img_path))
                    if curr_img is None:
                        errors += 1
                        img_path.unlink()
                        continue

                    if is_baseline_only:
                        prev_img, prev_t = curr_img, t
                        img_path.unlink()
                        continue

                    scanned += 1
                    regions = None
                    if args.full_frame:
                        detections = detect_full(models, curr_img, target_classes, args.confidence)
                    elif prev_img is None or t - prev_t > MAX_BASELINE_GAP:
                        skipped["no_baseline"] += 1
                        detections = []
                    else:
                        change, detections = detect_changed(
                            models, prev_img, curr_img, target_classes, args.confidence)
                        regions = change.regions
                        if change.status != "ok":
                            skipped[change.status] += 1
                    prev_img, prev_t = curr_img, t

                    if not detections:
                        img_path.unlink()
                        continue

                    detected += 1
                    det_str = ", ".join(f"{d['class']}({d['confidence']})" for d in detections)
                    progress = f"[{count}/{total}]"
                    print(f"  {progress} {site['id']} {cam_name} {time_label}: {det_str}")

                    # Check if any detection is notification-worthy
                    notify_dets = [d for d in detections
                                   if d["class"] == "bear" or d.get("class_id") in notify_class_ids]

                    # Skip detections already notified for this site (this or earlier runs)
                    new_dets = filter_repeats(history, site["id"], notify_dets, t)
                    if len(new_dets) < len(notify_dets):
                        repeats += len(notify_dets) - len(new_dets)
                        print(f"    -> repeat of earlier notification, skipped")
                    notify_dets, lights = drop_lights(curr_img, new_dets)
                    light_skips += len(lights)
                    add_bear_scores(curr_img, notify_dets)

                    if lights and not notify_dets:
                        # Kept for review only (was a bear wrongly taken for a light?)
                        save_sample(args.dataset_dir, site["id"], cam_name, "river", t,
                                    img_path, detections, [], regions)

                    if notify_dets:
                        annotated_path = Path(tmpdir) / f"detected_{fname}"
                        annotate_image(str(img_path), detections, str(annotated_path), regions)

                        if results_dir:
                            save_path = results_dir / f"detected_{fname}"
                            annotate_image(str(img_path), detections, str(save_path), regions)

                        save_sample(args.dataset_dir, site["id"], cam_name, "river", t,
                                    img_path, detections, notify_dets, regions)

                        if args.discord_webhook and not args.dry_run:
                            ok = send_discord_notification(
                                args.discord_webhook, cam_name, notify_dets,
                                str(annotated_path), "river", timestamp=t,
                            )
                            if ok:
                                notified += 1
                                print(f"    -> Discord notification sent")
                            else:
                                print(f"    -> Discord notification failed")

        # --- Road cameras: current image only ---
        if args.source in ("road", "all"):
            print(f"Scanning {len(ROAD_CAMERAS)} road cameras (current image)...")

            for cam_id, cam_name in ROAD_CAMERAS.items():
                url = f"{ROAD_IMAGE_BASE}/{cam_id}.jpg"
                img_path = Path(tmpdir) / f"{cam_id}.jpg"

                if not download_image(url, str(img_path)):
                    errors += 1
                    continue

                scanned += 1
                detections = detect_full(models, str(img_path), target_classes, args.confidence)

                if not detections:
                    continue

                detected += 1
                det_str = ", ".join(f"{d['class']}({d['confidence']})" for d in detections)
                print(f"  {cam_id} {cam_name}: {det_str}")

                notify_dets = [d for d in detections
                               if d["class"] == "bear" or d.get("class_id") in notify_class_ids]

                new_dets = filter_repeats(history, cam_id, notify_dets, datetime.now(JST))
                if len(new_dets) < len(notify_dets):
                    repeats += len(notify_dets) - len(new_dets)
                    print(f"    -> repeat of earlier notification, skipped")
                road_img = cv2.imread(str(img_path))
                notify_dets, lights = drop_lights(road_img, new_dets)
                light_skips += len(lights)
                add_bear_scores(road_img, notify_dets)

                if lights and not notify_dets:
                    save_sample(args.dataset_dir, cam_id, cam_name, "road", datetime.now(JST),
                                img_path, detections, [])

                if notify_dets:
                    annotated_path = Path(tmpdir) / f"detected_{cam_id}.jpg"
                    annotate_image(str(img_path), detections, str(annotated_path))

                    if results_dir:
                        ts = datetime.now(JST).strftime("%Y%m%d%H%M")
                        save_path = results_dir / f"detected_{cam_id}_{ts}.jpg"
                        annotate_image(str(img_path), detections, str(save_path))

                    save_sample(args.dataset_dir, cam_id, cam_name, "road", datetime.now(JST),
                                img_path, detections, notify_dets)

                    if args.discord_webhook and not args.dry_run:
                        ok = send_discord_notification(
                            args.discord_webhook, cam_name, notify_dets,
                            str(annotated_path), "road",
                        )
                        if ok:
                            notified += 1

    if not args.dry_run:
        save_notify_history(args.history, history)

    print()
    print("=" * 50)
    print(f"Scan complete: {now_str}")
    print(f"  Scanned: {scanned}")
    print(f"  Detected: {detected}")
    print(f"  Notified: {notified}")
    print(f"  Repeats skipped: {repeats}")
    print(f"  Light sources skipped: {light_skips}")
    print(f"  Errors: {errors}")
    if not args.full_frame:
        print(f"  Skipped (river): no change {skipped['none']}, global change {skipped['global']}, "
              f"no baseline {skipped['no_baseline']}, size mismatch {skipped['size']}")


if __name__ == "__main__":
    main()
