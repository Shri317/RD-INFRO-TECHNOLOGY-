import csv
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config

# one colour per class so boxes are easy to tell apart
COLORS = {
    "person": (60, 76, 231),
    "car": (219, 152, 52),
    "truck": (219, 152, 52),
    "bus": (219, 152, 52),
    "motorcycle": (113, 204, 46),
    "bicycle": (113, 204, 46),
    "backpack": (15, 196, 241),
    "handbag": (15, 196, 241),
    "suitcase": (15, 196, 241),
}


class EventLog:
    """Appends alerts to a CSV file and keeps the latest ones in memory."""

    HEADER = ["time", "track_id", "object", "event", "snapshot"]

    def __init__(self, path=config.LOG_FILE, snapshot_dir=config.SNAPSHOT_DIR, keep=50):
        self.path = Path(path)
        self.snapshot_dir = Path(snapshot_dir)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.recent = deque(maxlen=keep)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.HEADER)

    def add(self, track_id, label, event, frame):
        now = datetime.now()
        snap_name = f"{now:%Y%m%d_%H%M%S}_{label}_{track_id}.jpg"
        cv2.imwrite(str(self.snapshot_dir / snap_name), frame)
        row = [now.strftime("%Y-%m-%d %H:%M:%S"), track_id, label, event, snap_name]
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        entry = dict(zip(self.HEADER, row))
        self.recent.appendleft(entry)
        return entry


class SurveillanceDetector:
    def __init__(self, model_path=config.MODEL_PATH, zone=config.RESTRICTED_ZONE, log=None):
        self.model = YOLO(model_path)
        self.zone_frac = zone
        self.log = log or EventLog()
        self.trails = defaultdict(lambda: deque(maxlen=30))
        self.seen_ids = defaultdict(set)  # label -> set of track ids ever seen
        self.last_alert = {}
        self.fps = 0.0
        self._last_time = time.time()

    # --- zone helpers -------------------------------------------------
    def zone_polygon(self, shape):
        if not self.zone_frac:
            return None
        h, w = shape[:2]
        return np.array([(int(x * w), int(y * h)) for x, y in self.zone_frac], dtype=np.int32)

    @staticmethod
    def inside(poly, point):
        return cv2.pointPolygonTest(poly, point, False) >= 0

    def set_zone(self, zone):
        self.zone_frac = zone

    # --- main entry ---------------------------------------------------
    def process(self, frame):
        """Run detection + tracking on one frame.

        Returns (annotated_frame, detections) where detections is a list of dicts.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=config.TRACKER,
            conf=config.CONF_THRESHOLD,
            imgsz=config.IMG_SIZE,
            classes=list(config.WATCH_CLASSES.keys()),
            verbose=False,
        )[0]

        out = frame.copy()
        poly = self.zone_polygon(frame.shape)
        zone_hit = False
        detections = []
        pending = []  # alerts to log once the frame is fully drawn

        if poly is not None:
            overlay = out.copy()
            cv2.fillPoly(overlay, [poly], (0, 0, 200))
            out = cv2.addWeighted(overlay, 0.15, out, 0.85, 0)

        boxes = results.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

            for (x1, y1, x2, y2), cid, conf, tid in zip(xyxy, cls_ids, confs, ids):
                label = config.WATCH_CLASSES.get(cid, str(cid))
                color = COLORS.get(label, (200, 200, 200))
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                foot = (float((x1 + x2) // 2), float(y2))  # bottom-centre = where the object stands

                in_zone = poly is not None and label == "person" and self.inside(poly, foot)
                if in_zone:
                    zone_hit = True
                    color = (0, 0, 255)

                if tid is not None:
                    self.seen_ids[label].add(int(tid))
                    self.trails[int(tid)].append(foot)
                    if in_zone:
                        pending.append((int(tid), label))

                detections.append(
                    {"id": None if tid is None else int(tid), "label": label,
                     "conf": round(float(conf), 2), "box": [int(x1), int(y1), int(x2), int(y2)],
                     "in_zone": bool(in_zone)}
                )
                self._draw_box(out, x1, y1, x2, y2, label, tid, conf, color)

                if tid is not None:
                    pts = np.array(self.trails[int(tid)], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(out, [pts], False, color, 2)

        if poly is not None:
            cv2.polylines(out, [poly], True, (0, 0, 255) if zone_hit else (0, 200, 255), 2)
            cv2.putText(out, "RESTRICTED", (poly[0][0] + 6, poly[0][1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        self._update_fps()
        self._draw_hud(out, detections, zone_hit)

        # log after drawing so the saved snapshot shows every box
        for tid, label in pending:
            self._maybe_alert(tid, label, out)
        return out, detections

    # --- drawing ------------------------------------------------------
    @staticmethod
    def _draw_box(img, x1, y1, x2, y2, label, tid, conf, color):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{label} #{tid} {conf:.2f}" if tid is not None else f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(img, text, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_hud(self, img, detections, zone_hit):
        stamp = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        people = sum(1 for d in detections if d["label"] == "person")
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(img, f"CAM 01   {stamp}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        info = f"People: {people}   FPS: {self.fps:.1f}"
        (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, info, (img.shape[1] - tw - 10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if zone_hit and int(time.time() * 2) % 2 == 0:
            cv2.circle(img, (img.shape[1] - 20, 48), 8, (0, 0, 255), -1)
            cv2.putText(img, "ALERT", (img.shape[1] - 85, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)

    # --- bookkeeping --------------------------------------------------
    def _maybe_alert(self, tid, label, frame):
        now = time.time()
        if now - self.last_alert.get(tid, 0) < config.ALERT_COOLDOWN:
            return
        self.last_alert[tid] = now
        self.log.add(tid, label, "Entered restricted zone", frame)

    def _update_fps(self):
        now = time.time()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst

    def totals(self):
        return {label: len(ids) for label, ids in self.seen_ids.items()}
