import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

import config
from detector import SurveillanceDetector
from video_source import VideoSource

app = Flask(__name__)


class Worker:
    # one background thread does the detection, all browser tabs share the result

    def __init__(self):
        self.source = VideoSource(config.VIDEO_SOURCE, loop=config.LOOP_VIDEO).start()
        self.detector = SurveillanceDetector()
        self.lock = threading.Lock()
        self.jpeg = None
        self.detections = []
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            frame = self.source.read()
            if frame is None:
                time.sleep(0.02)
                continue
            annotated, dets = self.detector.process(frame)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
            if ok:
                with self.lock:
                    self.jpeg = buf.tobytes()
                    self.detections = dets

    def latest(self):
        with self.lock:
            return self.jpeg, list(self.detections)


worker = None


def get_worker():
    global worker
    if worker is None:
        worker = Worker()
    return worker


@app.route("/")
def index():
    return render_template("index.html", source=str(config.VIDEO_SOURCE), model=config.MODEL_PATH.split("/")[-1])


def mjpeg():
    w = get_worker()
    last = None
    while True:
        jpeg, _ = w.latest()
        if jpeg is None or jpeg is last:
            time.sleep(0.03)
            continue
        last = jpeg
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def stats():
    w = get_worker()
    _, dets = w.latest()
    now = {}
    for d in dets:
        now[d["label"]] = now.get(d["label"], 0) + 1
    return jsonify(
        {
            "fps": round(w.detector.fps, 1),
            "current": now,
            "total_unique": w.detector.totals(),
            "in_zone": sum(1 for d in dets if d["in_zone"]),
            "alerts": len(w.detector.log.recent),
        }
    )


@app.route("/api/events")
def events():
    return jsonify(list(get_worker().detector.log.recent))


@app.route("/api/zone", methods=["GET", "POST"])
def zone():
    det = get_worker().detector
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if data.get("enabled") is False:
            det.set_zone(None)
        else:
            det.set_zone(data.get("points") or config.RESTRICTED_ZONE)
    return jsonify({"zone": det.zone_frac})


@app.route("/snapshots/<path:name>")
def snapshot(name):
    return send_from_directory(config.SNAPSHOT_DIR, name)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    get_worker()
    app.run(host="0.0.0.0", port=5000, threaded=True)
