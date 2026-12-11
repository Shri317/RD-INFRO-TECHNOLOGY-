import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Video source: 0 = default webcam, or a file path, or an RTSP/HTTP CCTV URL
VIDEO_SOURCE = os.environ.get("VIDEO_SOURCE", "data/raw_videos/sample.mp4")

# Model weights (.pt, .onnx or an OpenVINO folder all work)
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "yolov8n.pt"))
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.35))
IMG_SIZE = int(os.environ.get("IMG_SIZE", 640))
TRACKER = "bytetrack.yaml"

# COCO class ids we care about for security monitoring
WATCH_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}

# Restricted zone as fractions of the frame (x, y). Alerts fire when a person
# stands inside it. Set to None to turn the zone off.
RESTRICTED_ZONE = [(0.45, 0.45), (0.98, 0.45), (0.98, 0.98), (0.45, 0.98)]

# Seconds before the same tracked object can raise another alert
ALERT_COOLDOWN = 10

LOG_FILE = BASE_DIR / "outputs" / "events.csv"
SNAPSHOT_DIR = BASE_DIR / "outputs" / "snapshots"

# Loop the video file when it ends (useful for demos)
LOOP_VIDEO = True
JPEG_QUALITY = 80
