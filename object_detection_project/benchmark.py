import sys
import time

import cv2
from ultralytics import YOLO

import config


def bench(path, video, frames=60):
    model = YOLO(path, task="detect")
    cap = cv2.VideoCapture(video)
    imgs = []
    while len(imgs) < frames:
        ok, f = cap.read()
        if not ok:
            break
        imgs.append(f)
    cap.release()
    model.predict(imgs[0], imgsz=config.IMG_SIZE, verbose=False)  # warm-up
    t0 = time.time()
    for f in imgs:
        model.predict(f, imgsz=config.IMG_SIZE, conf=config.CONF_THRESHOLD, verbose=False)
    dt = time.time() - t0
    return len(imgs) / dt, 1000 * dt / len(imgs)


if __name__ == "__main__":
    video = config.VIDEO_SOURCE
    paths = sys.argv[1:] or [config.MODEL_PATH]
    print(f"{'model':40s} {'FPS':>7s} {'ms/frame':>10s}")
    for p in paths:
        fps, ms = bench(p, video)
        print(f"{p:40s} {fps:7.1f} {ms:10.1f}")
