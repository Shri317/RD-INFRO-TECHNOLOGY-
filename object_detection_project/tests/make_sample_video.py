# Author: Shriyansh
# Makes a short test video when no camera is available
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics.utils import ASSETS


def build(out_path, seconds=8, fps=20, size=(960, 540)):
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    h, w = img.shape[:2]
    scale = 1.6
    big = cv2.resize(img, None, fx=scale, fy=scale)
    bh, bw = big.shape[:2]
    cw, ch = int(bw * 0.7), int(bh * 0.6)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    total = seconds * fps
    for i in range(total):
        t = i / (total - 1)
        # slow pan left -> right with a gentle vertical drift
        x = int(t * (bw - cw))
        y = int((bh - ch) * (0.5 + 0.2 * np.sin(t * 2 * np.pi)))
        crop = big[y : y + ch, x : x + cw]
        writer.write(cv2.resize(crop, size))
    writer.release()


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/sample.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    build(out)
    print("wrote", out)
