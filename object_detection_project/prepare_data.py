import argparse
import random
from pathlib import Path
import cv2
import numpy as np
import yaml
import config

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def is_blurry(img, threshold=60.0):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def is_duplicate(img, prev_small, threshold=6.0):
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 18))
    if prev_small is None:
        return False, small
    diff = np.abs(small.astype(float) - prev_small.astype(float)).mean()
    return diff < threshold, small


def extract_frames(video_dir, out_dir, every, width):
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for video in sorted(Path(video_dir).iterdir()):
        if video.suffix.lower() not in VIDEO_EXT:
            continue
        cap = cv2.VideoCapture(str(video))
        idx, prev, kept = 0, None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                h, w = frame.shape[:2]
                if w > width:
                    frame = cv2.resize(frame, (width, int(h * width / w)))
                dup, prev_small = is_duplicate(frame, prev)
                if not is_blurry(frame) and not dup:
                    name = f"{video.stem}_{idx:06d}.jpg"
                    cv2.imwrite(str(out_dir / name), frame)
                    saved.append(out_dir / name)
                    prev = prev_small
                    kept += 1
            idx += 1
        cap.release()
        print(f"{video.name}: {idx} frames read, {kept} kept")
    return saved


def autolabel(images, model_path):
    """Write YOLO .txt labels using the pretrained model (class ids = COCO ids)."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    keep = set(config.WATCH_CLASSES.keys())
    for img_path in images:
        res = model.predict(str(img_path), conf=0.4, verbose=False)[0]
        lines = []
        for box, cid in zip(res.boxes.xywhn.tolist(), res.boxes.cls.tolist()):
            if int(cid) in keep:
                x, y, w, h = box
                lines.append(f"{int(cid)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        img_path.with_suffix(".txt").write_text("\n".join(lines))


def split_dataset(images, root, val_ratio):
    random.seed(42)
    images = list(images)
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))
    splits = {"val": images[:n_val], "train": images[n_val:]}
    for split, files in splits.items():
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            f.rename(img_dir / f.name)
            label = f.with_suffix(".txt")
            if label.exists():
                label.rename(lbl_dir / label.name)
    return {k: len(v) for k, v in splits.items()}


def write_yaml(root):
    data = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {int(k): v for k, v in config.WATCH_CLASSES.items()},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", default="data/raw_videos")
    p.add_argument("--out", default="data/dataset")
    p.add_argument("--every", type=int, default=10, help="keep every Nth frame")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--autolabel", action="store_true", help="pre-label with the pretrained model")
    args = p.parse_args()

    root = Path(args.out)
    tmp = root / "_tmp"
    images = extract_frames(args.videos, tmp, args.every, args.width)
    if not images:
        raise SystemExit("No usable frames found. Check the --videos folder.")
    if args.autolabel:
        autolabel(images, config.MODEL_PATH)
    counts = split_dataset(images, root, args.val)
    write_yaml(root)
    try:
        tmp.rmdir()
    except OSError:
        pass
    print("dataset ready:", counts, "->", root / "data.yaml")


if __name__ == "__main__":
    main()
