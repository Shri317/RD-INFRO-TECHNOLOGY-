import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/dataset/data.yaml")
    p.add_argument("--weights", default=config.MODEL_PATH)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu", help="'cpu', '0' for first GPU, etc.")
    args = p.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(config.BASE_DIR / "outputs" / "training"),
        name="surveillance",
        exist_ok=True,
        patience=15,
    )

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")

    best = Path(model.trainer.best)
    shutil.copy(best, config.BASE_DIR / "models" / "best.pt")
    print("saved models/best.pt")


if __name__ == "__main__":
    main()
