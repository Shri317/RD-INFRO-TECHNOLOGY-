import argparse

from ultralytics import YOLO

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=config.MODEL_PATH)
    p.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine"])
    p.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    p.add_argument("--half", action="store_true", help="FP16 (GPU / TensorRT only)")
    args = p.parse_args()

    model = YOLO(args.weights)
    path = model.export(format=args.format, imgsz=args.imgsz, half=args.half, simplify=True)
    print("exported to:", path)


if __name__ == "__main__":
    main()
