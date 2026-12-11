import argparse

import cv2

import config
from detector import SurveillanceDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=config.VIDEO_SOURCE)
    p.add_argument("--save", help="write the annotated video to this file")
    p.add_argument("--no-show", action="store_true", help="don't open a preview window")
    p.add_argument("--max-frames", type=int, default=0)
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")

    detector = SurveillanceDetector()
    writer = None
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _ = detector.process(frame)
        if args.save and writer is None:
            h, w = out.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) or 20
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if writer:
            writer.write(out)
        if not args.no_show:
            cv2.imshow("Surveillance - press q to quit", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"processed {n} frames, {len(detector.log.recent)} alerts, totals: {detector.totals()}")


if __name__ == "__main__":
    main()
