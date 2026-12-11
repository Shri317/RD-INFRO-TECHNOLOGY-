# Real-Time Object Detection for Security Surveillance

Author: Shriyansh

A system that detects and tracks people and vehicles in webcam or CCTV footage. Each object gets a box and a tracking ID, and an alert is logged (with a snapshot) when a person enters a restricted zone. The live view is shown in a simple web dashboard.

## Technologies
Python, OpenCV, YOLOv8 (Ultralytics), ByteTrack, Flask

## How it works
1. **Data preparation** (`prepare_data.py`): extracts every Nth frame from videos, drops blurry and near-duplicate frames, resizes them, splits into train/validation and writes `data.yaml`. Frames can be pre-labelled with the pretrained model and then corrected by hand.
2. **Training** (`train.py`): fine-tunes YOLOv8n on the prepared frames and saves the best weights to `models/best.pt`.
3. **Real-time processing** (`video_source.py`, `detector.py`): frames are read in a separate thread with OpenCV, YOLOv8 detects the objects, ByteTrack keeps the same ID for each one, and the bottom-centre of each person's box is tested against the restricted zone polygon.
4. **Optimisation** (`export_model.py`, `benchmark.py`): exports the model to ONNX / OpenVINO / TensorRT and compares the speed. On the 2-core CPU used for testing, ONNX was slower than the PyTorch model (10.9 vs 14.0 FPS), so the results depend on the hardware.
5. **Deployment** (`app.py`): Flask streams the annotated video and serves the dashboard, a stats endpoint and the alert log.

## Files
```
config.py            settings (video source, classes, restricted zone)
video_source.py      threaded video reader
detector.py          detection, tracking, alerts
run_video.py         OpenCV window / save output video
app.py               Flask server
templates/, static/  dashboard
prepare_data.py      dataset preparation
train.py             training
export_model.py      model export
benchmark.py         speed comparison
tests/               unit tests and a test clip generator
outputs/             alert log, snapshots, sample output
```

## Notes
- `data/raw_videos/sample.mp4` is a test clip made from a street photo because no camera was available while testing. Real footage should be used for the final demo.
- The pretrained COCO model is used for detection. No custom training was run, as that needs labelled footage.
- Tracking IDs can change when people cross paths or leave and re-enter the frame.
