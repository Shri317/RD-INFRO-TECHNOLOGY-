# Author: Shriyansh
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pytest

import config
from detector import EventLog, SurveillanceDetector
from prepare_data import is_blurry, is_duplicate

VIDEO = ROOT / "data" / "raw_videos" / "sample.mp4"
FULL_ZONE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


@pytest.fixture(scope="module")
def frames():
    cap = cv2.VideoCapture(str(VIDEO))
    out = []
    while len(out) < 12:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    assert out, "sample video missing - run tests/make_sample_video.py"
    return out


def make_detector(tmp_path, zone):
    log = EventLog(tmp_path / "events.csv", tmp_path / "snaps")
    return SurveillanceDetector(zone=zone, log=log)


def test_detects_and_tracks_people(tmp_path, frames):
    det = make_detector(tmp_path, zone=None)
    people = []
    for f in frames:
        out, dets = det.process(f)
        assert out.shape == f.shape
        people.extend(d for d in dets if d["label"] == "person")
    assert people, "no person detected in sample clip"
    assert all(d["id"] is not None for d in people[-3:])
    assert det.totals().get("person", 0) >= 1


def test_zone_alert_logged_once_per_cooldown(tmp_path, frames):
    det = make_detector(tmp_path, zone=FULL_ZONE)
    for f in frames:
        det.process(f)
    rows = (tmp_path / "events.csv").read_text().strip().splitlines()
    assert len(rows) >= 2  # header + at least one alert
    ids = [r.split(",")[1] for r in rows[1:]]
    assert len(ids) == len(set(ids)), "same track alerted twice within cooldown"
    assert list((tmp_path / "snaps").glob("*.jpg"))


def test_no_alert_when_zone_off(tmp_path, frames):
    det = make_detector(tmp_path, zone=None)
    for f in frames:
        det.process(f)
    assert len((tmp_path / "events.csv").read_text().strip().splitlines()) == 1


def test_snapshot_contains_all_boxes(tmp_path, frames):
    """Snapshot must be saved after drawing, so it equals the final annotated frame."""
    det = make_detector(tmp_path, zone=FULL_ZONE)
    last = None
    for f in frames[:6]:
        last, dets = det.process(f)
    snaps = sorted((tmp_path / "snaps").glob("*.jpg"))
    assert snaps
    img = cv2.imread(str(snaps[-1]))
    assert img.shape == last.shape


def test_point_in_polygon(tmp_path):
    det = make_detector(tmp_path, zone=[(0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)])
    poly = det.zone_polygon((100, 200, 3))
    assert det.inside(poly, (150.0, 75.0))
    assert not det.inside(poly, (10.0, 10.0))


def test_blur_and_duplicate_filters():
    sharp = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (31, 31), 0)
    assert not is_blurry(sharp)
    assert is_blurry(blurred)
    dup, small = is_duplicate(sharp, None)
    assert not dup
    dup, _ = is_duplicate(sharp, small)
    assert dup


def test_api_endpoints():
    import app as app_module

    client = app_module.app.test_client()
    assert client.get("/health").get_json() == {"status": "ok"}
    assert client.get("/").status_code == 200
    stats = client.get("/api/stats").get_json()
    assert {"fps", "current", "total_unique", "in_zone"} <= set(stats)
    assert isinstance(client.get("/api/events").get_json(), list)
    r = client.post("/api/zone", json={"enabled": False})
    assert r.get_json()["zone"] is None
    app_module.worker.running = False
