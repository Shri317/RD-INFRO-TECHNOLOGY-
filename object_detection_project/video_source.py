import threading
import time

import cv2


class VideoSource:
    def __init__(self, source, loop=False):
        # numeric strings ("0", "1") mean a local webcam index
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.source = source
        self.loop = loop
        self.is_file = isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://"))
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.fps = 25.0
        self._open()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 25.0

    def start(self):
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()
        return self

    def _reader(self):
        delay = 1.0 / self.fps if self.is_file else 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file and self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if self.is_file:
                    self.running = False
                    break
                # live stream dropped: try to reconnect
                time.sleep(2)
                try:
                    self._open()
                except RuntimeError:
                    pass
                continue
            with self.lock:
                self.frame = frame
            if delay:
                time.sleep(delay)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
