"""
dual_cam_common.py
--------------------
Shared settings and helpers for the two-camera (LEFT + RIGHT) motion test.
Used by:  dual_cam_calibrate.py   and   dual_cam_motion_test.py
(find_cameras.py is standalone.)

Written for Windows (DirectShow). Install once
    pip install opencv-python numpy

Keep all four files in the SAME folder.
"""

import json
import os
import threading
import time

import cv2
import numpy as np

# ============================ EDIT THESE ============================
LEFT_INDEX =    2     # camera index of the camera on the LEFT  (find it with find_cameras.py)
RIGHT_INDEX = 0  # camera index of the camera on the RIGHT
FRAME_W = 640         # keep the SAME values when calibrating and when testing
FRAME_H = 480
TARGET_FPS = 30

# Field geometry in metres. Origin = floor point directly under the two cameras.
# x = to the right when you stand at the cameras looking down the field, y = forward.
FIELD_HALF_WIDTH = 1.27   # 2.54 m wide field
NUM_LANES = 4

# Motion-detection tuning. Start here, then tune from your own test results.
DIFF_THRESHOLD = 50       # how much a pixel's brightness must change (0-255)
MIN_BLOB_AREA = 1000       # smallest changed region (pixels) that counts as movement
GRACE_SECONDS = 1.5       # wait after "Red" before taking the reference picture
DEBOUNCE_FRAMES = 3       # movement must show in this many new frames in a row
CLUSTER_RADIUS_M = 0.6    # detections closer than this (metres) count as ONE player

CALIB_FILE = "dual_cam_calibration.json"
# ====================================================================

BACKEND = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY


class CameraThread:
    """Reads one camera in the background so the newest frame is always ready.
    This also avoids the 'old buffered frames' delay and stops one slow camera
    from blocking the other."""

    def __init__(self, index, name):
        self.index = index
        self.name = name
        self.cap = cv2.VideoCapture(index, BACKEND)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {name} (index {index}). "
                "Run find_cameras.py and fix LEFT_INDEX / RIGHT_INDEX in dual_cam_common.py."
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._count = 0
        self._fps = 0.0
        self._fps_n = 0
        self._fps_t0 = time.time()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.time()
            with self._lock:
                self._frame = frame
                self._stamp = now
                self._count += 1
            self._fps_n += 1
            if now - self._fps_t0 >= 1.0:
                self._fps = self._fps_n / (now - self._fps_t0)
                self._fps_n = 0
                self._fps_t0 = now

    def read(self):
        """Returns (frame_copy_or_None, timestamp, frame_counter)."""
        with self._lock:
            if self._frame is None:
                return None, 0.0, self._count
            return self._frame.copy(), self._stamp, self._count

    @property
    def fps(self):
        return self._fps

    def open_settings(self):
        """Opens the camera driver's own settings window (Windows only).
        Use it to switch OFF auto exposure / auto white balance / auto focus."""
        try:
            self.cap.set(cv2.CAP_PROP_SETTINGS, 1)
        except Exception as e:
            print(f"[{self.name}] could not open settings window: {e}")

    def stop(self):
        self._running = False
        time.sleep(0.05)
        self.cap.release()


# ----------------------- calibration helpers -----------------------

def load_calibration():
    """Returns {"LEFT": 3x3 matrix, "RIGHT": 3x3 matrix} for whatever is saved."""
    if not os.path.exists(CALIB_FILE):
        return {}
    with open(CALIB_FILE) as f:
        data = json.load(f)
    return {name: np.array(m, dtype=np.float64)
            for name, m in data.get("homographies", {}).items()}


def pixel_to_world(H, px, py):
    """Converts a pixel on the FLOOR into real-world (x, y) metres."""
    v = H @ np.array([px, py, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def lane_of(world_x):
    """Which of the NUM_LANES equal lanes a real-world x falls in (clamped)."""
    lane_w = (FIELD_HALF_WIDTH * 2) / NUM_LANES
    lane = int((world_x + FIELD_HALF_WIDTH) // lane_w)
    return max(0, min(NUM_LANES - 1, lane))


# ----------------------- motion-detection helpers -----------------------

def prep_gray(frame):
    """Grayscale + blur. The blur hides sensor noise and light flicker."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def motion_mask(gray, reference_gray, threshold=DIFF_THRESHOLD):
    """White = pixels that changed since the reference picture."""
    diff = cv2.absdiff(gray, reference_gray)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # remove specks
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)          # join nearby parts
    return mask


def find_blobs(mask, min_area=MIN_BLOB_AREA):
    """Returns [(x, y, w, h, area), ...] for every changed region big enough."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            blobs.append((x, y, w, h, area))
    return blobs


def cluster_detections(dets, radius=CLUSTER_RADIUS_M):
    """Groups detections (dicts with 'wx','wy') that are closer than `radius`
    metres, so one person seen by BOTH cameras (overlap strip) counts once."""
    groups = []
    used = [False] * len(dets)
    for i, d in enumerate(dets):
        if used[i]:
            continue
        group = [d]
        used[i] = True
        for j in range(i + 1, len(dets)):
            if used[j]:
                continue
            if np.hypot(dets[j]["wx"] - d["wx"], dets[j]["wy"] - d["wy"]) <= radius:
                group.append(dets[j])
                used[j] = True
        groups.append(group)
    return groups
