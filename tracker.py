"""Webcam capture and face-landmark extraction.

Responsibilities:
  - open the webcam (gracefully failing with a specific message if absent)
  - run MediaPipe face landmarking, handling both the legacy `solutions`
    FaceMesh API and the newer Tasks `FaceLandmarker` API depending on the
    installed mediapipe version
  - surface per-frame status: ok / blink / no_face / low_light
  - own the CONSENT GATE: the camera cannot be opened by calibrate.py or
    record.py without the participant passing the consent screen first

This module is the ONLY place mediapipe is imported, and the import is lazy
(inside functions) so that the pure-math modules and the unit tests never
require it.

PRIVACY: this module never writes frames to disk. It exposes numeric
landmark arrays only.
"""

import os
import time

import cv2
import numpy as np

import features as feat

TASKS_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "models", "face_landmarker.task")
TASKS_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class CameraNotFoundError(RuntimeError):
    pass


class ModelFileMissingError(RuntimeError):
    pass


class ConsentDeclinedError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# MediaPipe compatibility layer
# ---------------------------------------------------------------------------

def _make_landmarker():
    """Return an object with .process(frame_bgr) -> (478,3) array or None.

    Checks the installed mediapipe version and picks the matching API:
      - mediapipe with `solutions.face_mesh` (<= 0.10.x): FaceMesh with
        refine_landmarks=True, which includes the iris points and needs no
        separate model file.
      - newer mediapipe without `solutions`: the Tasks FaceLandmarker, which
        needs models/face_landmarker.task on disk. If it is missing we raise
        with exact download instructions.
    """
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise ImportError(
            "mediapipe is not installed. Run: pip install -r requirements.txt"
        ) from exc

    version = getattr(mp, "__version__", "unknown")

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        print(f"[tracker] mediapipe {version}: using legacy FaceMesh API")
        return _LegacyFaceMesh(mp)

    print(f"[tracker] mediapipe {version}: using Tasks FaceLandmarker API")
    if not os.path.isfile(TASKS_MODEL_PATH):
        raise ModelFileMissingError(
            f"mediapipe {version} needs the FaceLandmarker model file, which "
            f"was not found at:\n  {TASKS_MODEL_PATH}\n"
            f"Fetch it with:\n"
            f"  mkdir -p models && curl -L -o {TASKS_MODEL_PATH} \\\n"
            f"    {TASKS_MODEL_URL}"
        )
    # A real model file is several MB. A tiny file is almost always a failed
    # download (proxy error page, truncated transfer) saved under the right
    # name - loading it produces a confusing crash, so catch it here.
    size = os.path.getsize(TASKS_MODEL_PATH)
    if size < 1_000_000:
        raise ModelFileMissingError(
            f"The model file at {TASKS_MODEL_PATH} is only {size} bytes - "
            f"that looks like a failed or blocked download, not a real model "
            f"(expected several MB). Delete it and re-download:\n"
            f"  rm {TASKS_MODEL_PATH}\n"
            f"  curl -L -o {TASKS_MODEL_PATH} \\\n"
            f"    {TASKS_MODEL_URL}"
        )
    return _TasksFaceLandmarker(mp, TASKS_MODEL_PATH)


class _LegacyFaceMesh:
    def __init__(self, mp):
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,   # adds iris landmarks 468-477
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lm = result.multi_face_landmarks[0].landmark
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)

    def close(self):
        self._mesh.close()


class _TasksFaceLandmarker:
    def __init__(self, mp, model_path: str):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._t0 = time.monotonic()

    def process(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.monotonic() - self._t0) * 1000)
        result = self._landmarker.detect_for_video(image, ts_ms)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)

    def close(self):
        self._landmarker.close()


# ---------------------------------------------------------------------------
# Screen helpers (used by calibrate.py and record.py)
# ---------------------------------------------------------------------------

def get_screen_size() -> tuple[int, int]:
    """Primary screen resolution via tkinter (stdlib, no extra dependency)."""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    size = (root.winfo_screenwidth(), root.winfo_screenheight())
    root.destroy()
    return size


CONSENT_TEXT = [
    "WEBCAM ATTENTION STUDY - CONSENT",
    "",
    "If you continue, this application will:",
    "  1. Turn on this computer's webcam and process the live video",
    "     to locate your face, eyes, and irises, in real time.",
    "  2. Record ONLY derived numbers: estimated on-screen gaze",
    "     coordinates, head pose angles, blink flags, and timestamps.",
    "",
    "It will NOT:",
    "  - save any video, photos, or images of you (no frames are ever",
    "    written to disk)",
    "  - upload anything (everything stays on this computer)",
    "  - store your name (sessions use a researcher-assigned code)",
    "",
    "You can stop at any time by pressing ESC. You can ask the",
    "researcher to delete all data for your participant code.",
    "",
    "Press  Y  to consent and continue.    Press  ESC  to decline.",
]


def show_consent_screen(screen_size: tuple[int, int] | None = None) -> bool:
    """Full-screen consent screen. Runs BEFORE any camera access.

    Returns True only on explicit consent (Y). ESC or window close declines.
    """
    if screen_size is None:
        screen_size = get_screen_size()
    sw, sh = screen_size
    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    canvas[:] = (25, 25, 25)

    y = int(sh * 0.15)
    for i, line in enumerate(CONSENT_TEXT):
        scale = 1.0 if i == 0 else 0.7
        color = (255, 255, 255) if i == 0 else (210, 210, 210)
        cv2.putText(canvas, line, (int(sw * 0.12), y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 2 if i == 0 else 1, cv2.LINE_AA)
        y += int(sh * 0.045)

    win = "consent"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    consent = False
    while True:
        cv2.imshow(win, canvas)
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("y"), ord("Y")):
            consent = True
            break
        if key == 27:  # ESC
            break
    cv2.destroyWindow(win)
    return consent


# ---------------------------------------------------------------------------
# Webcam tracker
# ---------------------------------------------------------------------------

class WebcamGazeTracker:
    """Owns the camera. Refuses to open it without an explicit consent token.

    Use:
        if not show_consent_screen():
            raise ConsentDeclinedError(...)
        with WebcamGazeTracker(cfg, consent=True) as cam:
            frame_info = cam.read()
    """

    def __init__(self, cfg: dict, consent: bool = False):
        if not consent:
            raise ConsentDeclinedError(
                "Camera access requires consent. Call show_consent_screen() "
                "first and pass consent=True only if it returned True."
            )
        self.cfg = cfg
        self._landmarker = _make_landmarker()
        self._cap = cv2.VideoCapture(cfg["camera_index"])
        if not self._cap.isOpened():
            self._landmarker.close()
            raise CameraNotFoundError(
                f"No camera found at index {cfg['camera_index']}. Check that a "
                f"webcam is connected and not in use by another application, "
                f"or set a different camera_index in the config."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["frame_width"])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])
        self._last_face_time = time.monotonic()

    def read(self) -> dict:
        """Read one frame and return per-frame info (never the frame pixels
        to callers that persist data).

        Returns dict:
          status     : "ok" | "blink" | "no_face" | "low_light" | "camera_error"
          landmarks  : (478,3) array or None
          frame_size : (w, h)
          extras     : features.extract_frame_features output when a face is
                       found, else None
          no_face_for: seconds since a face was last seen
        """
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return {"status": "camera_error", "landmarks": None,
                    "frame_size": None, "extras": None, "no_face_for": None}

        h, w = frame.shape[:2]
        mean_gray = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        low_light = mean_gray < self.cfg["low_light_mean_gray"]

        landmarks = self._landmarker.process(frame)
        now = time.monotonic()
        if landmarks is None:
            status = "low_light" if low_light else "no_face"
            return {"status": status, "landmarks": None, "frame_size": (w, h),
                    "extras": None, "no_face_for": now - self._last_face_time}

        self._last_face_time = now
        extras = feat.extract_frame_features(
            landmarks, (w, h), self.cfg["blink_ear_threshold"])
        status = "blink" if extras["blink"] else "ok"
        if low_light:
            status = "low_light"
        return {"status": status, "landmarks": landmarks, "frame_size": (w, h),
                "extras": extras, "no_face_for": 0.0}

    def close(self):
        self._cap.release()
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def diagnose_and_exit_if_unusable(sample_seconds: float, tracker: "WebcamGazeTracker"):
    """Run the camera briefly; if it is unusable, say exactly which problem."""
    t0 = time.monotonic()
    statuses = []
    while time.monotonic() - t0 < sample_seconds:
        statuses.append(tracker.read()["status"])
    if not statuses:
        raise CameraNotFoundError("Camera produced no frames.")
    counts = {s: statuses.count(s) for s in set(statuses)}
    total = len(statuses)
    if counts.get("camera_error", 0) > total * 0.5:
        raise CameraNotFoundError("Camera stopped delivering frames.")
    if counts.get("low_light", 0) > total * 0.6:
        raise RuntimeError(
            "Lighting is too poor for reliable tracking. Add light in front "
            "of the participant's face (avoid strong backlight) and retry.")
    if counts.get("no_face", 0) > total * 0.6:
        raise RuntimeError(
            "No face detected for several seconds. Check that the participant "
            "is centered in the camera view and the camera is unobstructed.")


if __name__ == "__main__":
    # Standalone preview: prints per-frame status and key features.
    # Requires a physical webcam; press Ctrl+C to stop.
    from config import load_config
    cfg = load_config()
    if not show_consent_screen():
        raise SystemExit("Consent declined - exiting without opening the camera.")
    with WebcamGazeTracker(cfg, consent=True) as cam:
        diagnose_and_exit_if_unusable(3.0, cam)
        print("Tracking. Ctrl+C to stop.")
        try:
            while True:
                info = cam.read()
                if info["extras"]:
                    e = info["extras"]
                    print(f"{info['status']:>9s}  ear={min(e['ear']):.2f}  "
                          f"yaw={e['pose'][0]: 6.1f}  pitch={e['pose'][1]: 6.1f}  "
                          f"iris_dx={e['features'][0]: .3f}")
                else:
                    print(info["status"])
        except KeyboardInterrupt:
            pass
