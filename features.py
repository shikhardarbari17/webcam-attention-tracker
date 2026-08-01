"""Feature extraction from face landmarks.

Pure math: this module NEVER imports mediapipe or opens a camera, so all of
it is unit-testable on synthetic landmark arrays (see tests/test_features.py).

Input convention
----------------
`landmarks` is a numpy array of shape (478, 3). Columns are (x, y, z) in
MediaPipe's normalized image coordinates: x and y in [0, 1] relative to frame
width and height, y increasing DOWNWARD. Indices 468-477 are the iris points
produced by FaceMesh(refine_landmarks=True) or the FaceLandmarker task.

Feature vector (in order, see FEATURE_NAMES):
  - per-eye iris offsets from the eye-corner midpoint, normalized by that
    eye's corner-to-corner width (the primary gaze signal)
  - head pose yaw / pitch / roll in degrees via solvePnP against a canonical
    3D face model
  - face bounding-box center and scale (distance / position proxy)
  - interaction terms between mean iris offset and yaw / pitch, because the
    mapping from iris offset to screen position changes with head rotation
"""

import math

import cv2
import numpy as np

# --- landmark indices (MediaPipe FaceMesh topology) ---
# 6-point sets for eye aspect ratio: [p1, p2, p3, p4, p5, p6] where p1-p4 is
# the horizontal axis and (p2,p6), (p3,p5) are vertical pairs.
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]

RIGHT_EYE_CORNERS = (33, 133)   # outer, inner
LEFT_EYE_CORNERS = (362, 263)   # inner, outer
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473

# Landmarks used for head pose, paired row-for-row with MODEL_POINTS_3D.
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]  # nose, chin, R eye, L eye, R mouth, L mouth

# Canonical 3D face model (mm-ish units). Axes chosen to match image
# conventions so a frontal face gives a near-identity rotation:
#   +x -> image right, +y -> image DOWN, +z -> into the head (away from camera).
MODEL_POINTS_3D = np.array(
    [
        [0.0, 0.0, 0.0],        # nose tip        (landmark 1)
        [0.0, 63.6, 12.5],      # chin            (landmark 152)
        [-43.3, -32.7, 26.0],   # right eye outer (landmark 33)
        [43.3, -32.7, 26.0],    # left eye outer  (landmark 263)
        [-28.9, 28.9, 24.1],    # mouth right     (landmark 61)
        [28.9, 28.9, 24.1],     # mouth left      (landmark 291)
    ],
    dtype=np.float64,
)

FEATURE_NAMES = [
    "iris_r_dx", "iris_r_dy",
    "iris_l_dx", "iris_l_dy",
    "yaw_deg", "pitch_deg", "roll_deg",
    "bbox_cx", "bbox_cy", "bbox_scale",
    "iris_dx_x_yaw", "iris_dy_x_pitch",
    "iris_dx_x_pitch", "iris_dy_x_yaw",
]


def eye_aspect_ratio(landmarks: np.ndarray, indices: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|). Small when the eye is closed."""
    p = landmarks[indices, :2]
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-9:
        return 0.0
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    return float((v1 + v2) / (2.0 * horizontal))


def both_ears(landmarks: np.ndarray) -> tuple[float, float]:
    return (
        eye_aspect_ratio(landmarks, RIGHT_EYE_EAR),
        eye_aspect_ratio(landmarks, LEFT_EYE_EAR),
    )


def blink_detected(landmarks: np.ndarray, threshold: float) -> bool:
    """A frame counts as a blink if EITHER eye's EAR drops below threshold."""
    ear_r, ear_l = both_ears(landmarks)
    return min(ear_r, ear_l) < threshold


def iris_offsets(landmarks: np.ndarray) -> dict[str, float]:
    """Iris center offset from the eye-corner midpoint, per eye.

    Normalized by that eye's corner-to-corner width so the feature is
    (mostly) invariant to distance from the camera.
    """
    out = {}
    for prefix, corners, iris_idx in (
        ("r", RIGHT_EYE_CORNERS, RIGHT_IRIS_CENTER),
        ("l", LEFT_EYE_CORNERS, LEFT_IRIS_CENTER),
    ):
        c1 = landmarks[corners[0], :2]
        c2 = landmarks[corners[1], :2]
        width = np.linalg.norm(c1 - c2)
        mid = (c1 + c2) / 2.0
        iris = landmarks[iris_idx, :2]
        if width < 1e-9:
            dx, dy = 0.0, 0.0
        else:
            dx = float((iris[0] - mid[0]) / width)
            dy = float((iris[1] - mid[1]) / width)
        out[f"{prefix}_dx"] = dx
        out[f"{prefix}_dy"] = dy
    return out


def _euler_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """Rotation matrix -> (yaw, pitch, roll) in degrees.

    Convention: intrinsic rotations about the camera axes with x -> image
    right, y -> image down, z -> into the scene. Near-identity R gives all
    zeros. The absolute sign convention matters less than consistency: the
    regression only needs features that vary smoothly and monotonically with
    head motion around the frontal pose.
    """
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock, roll undefined
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def camera_matrix(frame_size: tuple[int, int]) -> np.ndarray:
    """Approximate pinhole camera: focal length = frame width, center principal point."""
    w, h = frame_size
    f = float(w)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)


def head_pose(landmarks: np.ndarray, frame_size: tuple[int, int]) -> tuple[float, float, float]:
    """Estimate (yaw, pitch, roll) in degrees via solvePnP.

    frame_size is (width, height) in pixels; landmarks are normalized, so we
    scale them back to pixels for the PnP solve. Uses an approximate camera
    matrix (no per-device calibration), which is fine for a smooth,
    consistent pose feature - do not treat the angles as metrically exact.
    """
    w, h = frame_size
    image_points = landmarks[POSE_LANDMARKS, :2] * np.array([w, h], dtype=np.float64)
    cam = camera_matrix(frame_size)
    dist = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _tvec = cv2.solvePnP(
        MODEL_POINTS_3D, image_points.astype(np.float64), cam, dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0
    R, _ = cv2.Rodrigues(rvec)
    return _euler_from_rotation(R)


def face_bbox(landmarks: np.ndarray) -> tuple[float, float, float]:
    """(center_x, center_y, scale) of the landmark bounding box.

    All in normalized frame units. scale = sqrt(w * h) is the distance proxy:
    it shrinks as the participant moves away from the camera.
    """
    xy = landmarks[:, :2]
    mins = xy.min(axis=0)
    maxs = xy.max(axis=0)
    cx, cy = (mins + maxs) / 2.0
    w, h = maxs - mins
    return float(cx), float(cy), float(math.sqrt(max(w, 0.0) * max(h, 0.0)))


def extract_frame_features(landmarks: np.ndarray, frame_size: tuple[int, int],
                           blink_threshold: float = 0.18) -> dict:
    """Everything downstream code needs from one frame's landmarks.

    Returns a dict with:
      features : np.ndarray aligned with FEATURE_NAMES
      names    : FEATURE_NAMES
      blink    : bool
      ear      : (ear_right, ear_left)
      pose     : (yaw, pitch, roll) degrees
      bbox     : (cx, cy, scale) normalized
    """
    ear_r, ear_l = both_ears(landmarks)
    blink = min(ear_r, ear_l) < blink_threshold
    offsets = iris_offsets(landmarks)
    yaw, pitch, roll = head_pose(landmarks, frame_size)
    cx, cy, scale = face_bbox(landmarks)

    mean_dx = (offsets["r_dx"] + offsets["l_dx"]) / 2.0
    mean_dy = (offsets["r_dy"] + offsets["l_dy"]) / 2.0

    vector = np.array(
        [
            offsets["r_dx"], offsets["r_dy"],
            offsets["l_dx"], offsets["l_dy"],
            yaw, pitch, roll,
            cx, cy, scale,
            mean_dx * yaw, mean_dy * pitch,
            mean_dx * pitch, mean_dy * yaw,
        ],
        dtype=np.float64,
    )
    return {
        "features": vector,
        "names": FEATURE_NAMES,
        "blink": blink,
        "ear": (ear_r, ear_l),
        "pose": (yaw, pitch, roll),
        "bbox": (cx, cy, scale),
    }


if __name__ == "__main__":
    # Standalone smoke test on synthetic data (no camera needed).
    rng = np.random.default_rng(0)
    lm = rng.uniform(0.3, 0.7, size=(478, 3))
    out = extract_frame_features(lm, (1280, 720))
    for name, val in zip(out["names"], out["features"]):
        print(f"{name:>16s}: {val: .4f}")
    print("blink:", out["blink"], " ear:", out["ear"])
