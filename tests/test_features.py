"""Synthetic-data tests for features.py. No camera, no mediapipe."""

import cv2
import numpy as np
import pytest

import features as feat


def blank_landmarks(fill: float = 0.5) -> np.ndarray:
    return np.full((478, 3), fill, dtype=np.float64)


def set_eye_open(lm, indices, x0=0.40, y0=0.50, width=0.06, opening=0.02):
    """Place a 6-point eye: p1-p4 horizontal, (p2,p6),(p3,p5) vertical pairs."""
    p1, p2, p3, p4, p5, p6 = indices
    lm[p1, :2] = (x0, y0)
    lm[p4, :2] = (x0 + width, y0)
    lm[p2, :2] = (x0 + width / 3, y0 - opening / 2)
    lm[p6, :2] = (x0 + width / 3, y0 + opening / 2)
    lm[p3, :2] = (x0 + 2 * width / 3, y0 - opening / 2)
    lm[p5, :2] = (x0 + 2 * width / 3, y0 + opening / 2)


class TestEyeAspectRatio:
    def test_open_eye_value(self):
        lm = blank_landmarks()
        set_eye_open(lm, feat.RIGHT_EYE_EAR, width=0.06, opening=0.02)
        ear = feat.eye_aspect_ratio(lm, feat.RIGHT_EYE_EAR)
        # (0.02 + 0.02) / (2 * 0.06) = 0.3333
        assert ear == pytest.approx(0.3333, abs=1e-3)

    def test_closed_eye_is_zero(self):
        lm = blank_landmarks()
        set_eye_open(lm, feat.RIGHT_EYE_EAR, width=0.06, opening=0.0)
        assert feat.eye_aspect_ratio(lm, feat.RIGHT_EYE_EAR) == pytest.approx(0.0, abs=1e-9)

    def test_blink_detected_on_one_closed_eye(self):
        lm = blank_landmarks()
        set_eye_open(lm, feat.RIGHT_EYE_EAR, opening=0.02)   # open  (EAR 0.33)
        set_eye_open(lm, feat.LEFT_EYE_EAR, x0=0.55, opening=0.002)  # closed
        assert feat.blink_detected(lm, threshold=0.18) is True

    def test_no_blink_when_both_open(self):
        lm = blank_landmarks()
        set_eye_open(lm, feat.RIGHT_EYE_EAR, opening=0.02)
        set_eye_open(lm, feat.LEFT_EYE_EAR, x0=0.55, opening=0.02)
        assert feat.blink_detected(lm, threshold=0.18) is False


class TestIrisOffsets:
    def test_known_geometry(self):
        lm = blank_landmarks()
        c_out, c_in = feat.RIGHT_EYE_CORNERS
        lm[c_out, :2] = (0.40, 0.50)
        lm[c_in, :2] = (0.46, 0.50)
        # iris 25% of eye-width right of midpoint, exactly on the axis
        lm[feat.RIGHT_IRIS_CENTER, :2] = (0.445, 0.50)
        off = feat.iris_offsets(lm)
        assert off["r_dx"] == pytest.approx(0.25, abs=1e-6)
        assert off["r_dy"] == pytest.approx(0.0, abs=1e-6)

    def test_centered_iris_is_zero_offset(self):
        lm = blank_landmarks()
        c_out, c_in = feat.LEFT_EYE_CORNERS
        lm[c_out, :2] = (0.55, 0.48)
        lm[c_in, :2] = (0.61, 0.48)
        lm[feat.LEFT_IRIS_CENTER, :2] = (0.58, 0.48)
        off = feat.iris_offsets(lm)
        assert off["l_dx"] == pytest.approx(0.0, abs=1e-6)
        assert off["l_dy"] == pytest.approx(0.0, abs=1e-6)


class TestHeadPose:
    """Project the canonical 3D model with a known rotation, then check the
    estimator recovers the same angles (self-consistent, noise-free)."""

    FRAME = (1280, 720)

    def _landmarks_for_rotation(self, rvec):
        tvec = np.array([[0.0], [0.0], [400.0]])
        cam = feat.camera_matrix(self.FRAME)
        projected, _ = cv2.projectPoints(
            feat.MODEL_POINTS_3D, np.asarray(rvec, dtype=np.float64), tvec,
            cam, None)
        lm = blank_landmarks()
        w, h = self.FRAME
        for idx, (px, py) in zip(feat.POSE_LANDMARKS, projected.reshape(-1, 2)):
            lm[idx, :2] = (px / w, py / h)
        return lm

    def test_frontal_face_near_zero(self):
        lm = self._landmarks_for_rotation(np.zeros((3, 1)))
        yaw, pitch, roll = feat.head_pose(lm, self.FRAME)
        assert abs(yaw) < 0.5 and abs(pitch) < 0.5 and abs(roll) < 0.5

    @pytest.mark.parametrize("rvec", [
        np.array([[0.0], [np.radians(12.0)], [0.0]]),     # yaw
        np.array([[np.radians(-8.0)], [0.0], [0.0]]),     # pitch
        np.array([[0.0], [0.0], [np.radians(15.0)]]),     # roll
        np.array([[np.radians(5.0)], [np.radians(-10.0)], [np.radians(4.0)]]),
    ])
    def test_recovers_known_rotation(self, rvec):
        lm = self._landmarks_for_rotation(rvec)
        estimated = feat.head_pose(lm, self.FRAME)
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        expected = feat._euler_from_rotation(R)
        assert np.allclose(estimated, expected, atol=1.0)


class TestFaceBbox:
    def test_known_bbox(self):
        lm = blank_landmarks()
        lm[0, :2] = (0.30, 0.40)
        lm[1, :2] = (0.70, 0.80)
        cx, cy, scale = feat.face_bbox(lm)
        assert cx == pytest.approx(0.50, abs=1e-9)
        assert cy == pytest.approx(0.60, abs=1e-9)
        assert scale == pytest.approx(0.40, abs=1e-9)


class TestFeatureVector:
    def test_shape_names_and_flags(self):
        lm = blank_landmarks()
        set_eye_open(lm, feat.RIGHT_EYE_EAR, opening=0.02)
        set_eye_open(lm, feat.LEFT_EYE_EAR, x0=0.55, opening=0.02)
        out = feat.extract_frame_features(lm, (1280, 720), blink_threshold=0.18)
        assert out["features"].shape == (len(feat.FEATURE_NAMES),)
        assert out["names"] == feat.FEATURE_NAMES
        assert out["blink"] is False
        assert np.all(np.isfinite(out["features"]))
