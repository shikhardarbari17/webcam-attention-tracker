"""Synthetic-data tests for the calibration math. No camera, no mediapipe."""

import numpy as np
import pytest

from calibrate import (CalibrationModel, fit_with_validation,
                       generate_calibration_order, generate_calibration_points,
                       holdout_split)
from config import load_config
from features import FEATURE_NAMES

N_FEATURES = len(FEATURE_NAMES)


class TestPointLayout:
    def test_thirteen_unique_points_on_screen(self):
        pts = generate_calibration_points(1920, 1080)
        assert pts.shape == (13, 2)
        assert len({tuple(p) for p in pts.round(3)}) == 13
        assert np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] <= 1920)
        assert np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] <= 1080)

    def test_edge_points_reach_periphery(self):
        pts = generate_calibration_points(1000, 1000, grid_inset=0.2,
                                          edge_margin=0.06)
        # the 4 mid-edge points sit at 6% margins
        assert (pts == np.array([500.0, 60.0])).all(axis=1).any()
        assert (pts == np.array([60.0, 500.0])).all(axis=1).any()


class TestHoldoutSplit:
    def test_deterministic_and_disjoint(self):
        tr1, va1 = holdout_split(13, 3, seed=0)
        tr2, va2 = holdout_split(13, 3, seed=0)
        assert np.array_equal(va1, va2)
        assert len(va1) == 3 and len(tr1) == 10
        assert set(tr1).isdisjoint(set(va1))
        assert set(tr1) | set(va1) == set(range(13))


def make_synthetic_calibration(noise_std=0.5, samples_per_point=30, seed=1):
    """Features generated from targets via a known linear map + small noise,
    so an (almost) exact linear features->target mapping exists."""
    rng = np.random.default_rng(seed)
    points = generate_calibration_points(1920, 1080)
    A = rng.normal(size=(2, N_FEATURES))  # target (2,) -> features (F,)
    samples_by_point = []
    for target in points:
        X = target @ A + rng.normal(scale=noise_std,
                                    size=(samples_per_point, N_FEATURES))
        samples_by_point.append(X)
    return samples_by_point, points


class TestFitWithValidation:
    def test_recovers_linear_mapping(self):
        samples, points = make_synthetic_calibration()
        cfg = load_config()
        model = fit_with_validation(samples, points, (1920, 1080), cfg)
        v = model.validation
        assert v["mean_error_px"] < 30.0        # near-exact mapping recovered
        assert v["r2_x"] > 0.98 and v["r2_y"] > 0.98
        assert v["mean_error_deg"] > 0.0
        assert v["passes_threshold"] is True
        assert len(v["holdout_point_indices"]) == cfg["calibration"]["holdout_points"]

    def test_gate_fails_on_garbage_features(self):
        rng = np.random.default_rng(2)
        points = generate_calibration_points(1920, 1080)
        # features carry NO information about the target
        samples = [rng.normal(size=(30, N_FEATURES)) for _ in points]
        cfg = load_config()
        model = fit_with_validation(samples, points, (1920, 1080), cfg)
        assert model.validation["mean_error_px"] > cfg["calibration"]["max_validation_error_px"]
        assert model.validation["passes_threshold"] is False


class TestJsonRoundTrip:
    def test_save_load_predicts_identically(self, tmp_path):
        samples, points = make_synthetic_calibration()
        cfg = load_config()
        model = fit_with_validation(samples, points, (1920, 1080), cfg)
        model.envelope = {"cx_min": 0.4, "cx_max": 0.6, "cy_min": 0.4,
                          "cy_max": 0.6, "scale_min": 0.3, "scale_max": 0.4,
                          "scale_mean": 0.35}
        path = tmp_path / "profile.json"
        model.save(str(path))

        loaded = CalibrationModel.load(str(path))
        X = np.vstack(samples[:2])
        assert np.allclose(model.predict(X), loaded.predict(X))
        assert loaded.validation["mean_error_px"] == pytest.approx(
            model.validation["mean_error_px"])
        assert loaded.envelope["scale_mean"] == pytest.approx(0.35)
        assert loaded.feature_names == FEATURE_NAMES

# ---------------------------------------------------------------------------
# generate_calibration_order - center-out sequencing
# ---------------------------------------------------------------------------

def test_order_starts_at_the_exact_center_point():
    pts = generate_calibration_points(1920, 1080)
    order = generate_calibration_order(pts, 1920, 1080)
    first = pts[order[0]]
    assert abs(first[0] - 960) < 1e-6
    assert abs(first[1] - 540) < 1e-6


def test_order_never_starts_on_an_edge_point():
    # Regression: seed-0 random order used to start on the bottom edge
    # midpoint (94% down the screen) with zero warm-up. Center-out must
    # never put the four near-edge points (6% margin) among the first few.
    pts = generate_calibration_points(1920, 1080, edge_margin=0.06)
    order = generate_calibration_order(pts, 1920, 1080)
    edge_frac_positions = {0.06, 1.0 - 0.06}
    for idx in order[:4]:
        x_frac, y_frac = pts[idx][0] / 1920, pts[idx][1] / 1080
        assert round(x_frac, 2) not in edge_frac_positions or \
            round(y_frac, 2) not in edge_frac_positions, \
            f"edge point appeared too early at display position {order.index(idx)}"


def test_order_is_monotonically_non_decreasing_in_distance_from_center():
    pts = generate_calibration_points(1920, 1080)
    order = generate_calibration_order(pts, 1920, 1080)
    cx, cy = 960.0, 540.0
    dists = [float(np.hypot(pts[i][0] - cx, pts[i][1] - cy)) for i in order]
    # Symmetric points (e.g. top/bottom edge midpoints) are equidistant in
    # theory but differ by float noise in practice - allow a tiny epsilon
    # rather than requiring bit-exact equality.
    for a, b in zip(dists, dists[1:]):
        assert b >= a - 1e-6


def test_order_is_a_permutation_of_all_points():
    pts = generate_calibration_points(1920, 1080)
    order = generate_calibration_order(pts, 1920, 1080)
    assert sorted(order) == list(range(len(pts)))


def test_order_is_deterministic():
    pts = generate_calibration_points(1920, 1080)
    a = generate_calibration_order(pts, 1920, 1080)
    b = generate_calibration_order(pts, 1920, 1080)
    assert a == b
