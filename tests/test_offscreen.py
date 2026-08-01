"""Tests for off-screen gaze detection and the pre-flight transfer check.

All pure math / decision logic - no camera, no mediapipe. The live UI
wrapper (record.run_preflight) is intentionally NOT covered here; it needs
a real webcam and is exercised manually.
"""

import numpy as np

from record import (OffscreenMonitor, offscreen_amount, preflight_verdict)

SCREEN = (1920, 1080)
PF_CFG = {"settle_seconds": 0.8, "sample_seconds": 1.5,
          "min_valid_samples": 10, "max_center_error_px": 350}
TOL = 150.0
CENTER = (SCREEN[0] / 2.0, SCREEN[1] / 2.0)


def _points(x, y, n=20, jitter=5.0, seed=0):
    rng = np.random.default_rng(seed)
    return [(x + rng.uniform(-jitter, jitter),
             y + rng.uniform(-jitter, jitter)) for _ in range(n)]


# ---------------------------------------------------------------------------
# offscreen_amount
# ---------------------------------------------------------------------------

def test_onscreen_prediction_has_zero_offscreen_amount():
    assert offscreen_amount(960, 540, *SCREEN) == 0.0
    assert offscreen_amount(0, 0, *SCREEN) == 0.0
    assert offscreen_amount(1919, 1079, *SCREEN) == 0.0


def test_offscreen_amount_above_top_edge():
    # This is exactly the observed real-world failure: raw y < 0.
    assert offscreen_amount(960, -300, *SCREEN) == 300.0


def test_offscreen_amount_beyond_right_edge():
    assert offscreen_amount(1919 + 250, 540, *SCREEN) == 250.0


def test_offscreen_amount_corner_uses_euclidean_distance():
    amt = offscreen_amount(-30, -40, *SCREEN)
    assert abs(amt - 50.0) < 1e-9  # 3-4-5 triangle


# ---------------------------------------------------------------------------
# preflight_verdict
# ---------------------------------------------------------------------------

def test_preflight_passes_when_predictions_land_near_center():
    v = preflight_verdict(_points(*CENTER), CENTER, SCREEN, PF_CFG, TOL)
    assert v["ok"] is True
    assert v["center_error_px"] < 50
    assert v["offscreen_frac"] == 0.0


def test_preflight_fails_on_the_observed_failure_mode():
    # Median prediction pinned far above the screen top, like the real
    # broken session (gaze_y clipped to 0 on all 493 frames).
    v = preflight_verdict(_points(700, -250), CENTER, SCREEN, PF_CFG, TOL)
    assert v["ok"] is False
    assert v["center_error_px"] > PF_CFG["max_center_error_px"]
    assert "not transferring" in v["reason"]


def test_preflight_fails_with_too_few_valid_samples():
    v = preflight_verdict(_points(*CENTER, n=4), CENTER, SCREEN, PF_CFG, TOL)
    assert v["ok"] is False
    assert v["center_error_px"] is None
    assert "valid samples" in v["reason"]


def test_preflight_reports_offscreen_fraction():
    pts = _points(*CENTER, n=10) + _points(960, -400, n=10)
    v = preflight_verdict(pts, CENTER, SCREEN, PF_CFG, TOL)
    assert abs(v["offscreen_frac"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# OffscreenMonitor (sustained-run warning/episode logic)
# ---------------------------------------------------------------------------

def test_monitor_counts_one_episode_for_a_sustained_run():
    m = OffscreenMonitor(sustained_seconds=1.0)
    for i in range(40):                      # 2.0s continuously off-screen
        m.update(True, now=i * 0.05)
    assert m.episodes == 1


def test_monitor_ignores_brief_blips_and_counts_separate_episodes():
    m = OffscreenMonitor(sustained_seconds=1.0)
    m.update(True, now=0.0)
    m.update(True, now=0.5)                  # only 0.5s - below threshold
    m.update(False, now=0.6)                 # back on-screen: reset
    assert m.episodes == 0
    for i in range(30):                      # second run, 1.5s sustained
        m.update(True, now=1.0 + i * 0.05)
    m.update(False, now=3.0)
    for i in range(30):                      # third run, sustained again
        m.update(True, now=4.0 + i * 0.05)
    assert m.episodes == 2
