"""Synthetic gaze-stream tests for I-DT fixation detection."""

import numpy as np
import pytest

from analyze import detect_fixations

FPS = 30.0
DT = 1.0 / FPS


def make_stream(segments, jitter=3.0, seed=0):
    """segments: list of (x, y, duration_s) fixation blobs, or ('saccade',
    (x0,y0), (x1,y1), n_samples) moves. Returns t, x, y arrays."""
    rng = np.random.default_rng(seed)
    t, x, y = [], [], []
    clock = 0.0
    for seg in segments:
        if seg[0] == "saccade":
            _, (x0, y0), (x1, y1), n = seg
            for k in range(n):
                frac = (k + 1) / (n + 1)
                t.append(clock); x.append(x0 + frac * (x1 - x0))
                y.append(y0 + frac * (y1 - y0))
                clock += DT
        else:
            cx, cy, dur = seg
            n = int(round(dur * FPS))
            for _ in range(n):
                t.append(clock)
                x.append(cx + rng.uniform(-jitter, jitter))
                y.append(cy + rng.uniform(-jitter, jitter))
                clock += DT
    return np.array(t), np.array(x), np.array(y)


class TestBasicDetection:
    def test_two_fixations_short_blob_rejected(self):
        t, x, y = make_stream([
            (100, 100, 0.40),
            ("saccade", (100, 100), (500, 400), 3),
            (500, 400, 0.40),
            ("saccade", (500, 400), (300, 300), 2),
            (300, 300, 0.066),          # 2 samples: below min duration
        ])
        fx = detect_fixations(t, x, y, dispersion_px=120, min_duration_ms=120)
        assert len(fx) == 2
        assert fx.iloc[0]["cx"] == pytest.approx(100, abs=10)
        assert fx.iloc[0]["cy"] == pytest.approx(100, abs=10)
        assert fx.iloc[1]["cx"] == pytest.approx(500, abs=10)
        assert fx.iloc[1]["cy"] == pytest.approx(400, abs=10)
        assert all(0.30 <= d <= 0.45 for d in fx["duration"])

    def test_dispersion_threshold_respected(self):
        # alternating jumps of 300 px can never satisfy a 120 px dispersion
        n = 60
        t = np.arange(n) * DT
        x = np.where(np.arange(n) % 2 == 0, 0.0, 300.0)
        y = np.zeros(n)
        fx = detect_fixations(t, x, y, dispersion_px=120, min_duration_ms=120)
        assert len(fx) == 0

    def test_single_long_fixation_duration(self):
        t, x, y = make_stream([(250, 250, 1.0)], jitter=2.0)
        fx = detect_fixations(t, x, y)
        assert len(fx) == 1
        assert fx.iloc[0]["duration"] == pytest.approx(1.0, abs=0.08)
        assert fx.iloc[0]["n_samples"] == len(t)


class TestGapHandling:
    def test_data_gap_breaks_fixation(self):
        # 0.2 s at (50,50), a 0.5 s hole (dropped frames), then only 0.08 s
        # more at the same spot: the tail alone is too short to count.
        t1, x1, y1 = make_stream([(50, 50, 0.20)], jitter=1.0)
        t2, x2, y2 = make_stream([(50, 50, 0.08)], jitter=1.0, seed=1)
        t = np.concatenate([t1, t2 + t1[-1] + 0.5])
        x = np.concatenate([x1, x2])
        y = np.concatenate([y1, y2])
        fx = detect_fixations(t, x, y, dispersion_px=120, min_duration_ms=120,
                              max_gap_ms=150)
        assert len(fx) == 1
        assert fx.iloc[0]["end"] == pytest.approx(t1[-1], abs=1e-6)

    def test_no_gap_merges_into_one(self):
        t1, x1, y1 = make_stream([(50, 50, 0.20)], jitter=1.0)
        t2, x2, y2 = make_stream([(50, 50, 0.20)], jitter=1.0, seed=1)
        t = np.concatenate([t1, t2 + t1[-1] + DT])  # continuous sampling
        x = np.concatenate([x1, x2])
        y = np.concatenate([y1, y2])
        fx = detect_fixations(t, x, y)
        assert len(fx) == 1
        assert fx.iloc[0]["duration"] == pytest.approx(t[-1] - t[0], abs=1e-6)


class TestEdgeCases:
    def test_empty_input(self):
        fx = detect_fixations(np.array([]), np.array([]), np.array([]))
        assert len(fx) == 0
        assert list(fx.columns) == ["start", "end", "duration", "cx", "cy",
                                    "n_samples"]

    def test_too_short_overall(self):
        t = np.array([0.0, DT])
        x = np.array([10.0, 11.0])
        y = np.array([10.0, 11.0])
        assert len(detect_fixations(t, x, y)) == 0
