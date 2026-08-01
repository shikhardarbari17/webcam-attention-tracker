"""Synthetic tests for AOI stats, screen->image mapping, and heatmap splat."""

import numpy as np
import pandas as pd
import pytest

from analyze import _in_aoi, aoi_report, screen_to_image, splat_fixations


def fx_row(start, dur, x, y):
    return {"start": start, "end": start + dur, "duration": dur,
            "cx": x, "cy": y, "n_samples": 5, "img_x": x, "img_y": y}


AOIS = [
    {"name": "nav", "x": 0, "y": 0, "w": 200, "h": 100},
    {"name": "hero", "x": 300, "y": 200, "w": 200, "h": 200},
    {"name": "footer", "x": 0, "y": 800, "w": 500, "h": 100},
]


class TestAoiReport:
    def setup_method(self):
        # visit nav, leave, revisit nav, then hero; never touch footer
        self.fixations = pd.DataFrame([
            fx_row(1.0, 0.5, 50, 50),      # nav (visit 1)
            fx_row(2.0, 0.4, 600, 600),    # outside everything
            fx_row(3.0, 0.3, 150, 80),     # nav (visit 2 -> one revisit)
            fx_row(4.0, 1.0, 400, 300),    # hero
        ])
        self.report = aoi_report(self.fixations, AOIS, session_duration=10.0)
        self.by_name = self.report.set_index("aoi")

    def test_nav_metrics(self):
        nav = self.by_name.loc["nav"]
        assert nav["time_to_first_fixation_s"] == pytest.approx(1.0)
        assert nav["total_dwell_s"] == pytest.approx(0.8)
        assert nav["fixation_count"] == 2
        assert nav["revisit_count"] == 1
        assert nav["pct_of_session"] == pytest.approx(8.0)

    def test_hero_metrics(self):
        hero = self.by_name.loc["hero"]
        assert hero["time_to_first_fixation_s"] == pytest.approx(4.0)
        assert hero["total_dwell_s"] == pytest.approx(1.0)
        assert hero["fixation_count"] == 1
        assert hero["revisit_count"] == 0

    def test_never_fixated_aoi_is_empty_not_wrong(self):
        # negative case: an AOI that was never looked at must come back
        # empty, not with spurious values
        footer = self.by_name.loc["footer"]
        assert np.isnan(footer["time_to_first_fixation_s"])
        assert footer["total_dwell_s"] == 0.0
        assert footer["fixation_count"] == 0
        assert footer["revisit_count"] == 0
        assert footer["pct_of_session"] == 0.0

    def test_boundary_is_half_open(self):
        # x + w is OUTSIDE the AOI (half-open interval)
        assert _in_aoi(199.999, 50, AOIS[0]) is True
        assert _in_aoi(200.0, 50, AOIS[0]) is False

    def test_no_fixations_at_all(self):
        empty = pd.DataFrame(columns=["start", "end", "duration", "cx", "cy",
                                      "n_samples", "img_x", "img_y"])
        report = aoi_report(empty, AOIS, session_duration=10.0)
        assert (report["fixation_count"] == 0).all()
        assert report["time_to_first_fixation_s"].isna().all()


class TestScreenToImage:
    def test_letterbox_mapping(self):
        # 1000x500 stimulus on a 1920x1080 screen -> scale 1.92,
        # displayed 1920x960 at offset (0, 60)
        meta = {
            "display_rect": {"x": 0, "y": 60, "w": 1920, "h": 960},
            "stimulus": {"width": 1000, "height": 500},
        }
        ix, iy = screen_to_image(np.array([960.0]), np.array([540.0]), meta)
        assert ix[0] == pytest.approx(500.0)
        assert iy[0] == pytest.approx(250.0)
        # top-left corner of the displayed image maps to image (0, 0)
        ix, iy = screen_to_image(np.array([0.0]), np.array([60.0]), meta)
        assert ix[0] == pytest.approx(0.0)
        assert iy[0] == pytest.approx(0.0)


class TestSplat:
    def test_total_mass_equals_total_duration(self):
        fx = pd.DataFrame([fx_row(0, 0.5, 10, 10), fx_row(1, 1.5, 40, 20)])
        canvas = splat_fixations(fx, img_w=100, img_h=50)
        assert canvas.sum() == pytest.approx(2.0)
        assert canvas[10, 10] == pytest.approx(0.5)
        assert canvas[20, 40] == pytest.approx(1.5)

    def test_out_of_bounds_fixation_ignored(self):
        fx = pd.DataFrame([fx_row(0, 0.5, 500, 500)])
        canvas = splat_fixations(fx, img_w=100, img_h=50)
        assert canvas.sum() == 0.0
