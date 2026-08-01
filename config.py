"""Shared configuration for the gaze tracker.

All thresholds the spec calls "configurable" live here. Defaults can be
overridden by a JSON file with the same nested structure, e.g.:

    python calibrate.py --config my_config.json

Only keys present in the JSON are overridden; everything else keeps its
default. Physical-screen values (screen_width_cm, viewing_distance_cm) are
ASSUMPTIONS used to convert pixel error into degrees of visual angle - set
them to your actual setup or the degree numbers will be wrong.
"""

import copy
import json

DEFAULTS = {
    # --- camera ---
    "camera_index": 0,
    "frame_width": 1280,
    "frame_height": 720,

    # --- physical geometry (used ONLY for px -> degrees conversion) ---
    # 34.4 cm is a typical 15.6" laptop panel width. 60 cm is a typical
    # laptop viewing distance. Change these to match the real setup.
    "screen_width_cm": 34.4,
    "viewing_distance_cm": 60.0,

    # --- blink rejection ---
    # Eye aspect ratio below this is treated as a blink and the frame is
    # discarded from calibration and marked invalid during recording.
    "blink_ear_threshold": 0.18,

    # --- calibration ---
    "calibration": {
        "settle_seconds": 1.3,        # dot shown this long before sampling
                                      # (was 0.8 - felt rushed in testing)
        "samples_per_point": 36,      # valid (non-blink) frames per point
                                      # (was 30)
        "sample_timeout_seconds": 8.0,  # give up on a point after this
                                        # (was 6.0)
        "holdout_points": 3,          # points held out for validation
        "holdout_seed": 0,            # deterministic holdout selection
        "ridge_alpha": 1.0,
        "grid_inset": 0.20,           # 3x3 grid at 20% / 50% / 80%
        "edge_margin": 0.06,          # mid-edge points 6% from the edge
        # Above this validation error, the profile is flagged low-quality
        # and analyze.py will REFUSE to export a heatmap.
        "max_validation_error_px": 180,
    },

    # --- recording ---
    "no_face_timeout_seconds": 3.0,   # abort/flag if no face this long
    "low_light_mean_gray": 40,        # mean gray below this = too dark
    "sessions_dir": "sessions",

    # --- session pre-flight: calibration transfer check ---
    # Before any data is recorded, the participant looks at a single center
    # dot and the model's RAW (unclipped) predictions are compared to it.
    # This catches the silent failure mode where a calibration that passed
    # its own holdout validation stops transferring to the session (re-
    # seating, posture change, glasses glare) and would otherwise record
    # garbage that only shows up at analysis time.
    "preflight": {
        "settle_seconds": 0.8,        # dot shown this long before sampling
        "sample_seconds": 1.5,        # sampling window
        "min_valid_samples": 10,      # fewer than this -> cannot judge
        # Median distance of raw predictions from the dot beyond this
        # fails the check. Deliberately generous: it is a transfer sanity
        # check, not an accuracy re-measurement.
        "max_center_error_px": 350,
    },
    # Raw predictions further outside the screen rectangle than this are
    # flagged `offscreen` in gaze.csv and marked invalid. A prediction far
    # off-screen is either a model failure or a look-away - not usable
    # attention data in either case.
    "offscreen_tolerance_px": 150,
    # analyze.py prints a loud warning if more than this fraction of a
    # session's frames were flagged off-screen.
    "offscreen_warn_fraction": 0.25,

    # --- head drift vs. calibration envelope ---
    "drift": {
        "center_tolerance": 0.08,     # normalized frame units beyond envelope
        "scale_tolerance": 0.15,      # fraction of calibration bbox scale
        "sustained_seconds": 1.0,     # must persist this long to count
    },

    # --- fixation detection (I-DT), in SCREEN pixels ---
    "fixation": {
        "dispersion_px": 120,
        "min_duration_ms": 120,
        "max_gap_ms": 150,            # invalid-data gaps longer than this
                                      # break a fixation
    },

    # --- heatmap ---
    "heatmap": {
        # None -> sigma defaults to the measured calibration error, so the
        # blur honestly reflects measurement uncertainty (min 60 px).
        "sigma_px": None,
        "alpha": 0.55,
    },
}


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | None = None) -> dict:
    """Return a config dict: DEFAULTS, optionally deep-merged with a JSON file."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            _deep_update(cfg, json.load(fh))
    return cfg


def px_to_degrees(error_px: float, screen_width_px: float, cfg: dict) -> float:
    """Convert a pixel distance on screen to degrees of visual angle.

    Uses the small-target formula deg = 2 * atan(size_cm / (2 * distance_cm)).
    Depends on the ASSUMED physical screen width and viewing distance in cfg.
    """
    import math

    cm_per_px = cfg["screen_width_cm"] / float(screen_width_px)
    size_cm = error_px * cm_per_px
    return math.degrees(2.0 * math.atan(size_cm / (2.0 * cfg["viewing_distance_cm"])))
