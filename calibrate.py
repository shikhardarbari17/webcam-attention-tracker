"""13-point gaze calibration.

Layout: an inner 3x3 grid (default at 20% / 50% / 80% of each screen axis)
plus 4 mid-edge points pushed close to the screen edges (default 6% margin) -
13 points total covering both the central region and the periphery.

Procedure per point: show the dot, wait a settle delay, then collect valid
frames (blinks and no-face frames discarded) until `samples_per_point` frames
or a timeout. Every valid frame becomes one training row.

Model: StandardScaler + multi-output Ridge regression mapping the feature
vector to screen (x, y) in pixels.

Validation: `holdout_points` entire points (all their samples) are held out,
the model is fit on the rest, and we report mean euclidean error in pixels
AND degrees of visual angle plus R-squared per axis on the held-out points.
The final saved model is then refit on ALL points (the holdout numbers are
an error ESTIMATE, stored in the profile). If the validation error exceeds
`max_validation_error_px`, the profile is flagged low-quality and analyze.py
will refuse to export a heatmap from sessions recorded with it.

The profile is saved as JSON (coefficients, scaler stats, validation report,
and the head-position "envelope" seen during calibration) so a participant
can resume later without recalibrating.

The pure-math parts (CalibrationModel, point generation, holdout logic) never
touch the camera and are unit-tested on synthetic data in tests/.
"""

import argparse
import datetime as dt
import json
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from config import load_config, px_to_degrees
from features import FEATURE_NAMES


# ---------------------------------------------------------------------------
# Pure math: model + point layout (unit-tested, no camera)
# ---------------------------------------------------------------------------

class CalibrationModel:
    """Standardized multi-output Ridge from features to screen (x, y) px.

    Stored as plain JSON (means, scales, coefficients) rather than a pickle,
    so profiles are inspectable and portable.
    """

    def __init__(self, feature_names=None):
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.scaler_mean = None
        self.scaler_scale = None
        self.coef = None        # shape (2, n_features)
        self.intercept = None   # shape (2,)
        self.screen_size = None
        self.validation = {}
        self.envelope = {}
        self.created = None
        self.alpha = 1.0

    def fit(self, X: np.ndarray, Y: np.ndarray, alpha: float = 1.0):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        scaler = StandardScaler().fit(X)
        ridge = Ridge(alpha=alpha).fit(scaler.transform(X), Y)
        self.scaler_mean = scaler.mean_.copy()
        self.scaler_scale = scaler.scale_.copy()
        self.coef = np.asarray(ridge.coef_, dtype=np.float64)
        self.intercept = np.asarray(ridge.intercept_, dtype=np.float64)
        self.alpha = alpha
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (X - self.scaler_mean) / self.scaler_scale
        return Xs @ self.coef.T + self.intercept

    # --- JSON persistence ---
    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "screen_size": self.screen_size,
            "validation": self.validation,
            "envelope": self.envelope,
            "created": self.created,
            "ridge_alpha": self.alpha,
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationModel":
        m = cls(d["feature_names"])
        m.scaler_mean = np.array(d["scaler_mean"], dtype=np.float64)
        m.scaler_scale = np.array(d["scaler_scale"], dtype=np.float64)
        m.coef = np.array(d["coef"], dtype=np.float64)
        m.intercept = np.array(d["intercept"], dtype=np.float64)
        m.screen_size = d.get("screen_size")
        m.validation = d.get("validation", {})
        m.envelope = d.get("envelope", {})
        m.created = d.get("created")
        m.alpha = d.get("ridge_alpha", 1.0)
        return m

    @classmethod
    def load(cls, path: str) -> "CalibrationModel":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def generate_calibration_points(screen_w: int, screen_h: int,
                                grid_inset: float = 0.20,
                                edge_margin: float = 0.06) -> np.ndarray:
    """13 targets in pixels: inner 3x3 grid + 4 near-edge midpoints."""
    fracs = [grid_inset, 0.5, 1.0 - grid_inset]
    points = [(fx, fy) for fy in fracs for fx in fracs]           # 9
    points += [(0.5, edge_margin), (0.5, 1.0 - edge_margin),      # top, bottom
               (edge_margin, 0.5), (1.0 - edge_margin, 0.5)]      # left, right
    px = np.array([(fx * screen_w, fy * screen_h) for fx, fy in points],
                  dtype=np.float64)
    assert len(px) == 13
    return px


def generate_calibration_order(points_px: np.ndarray,
                               screen_w: int, screen_h: int) -> list[int]:
    """Center-out point sequence: dead-center first, edges last.

    Starting on an extreme edge point cold (the previous random order could
    land there first - e.g. 6% from the bottom of the screen) gives the
    participant no chance to get oriented before the hardest points. This
    orders by distance from screen center (ties broken by angle, for a
    smooth clockwise sweep within each distance ring) so the sequence warms
    up on easy central points before asking for the periphery.
    """
    cx, cy = screen_w / 2.0, screen_h / 2.0

    def key(i):
        dx, dy = points_px[i][0] - cx, points_px[i][1] - cy
        dist = round(float(np.hypot(dx, dy)), 1)
        angle = float(np.arctan2(dy, dx))
        return (dist, angle)

    return sorted(range(len(points_px)), key=key)


def holdout_split(n_points: int, holdout: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic choice of which calibration points are held out."""
    rng = np.random.default_rng(seed)
    val_idx = np.sort(rng.choice(n_points, size=holdout, replace=False))
    train_idx = np.array([i for i in range(n_points) if i not in set(val_idx)])
    return train_idx, val_idx


def fit_with_validation(samples_by_point: list[np.ndarray],
                        points_px: np.ndarray,
                        screen_size: tuple[int, int],
                        cfg: dict) -> CalibrationModel:
    """Fit + point-level holdout validation + refit on everything.

    samples_by_point[i] is an (n_i, n_features) array of valid frames
    collected while the participant looked at points_px[i].
    """
    cal_cfg = cfg["calibration"]
    n_points = len(samples_by_point)
    train_idx, val_idx = holdout_split(n_points, cal_cfg["holdout_points"],
                                       cal_cfg["holdout_seed"])

    def stack(indices):
        X = np.vstack([samples_by_point[i] for i in indices])
        Y = np.vstack([np.repeat(points_px[i][None, :],
                                 len(samples_by_point[i]), axis=0)
                       for i in indices])
        return X, Y

    X_tr, Y_tr = stack(train_idx)
    X_va, Y_va = stack(val_idx)

    probe = CalibrationModel().fit(X_tr, Y_tr, alpha=cal_cfg["ridge_alpha"])
    pred = probe.predict(X_va)
    errors = np.linalg.norm(pred - Y_va, axis=1)
    mean_err_px = float(errors.mean())
    r2 = r2_score(Y_va, pred, multioutput="raw_values")

    per_point = {}
    offset = 0
    for i in val_idx:
        n_i = len(samples_by_point[i])
        per_point[str(i)] = float(errors[offset:offset + n_i].mean())
        offset += n_i

    mean_err_deg = px_to_degrees(mean_err_px, screen_size[0], cfg)
    validation = {
        "holdout_point_indices": [int(i) for i in val_idx],
        "mean_error_px": mean_err_px,
        "mean_error_deg": mean_err_deg,
        "median_error_px": float(np.median(errors)),
        "r2_x": float(r2[0]),
        "r2_y": float(r2[1]),
        "per_holdout_point_error_px": per_point,
        "n_validation_samples": int(len(errors)),
        "max_validation_error_px": cal_cfg["max_validation_error_px"],
        "passes_threshold": bool(mean_err_px <= cal_cfg["max_validation_error_px"]),
        "degrees_assume_screen_width_cm": cfg["screen_width_cm"],
        "degrees_assume_viewing_distance_cm": cfg["viewing_distance_cm"],
    }

    # Final model uses ALL points; holdout numbers remain the error estimate.
    X_all, Y_all = stack(np.arange(n_points))
    final = CalibrationModel().fit(X_all, Y_all, alpha=cal_cfg["ridge_alpha"])
    final.screen_size = list(screen_size)
    final.validation = validation
    final.created = dt.datetime.now().isoformat(timespec="seconds")
    return final


def compute_envelope(bboxes: np.ndarray) -> dict:
    """Head-position envelope from (n, 3) rows of (cx, cy, scale)."""
    return {
        "cx_min": float(bboxes[:, 0].min()), "cx_max": float(bboxes[:, 0].max()),
        "cy_min": float(bboxes[:, 1].min()), "cy_max": float(bboxes[:, 1].max()),
        "scale_min": float(bboxes[:, 2].min()), "scale_max": float(bboxes[:, 2].max()),
        "scale_mean": float(bboxes[:, 2].mean()),
    }


# ---------------------------------------------------------------------------
# Interactive calibration (camera + fullscreen UI; not exercised by tests)
# ---------------------------------------------------------------------------

def run_calibration(cfg: dict, output_path: str, participant: str | None = None,
                    screen_size: tuple[int, int] | None = None) -> CalibrationModel:
    import cv2  # local import keeps module import light
    import tracker

    if screen_size is None:
        screen_size = tracker.get_screen_size()
    sw, sh = screen_size

    if not tracker.show_consent_screen(screen_size):
        raise tracker.ConsentDeclinedError(
            "Consent declined - calibration aborted, camera never opened.")

    cal_cfg = cfg["calibration"]
    points = generate_calibration_points(sw, sh, cal_cfg["grid_inset"],
                                         cal_cfg["edge_margin"])
    # Center-out display order (holdout point *selection* is separate and
    # still uses its own seeded RNG in fit_with_validation - unaffected).
    order = generate_calibration_order(points, sw, sh)

    win = "calibration"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    samples_by_point: list[np.ndarray] = [None] * len(points)
    all_bboxes = []

    with tracker.WebcamGazeTracker(cfg, consent=True) as cam:
        tracker.diagnose_and_exit_if_unusable(2.0, cam)

        for seq, idx in enumerate(order, start=1):
            px, py = points[idx]
            # settle phase: shrinking dot, no sampling yet
            t0 = time.monotonic()
            while time.monotonic() - t0 < cal_cfg["settle_seconds"]:
                frac = (time.monotonic() - t0) / cal_cfg["settle_seconds"]
                _draw_target(cv2, win, sw, sh, px, py, seq, len(points),
                             radius=int(22 - 12 * frac))
                cam.read()  # keep the landmarker's timeline moving
                if (cv2.waitKey(1) & 0xFF) == 27:
                    raise SystemExit("Calibration aborted by user (ESC).")

            # sampling phase
            rows = []
            t_start = time.monotonic()
            while (len(rows) < cal_cfg["samples_per_point"]
                   and time.monotonic() - t_start < cal_cfg["sample_timeout_seconds"]):
                _draw_target(cv2, win, sw, sh, px, py, seq, len(points), radius=10)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    raise SystemExit("Calibration aborted by user (ESC).")
                info = cam.read()
                if info["status"] != "ok" or info["extras"] is None:
                    continue  # discard blinks / no-face / low-light frames
                rows.append(info["extras"]["features"])
                all_bboxes.append(info["extras"]["bbox"])

            if len(rows) < max(5, cal_cfg["samples_per_point"] // 3):
                print(f"[calibrate] WARNING: point {idx} got only {len(rows)} "
                      f"valid samples (blinks / face loss). Consider redoing "
                      f"calibration in better conditions.")
            if not rows:
                cv2.destroyWindow(win)
                raise RuntimeError(
                    f"Calibration point {idx} collected zero valid samples - "
                    f"check lighting and camera framing, then retry.")
            samples_by_point[idx] = np.vstack(rows)

    cv2.destroyWindow(win)

    model = fit_with_validation(samples_by_point, points, (sw, sh), cfg)
    model.envelope = compute_envelope(np.array(all_bboxes, dtype=np.float64))
    if participant:
        model.validation["participant"] = participant
    model.save(output_path)

    v = model.validation
    print("\n=== Calibration report ===")
    print(f"Held-out points: {v['holdout_point_indices']}  "
          f"({v['n_validation_samples']} samples)")
    print(f"Mean holdout error : {v['mean_error_px']:.1f} px  "
          f"(~{v['mean_error_deg']:.2f} deg of visual angle, assuming "
          f"{v['degrees_assume_screen_width_cm']:.1f} cm screen width at "
          f"{v['degrees_assume_viewing_distance_cm']:.0f} cm)")
    print(f"R-squared          : x={v['r2_x']:.3f}  y={v['r2_y']:.3f}")
    print(f"Profile saved to   : {output_path}")
    if not v["passes_threshold"]:
        print(f"*** QUALITY GATE FAILED: error exceeds "
              f"{v['max_validation_error_px']} px. Sessions recorded with this "
              f"profile will be REFUSED a heatmap by analyze.py. Recalibrate "
              f"(better light, steadier head, closer to screen). ***")
    return model


def _draw_target(cv2, win, sw, sh, px, py, seq, total, radius):
    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    canvas[:] = (25, 25, 25)
    cv2.circle(canvas, (int(px), int(py)), radius + 6, (60, 60, 60), -1)
    cv2.circle(canvas, (int(px), int(py)), max(radius, 4), (0, 200, 255), -1)
    cv2.circle(canvas, (int(px), int(py)), 2, (0, 0, 0), -1)
    cv2.putText(canvas, f"Follow the dot with your eyes  ({seq}/{total})   ESC to abort",
                (30, sh - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1,
                cv2.LINE_AA)
    cv2.imshow(win, canvas)


def main():
    ap = argparse.ArgumentParser(description="Run 13-point gaze calibration.")
    ap.add_argument("--participant", default=None, help="Researcher-assigned code")
    ap.add_argument("--output", default="profiles/calibration.json")
    ap.add_argument("--config", default=None, help="JSON config overrides")
    ap.add_argument("--screen-size", default=None,
                    help="WxH override, e.g. 1920x1080 (else auto-detected)")
    args = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cfg = load_config(args.config)
    screen = None
    if args.screen_size:
        w, h = args.screen_size.lower().split("x")
        screen = (int(w), int(h))
    run_calibration(cfg, args.output, args.participant, screen)


if __name__ == "__main__":
    main()
