"""Recording session: show a stimulus image full-screen, log gaze per frame.

Privacy guarantees implemented here (spec: not optional):
  - The consent screen (tracker.show_consent_screen) runs BEFORE the camera
    is opened, and names exactly what is and is not captured.
  - Only derived NUMERIC data is persisted: gaze coordinates, head pose,
    blink/drift flags, timestamps. There is no cv2.imwrite / VideoWriter
    anywhere in this codebase - no frame ever touches disk.
  - Sessions are stored under sessions/<participant_id>/<timestamp>/ where
    the ID is a researcher-assigned code, never a name.
  - delete_session(participant_id) removes everything for one ID.

A small red dot in the top-right corner is the always-visible recording
indicator. ESC or Q ends the session.

Head drift: each frame's face-bbox center/scale is compared to the envelope
observed during calibration (stored in the profile). Excursions beyond the
configured tolerance that persist longer than `sustained_seconds` are flagged
in the CSV, warned on the console, and counted in the session summary -
because gaze estimates outside the calibration envelope are less trustworthy.
"""

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import time

import cv2
import numpy as np

import tracker
from calibrate import CalibrationModel
from config import load_config

CSV_COLUMNS = [
    "t", "gaze_x", "gaze_y", "valid", "blink", "no_face", "low_light",
    "drift", "offscreen", "ear_min", "yaw_deg", "pitch_deg", "roll_deg",
    "bbox_cx", "bbox_cy", "bbox_scale",
]


# ---------------------------------------------------------------------------
# Stimulus layout
# ---------------------------------------------------------------------------

def letterbox_layout(img_w: int, img_h: int, screen_w: int, screen_h: int) -> dict:
    """Fit the stimulus on screen preserving aspect ratio; return placement.

    The returned rect is what analyze.py uses to map screen-space gaze back
    into stimulus-image coordinates.
    """
    scale = min(screen_w / img_w, screen_h / img_h)
    disp_w, disp_h = int(round(img_w * scale)), int(round(img_h * scale))
    off_x = (screen_w - disp_w) // 2
    off_y = (screen_h - disp_h) // 2
    return {"x": off_x, "y": off_y, "w": disp_w, "h": disp_h, "scale": scale}


def _build_screen_canvas(stimulus_bgr, screen_w, screen_h, rect):
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    resized = cv2.resize(stimulus_bgr, (rect["w"], rect["h"]),
                         interpolation=cv2.INTER_AREA)
    canvas[rect["y"]:rect["y"] + rect["h"], rect["x"]:rect["x"] + rect["w"]] = resized
    return canvas


class DriftMonitor:
    """Flags sustained head movement outside the calibration envelope."""

    def __init__(self, envelope: dict, drift_cfg: dict):
        self.env = envelope
        self.cfg = drift_cfg
        self._outside_since = None
        self.episodes = 0
        self._in_episode = False

    def outside_envelope(self, cx: float, cy: float, scale: float) -> bool:
        tol_c = self.cfg["center_tolerance"]
        tol_s = self.cfg["scale_tolerance"] * self.env.get("scale_mean", scale)
        return (cx < self.env["cx_min"] - tol_c or cx > self.env["cx_max"] + tol_c
                or cy < self.env["cy_min"] - tol_c or cy > self.env["cy_max"] + tol_c
                or scale < self.env["scale_min"] - tol_s
                or scale > self.env["scale_max"] + tol_s)

    def update(self, cx: float, cy: float, scale: float, now: float) -> bool:
        """Returns True while a SUSTAINED drift episode is active."""
        if self.outside_envelope(cx, cy, scale):
            if self._outside_since is None:
                self._outside_since = now
            if now - self._outside_since >= self.cfg["sustained_seconds"]:
                if not self._in_episode:
                    self._in_episode = True
                    self.episodes += 1
                    print("[record] WARNING: head has moved outside the "
                          "calibration envelope - gaze accuracy is degraded "
                          "until the participant returns to their calibrated "
                          "position.")
                return True
        else:
            self._outside_since = None
            self._in_episode = False
        return False


# ---------------------------------------------------------------------------
# Off-screen gaze detection + pre-flight calibration-transfer check
#
# Why this exists: a calibration model that passed its own holdout
# validation can still fail to TRANSFER to the recording session (the
# participant re-seated, changed posture, glasses glare shifted). A linear
# model fed features outside its calibrated range can extrapolate wildly -
# e.g. predicting gaze hundreds of px above the screen for every frame.
# Previously those raw predictions were silently clipped to the screen
# edge, producing plausible-looking but meaningless data. Now:
#   1. run_preflight() checks transfer BEFORE any data is recorded, and
#      refuses to start the session if the model is clearly off.
#   2. Frames whose raw prediction is far off-screen are flagged
#      `offscreen` in gaze.csv and marked invalid, with a console warning
#      on sustained runs - the same honesty pattern as the drift monitor
#      and the calibration quality gate.
# ---------------------------------------------------------------------------

class PreflightError(RuntimeError):
    """The pre-flight calibration-transfer check failed or was aborted."""


def offscreen_amount(raw_x: float, raw_y: float,
                     screen_w: int, screen_h: int) -> float:
    """Distance in px of a raw gaze prediction from the screen rectangle.

    0.0 if the prediction is on-screen. Pure math - unit tested.
    """
    dx = max(-raw_x, raw_x - (screen_w - 1), 0.0)
    dy = max(-raw_y, raw_y - (screen_h - 1), 0.0)
    return float(np.hypot(dx, dy))


def preflight_verdict(raw_points: list, target_xy: tuple,
                      screen_size: tuple, preflight_cfg: dict,
                      offscreen_tolerance_px: float) -> dict:
    """Pure decision logic for the transfer check. Unit tested.

    raw_points: (x, y) UNCLIPPED model predictions sampled while the
    participant looked at target_xy.
    """
    n = len(raw_points)
    if n < preflight_cfg["min_valid_samples"]:
        return {"ok": False, "n": n, "median_x": None, "median_y": None,
                "center_error_px": None, "offscreen_frac": None,
                "reason": (f"only {n} valid samples "
                           f"(need {preflight_cfg['min_valid_samples']}) - "
                           f"face not tracked steadily enough to judge")}
    pts = np.asarray(raw_points, dtype=float)
    med_x, med_y = (float(v) for v in np.median(pts, axis=0))
    err = float(np.hypot(med_x - target_xy[0], med_y - target_xy[1]))
    off_frac = float(np.mean([
        offscreen_amount(x, y, screen_size[0], screen_size[1])
        > offscreen_tolerance_px for x, y in pts]))
    ok = err <= preflight_cfg["max_center_error_px"]
    reason = "ok" if ok else (
        f"median prediction ({med_x:.0f}, {med_y:.0f}) is {err:.0f}px from "
        f"the center target {tuple(int(v) for v in target_xy)} - the "
        f"calibration is not transferring to the current seating position")
    return {"ok": ok, "n": n, "median_x": med_x, "median_y": med_y,
            "center_error_px": err, "offscreen_frac": off_frac,
            "reason": reason}


class OffscreenMonitor:
    """Counts SUSTAINED runs of off-screen predictions; warns once per run."""

    def __init__(self, sustained_seconds: float):
        self.sustained = sustained_seconds
        self._since = None
        self._in_episode = False
        self.episodes = 0

    def update(self, offscreen: bool, now: float) -> None:
        if offscreen:
            if self._since is None:
                self._since = now
            if now - self._since >= self.sustained and not self._in_episode:
                self._in_episode = True
                self.episodes += 1
                print("[record] WARNING: the model is predicting gaze "
                      "OFF-SCREEN - the participant is likely seated "
                      "differently than during calibration (or looking "
                      "away). These frames are being marked invalid.")
        else:
            self._since = None
            self._in_episode = False


def run_preflight(cam, model, screen_size: tuple, cfg: dict, win: str) -> dict:
    """Show a center dot, sample raw predictions, verify transfer.

    Returns the verdict dict on PASS; raises PreflightError on FAIL/abort.
    NOTE: needs a live camera - the decision math it feeds is unit tested,
    this UI wrapper is not.
    """
    sw, sh = screen_size
    target = (sw / 2.0, sh / 2.0)
    pf = cfg["preflight"]

    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    canvas[:] = (25, 25, 25)
    cv2.putText(canvas, "Calibration transfer check - look at the dot",
                (int(sw * 0.28), int(sh * 0.30)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.circle(canvas, (int(target[0]), int(target[1])), 14, (60, 60, 60), -1)
    cv2.circle(canvas, (int(target[0]), int(target[1])), 9, (80, 190, 255), -1)

    phase_start = time.monotonic()
    raw_points = []
    while True:
        now = time.monotonic()
        elapsed = now - phase_start
        if elapsed >= pf["settle_seconds"] + pf["sample_seconds"]:
            break
        cv2.imshow(win, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            raise PreflightError("Pre-flight aborted by user (ESC).")
        info = cam.read()
        if info["status"] == "camera_error":
            raise PreflightError("Camera stopped delivering frames during "
                                 "pre-flight.")
        extras = info["extras"]
        if extras is None or info["status"] in ("blink", "low_light"):
            continue
        if elapsed < pf["settle_seconds"]:
            continue  # let the eyes land on the dot first
        raw = model.predict(extras["features"])[0]
        raw_points.append((float(raw[0]), float(raw[1])))

    verdict = preflight_verdict(raw_points, target, screen_size, pf,
                                cfg["offscreen_tolerance_px"])
    if verdict["ok"]:
        print(f"[record] pre-flight PASS: median prediction "
              f"{verdict['center_error_px']:.0f}px from center target "
              f"(n={verdict['n']}, "
              f"{verdict['offscreen_frac'] * 100:.0f}% off-screen).")
        return verdict
    print("\n*** PRE-FLIGHT FAILED: " + verdict["reason"] + " ***")
    print("*** No session data was recorded. Fix: recalibrate and record "
          "BACK-TO-BACK - same chair position, same distance, do not stand "
          "up in between. If it keeps failing, remove glasses or improve "
          "lighting and recalibrate. (--skip-preflight bypasses this check "
          "at your own risk.) ***\n")
    raise PreflightError(verdict["reason"])


# ---------------------------------------------------------------------------
# Session recording
# ---------------------------------------------------------------------------

def run_session(cfg: dict, participant: str, profile_path: str,
                stimulus_path: str, duration: float | None = None,
                screen_size: tuple[int, int] | None = None,
                skip_preflight: bool = False) -> str:
    model = CalibrationModel.load(profile_path)
    if not model.validation.get("passes_threshold", True):
        print("[record] NOTE: this calibration profile FAILED its quality "
              "gate. Recording will proceed, but analyze.py will refuse to "
              "export a heatmap from this session.")

    stimulus = cv2.imread(stimulus_path)
    if stimulus is None:
        raise FileNotFoundError(f"Could not read stimulus image: {stimulus_path}")
    img_h, img_w = stimulus.shape[:2]

    if screen_size is None:
        screen_size = tracker.get_screen_size()
    sw, sh = screen_size
    if model.screen_size and tuple(model.screen_size) != (sw, sh):
        print(f"[record] WARNING: profile was calibrated at "
              f"{model.screen_size[0]}x{model.screen_size[1]} but the current "
              f"screen is {sw}x{sh}. Recalibrate on this screen for valid data.")

    # Consent BEFORE any camera access.
    if not tracker.show_consent_screen(screen_size):
        raise tracker.ConsentDeclinedError(
            "Consent declined - session aborted, camera never opened.")

    rect = letterbox_layout(img_w, img_h, sw, sh)
    canvas = _build_screen_canvas(stimulus, sw, sh, rect)

    drift = DriftMonitor(model.envelope, cfg["drift"]) if model.envelope else None
    offmon = OffscreenMonitor(cfg["drift"]["sustained_seconds"])
    offscreen_tol = cfg["offscreen_tolerance_px"]

    win = "stimulus"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    counts = {"total": 0, "valid": 0, "blink": 0, "no_face": 0,
              "low_light": 0, "drift": 0, "offscreen": 0}
    ended_reason = "user"

    with tracker.WebcamGazeTracker(cfg, consent=True) as cam:
        tracker.diagnose_and_exit_if_unusable(2.0, cam)

        # Calibration-transfer check BEFORE any session data exists on disk.
        preflight = None
        if skip_preflight:
            print("[record] pre-flight SKIPPED (--skip-preflight). If the "
                  "calibration does not transfer, this session's data will "
                  "be flagged off-screen/invalid rather than caught up front.")
        else:
            try:
                preflight = run_preflight(cam, model, (sw, sh), cfg, win)
            except PreflightError:
                cv2.destroyWindow(win)
                raise

        # Pre-flight passed (or skipped): NOW create the session on disk.
        session_start_wall = dt.datetime.now()
        session_dir = os.path.join(
            cfg["sessions_dir"], participant,
            session_start_wall.strftime("%Y-%m-%d_%H%M%S"))
        os.makedirs(session_dir, exist_ok=True)
        csv_path = os.path.join(session_dir, "gaze.csv")
        meta_path = os.path.join(session_dir, "session.json")

        t0 = time.monotonic()
        fh = open(csv_path, "w", newline="", encoding="utf-8")
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)

        while True:
            now = time.monotonic()
            t = now - t0
            if duration is not None and t >= duration:
                ended_reason = "duration"
                break

            frame = canvas.copy()
            cv2.circle(frame, (sw - 30, 30), 9, (0, 0, 255), -1)  # REC indicator
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                ended_reason = "user"
                break

            info = cam.read()
            counts["total"] += 1
            status = info["status"]
            extras = info["extras"]

            if status == "camera_error":
                ended_reason = "camera_error"
                print("[record] Camera stopped delivering frames - ending session.")
                break

            if info["no_face_for"] is not None and \
                    info["no_face_for"] > cfg["no_face_timeout_seconds"]:
                print(f"[record] WARNING: no face detected for "
                      f"{info['no_face_for']:.1f}s - check framing/obstruction.")

            if extras is None:
                counts[status] = counts.get(status, 0) + 1
                writer.writerow([f"{t:.4f}", "", "", 0, 0,
                                 1 if status == "no_face" else 0,
                                 1 if status == "low_light" else 0,
                                 0, 0, "", "", "", "", "", "", ""])
                continue

            blink = 1 if status == "blink" else 0
            low_light = 1 if status == "low_light" else 0
            if blink:
                counts["blink"] += 1
            if low_light:
                counts["low_light"] += 1

            gaze = model.predict(extras["features"])[0]
            raw_x, raw_y = float(gaze[0]), float(gaze[1])
            # Clipped values are what downstream plotting uses; the
            # offscreen flag preserves the honesty the clip used to hide.
            gx = float(np.clip(raw_x, 0, sw - 1))
            gy = float(np.clip(raw_y, 0, sh - 1))
            offscreen = 1 if offscreen_amount(raw_x, raw_y, sw, sh) \
                > offscreen_tol else 0
            offmon.update(bool(offscreen), now)
            if offscreen:
                counts["offscreen"] += 1

            cx, cy, scale = extras["bbox"]
            drifting = drift.update(cx, cy, scale, now) if drift else False
            if drifting:
                counts["drift"] += 1

            valid = 1 if (not blink and not low_light and not offscreen) else 0
            if valid:
                counts["valid"] += 1
            yaw, pitch, roll = extras["pose"]
            writer.writerow([
                f"{t:.4f}", f"{gx:.1f}", f"{gy:.1f}", valid, blink, 0,
                low_light, 1 if drifting else 0, offscreen,
                f"{min(extras['ear']):.3f}",
                f"{yaw:.2f}", f"{pitch:.2f}", f"{roll:.2f}",
                f"{cx:.4f}", f"{cy:.4f}", f"{scale:.4f}",
            ])

        fh.close()

    cv2.destroyWindow(win)
    session_duration = time.monotonic() - t0

    meta = {
        "participant": participant,
        "started": session_start_wall.isoformat(timespec="seconds"),
        "duration_s": session_duration,
        "ended_reason": ended_reason,
        "screen_size": [sw, sh],
        "stimulus": {
            "path": os.path.abspath(stimulus_path),
            "filename": os.path.basename(stimulus_path),
            "width": img_w, "height": img_h,
        },
        "display_rect": rect,
        "frame_counts": counts,
        "drift_episodes": drift.episodes if drift else 0,
        "offscreen_episodes": offmon.episodes,
        "preflight": preflight if preflight is not None else "skipped",
        "calibration_profile_path": os.path.abspath(profile_path),
        "calibration_profile": model.to_dict(),
        "config": cfg,
        "data_note": ("Only derived numeric gaze/pose data is stored. "
                      "No video or image frames were written to disk."),
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    _print_summary(counts, drift, offmon, session_duration, session_dir)
    return session_dir


def _print_summary(counts, drift, offmon, duration, session_dir):
    total = max(counts["total"], 1)
    print("\n=== Session summary ===")
    print(f"Duration       : {duration:.1f}s   frames: {counts['total']}")
    print(f"Valid gaze     : {counts['valid']} ({100 * counts['valid'] / total:.0f}%)")
    print(f"Blinks         : {counts['blink']}   no-face: {counts.get('no_face', 0)}"
          f"   low-light: {counts['low_light']}")
    print(f"Off-screen     : {counts.get('offscreen', 0)} frames flagged "
          f"(raw prediction outside the screen)")
    if drift:
        print(f"Drift episodes : {drift.episodes} "
              f"(frames outside calibration envelope: {counts['drift']})")
    print(f"Saved to       : {session_dir}")
    if counts["valid"] / total < 0.5:
        dominant = max(("blink", "no_face", "low_light", "offscreen"),
                       key=lambda k: counts.get(k, 0))
        cause = {"blink": "frequent blinking / eye closure",
                 "no_face": "the face repeatedly not being detected",
                 "low_light": "poor lighting",
                 "offscreen": "the model predicting gaze off-screen "
                              "(recalibrate and record back-to-back in the "
                              "same seat, or the participant looked away)"
                 }[dominant]
        print(f"*** WARNING: under 50% of frames were valid, mostly due to "
              f"{cause}. Treat this session's outputs with caution. ***")


# ---------------------------------------------------------------------------
# Deletion (privacy requirement)
# ---------------------------------------------------------------------------

def delete_session(participant: str, sessions_dir: str = "sessions") -> bool:
    """Remove ALL stored data for one participant ID. Returns True if removed."""
    target = os.path.join(sessions_dir, participant)
    if not os.path.isdir(target):
        print(f"[delete] Nothing stored for participant '{participant}' "
              f"under {sessions_dir}/.")
        return False
    shutil.rmtree(target)
    print(f"[delete] Removed all data for participant '{participant}' "
          f"({target}).")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Record a gaze session over a stimulus image, or delete "
                    "a participant's data.")
    sub = ap.add_subparsers(dest="cmd")

    rec = sub.add_parser("run", help="Record a session (default)")
    rec.add_argument("--participant", required=True,
                     help="Researcher-assigned code, e.g. P01 (never a name)")
    rec.add_argument("--profile", required=True,
                     help="Calibration profile JSON from calibrate.py")
    rec.add_argument("--stimulus", required=True, help="Stimulus image (PNG/JPG)")
    rec.add_argument("--duration", type=float, default=None,
                     help="Auto-stop after this many seconds (else ESC/Q)")
    rec.add_argument("--config", default=None)
    rec.add_argument("--screen-size", default=None, help="WxH override")
    rec.add_argument("--skip-preflight", action="store_true",
                     help="Skip the calibration-transfer check (not "
                          "recommended; off-screen frames are still flagged)")

    dele = sub.add_parser("delete", help="Delete ALL data for one participant")
    dele.add_argument("--participant", required=True)
    dele.add_argument("--sessions-dir", default="sessions")
    dele.add_argument("--yes", action="store_true", help="Skip confirmation")

    args = ap.parse_args()
    if args.cmd == "delete":
        if not args.yes:
            answer = input(f"Delete ALL sessions for '{args.participant}'? "
                           f"This cannot be undone. [y/N] ")
            if answer.strip().lower() != "y":
                print("Aborted.")
                return
        delete_session(args.participant, args.sessions_dir)
        return

    if args.cmd != "run":
        ap.print_help()
        return

    cfg = load_config(args.config)
    screen = None
    if args.screen_size:
        w, h = args.screen_size.lower().split("x")
        screen = (int(w), int(h))
    try:
        run_session(cfg, args.participant, args.profile, args.stimulus,
                   args.duration, screen, skip_preflight=args.skip_preflight)
    except PreflightError:
        # Message already printed inside run_preflight(); no data was
        # written. A raw traceback here would bury that clean message.
        raise SystemExit(1)
    except tracker.ConsentDeclinedError as exc:
        print(f"[record] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
