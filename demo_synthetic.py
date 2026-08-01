"""End-to-end pipeline verification with NO camera.

Fabricates realistic sessions in the exact schema record.py writes, then runs
the full analyze.py pipeline against them:

  1. a good session  -> heatmap + scan path + AOI report produced
  2. a session with a FAILED calibration gate -> heatmap REFUSED,
     scan path + AOI still produced
  3. two good sessions -> aggregate heatmap + mean/std AOI table

Run:  python demo_synthetic.py            (outputs under demo_output/)

This exists so the analysis pipeline can be verified on any machine,
including ones with no webcam. It does NOT verify the camera/mediapipe path.
"""

import json
import os
import shutil

import cv2
import numpy as np

from analyze import aggregate_sessions, analyze_session
from calibrate import fit_with_validation, generate_calibration_points
from config import load_config, px_to_degrees
from features import FEATURE_NAMES
from record import CSV_COLUMNS, letterbox_layout

SCREEN = (1920, 1080)
IMG_W, IMG_H = 1200, 800
FPS = 30.0

AOIS = [
    {"name": "nav", "x": 0, "y": 0, "w": 400, "h": 200},
    {"name": "hero", "x": 450, "y": 250, "w": 500, "h": 400},
    {"name": "footer", "x": 0, "y": 700, "w": 1200, "h": 100},
    {"name": "sidebar_never_viewed", "x": 1000, "y": 0, "w": 200, "h": 200},
]


def make_stimulus(path):
    img = np.full((IMG_H, IMG_W, 3), 245, dtype=np.uint8)
    for aoi, color in zip(AOIS, [(200, 170, 120), (150, 200, 150),
                                 (170, 170, 220), (220, 200, 160)]):
        x, y, w, h = aoi["x"], aoi["y"], aoi["w"], aoi["h"]
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), color, -1)
        cv2.putText(img, aoi["name"], (x + 10, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.imwrite(path, img)


def make_profile(cfg, error_px):
    """Real fit on synthetic data, then overwrite the error numbers to the
    scenario we want to exercise (good vs. gate-failing)."""
    rng = np.random.default_rng(0)
    points = generate_calibration_points(*SCREEN)
    A = rng.normal(size=(2, len(FEATURE_NAMES)))
    samples = [p @ A + rng.normal(scale=0.5, size=(30, len(FEATURE_NAMES)))
               for p in points]
    model = fit_with_validation(samples, points, SCREEN, cfg)
    model.validation["mean_error_px"] = float(error_px)
    model.validation["mean_error_deg"] = px_to_degrees(error_px, SCREEN[0], cfg)
    model.validation["passes_threshold"] = bool(
        error_px <= cfg["calibration"]["max_validation_error_px"])
    return model


def img_to_screen(ix, iy, rect):
    return (rect["x"] + ix * rect["w"] / IMG_W,
            rect["y"] + iy * rect["h"] / IMG_H)


def write_session(base_dir, participant, stimulus_path, profile, cfg, seed):
    rng = np.random.default_rng(seed)
    rect = letterbox_layout(IMG_W, IMG_H, *SCREEN)
    session_dir = os.path.join(base_dir, participant, "2026-08-01_120000")
    os.makedirs(session_dir, exist_ok=True)

    # gaze pattern: nav -> hero -> footer, with jitter and a few blinks
    dwells = [((200, 100), 1.2), ((700, 450), 2.0), ((600, 750), 1.0)]
    rows, t = [], 0.0
    for (ix, iy), dur in dwells:
        for k in range(int(dur * FPS)):
            blink = 1 if rng.random() < 0.03 else 0
            gx, gy = img_to_screen(ix + rng.uniform(-15, 15),
                                   iy + rng.uniform(-15, 15), rect)
            rows.append([f"{t:.4f}", f"{gx:.1f}", f"{gy:.1f}",
                         0 if blink else 1, blink, 0, 0, 0, 0, "0.250",
                         "1.00", "-2.00", "0.50", "0.5000", "0.5000", "0.3500"])
            t += 1.0 / FPS
        t += 3.0 / FPS  # brief saccade hole between dwells

    with open(os.path.join(session_dir, "gaze.csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(CSV_COLUMNS) + "\n")
        fh.writelines(",".join(map(str, r)) + "\n" for r in rows)

    meta = {
        "participant": participant,
        "started": "2026-08-01T12:00:00",
        "duration_s": t,
        "ended_reason": "duration",
        "screen_size": list(SCREEN),
        "stimulus": {"path": os.path.abspath(stimulus_path),
                     "filename": os.path.basename(stimulus_path),
                     "width": IMG_W, "height": IMG_H},
        "display_rect": rect,
        "frame_counts": {"total": len(rows)},
        "drift_episodes": 0,
        "calibration_profile_path": "(synthetic)",
        "calibration_profile": profile.to_dict(),
        "config": cfg,
        "data_note": "Synthetic demo session - no camera was used.",
    }
    with open(os.path.join(session_dir, "session.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return session_dir


def main():
    out = "demo_output"
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    cfg = load_config()
    stimulus = os.path.join(out, "stimulus.png")
    make_stimulus(stimulus)
    aoi_path = os.path.join(out, "aois.json")
    with open(aoi_path, "w", encoding="utf-8") as fh:
        json.dump(AOIS, fh, indent=2)

    good = make_profile(cfg, error_px=95.0)
    bad = make_profile(cfg, error_px=250.0)

    print("\n--- 1. good session: everything should export ---")
    s1 = write_session(os.path.join(out, "sessions"), "P01", stimulus, good, cfg, 1)
    r1 = analyze_session(s1, cfg, aoi_path)
    assert r1["heatmap"] and os.path.isfile(r1["heatmap"])
    assert os.path.isfile(r1["scanpath"])
    assert os.path.isfile(r1["aoi_report"])
    assert r1["n_fixations"] >= 3

    print("\n--- 2. gate-failing session: heatmap must be REFUSED ---")
    s2 = write_session(os.path.join(out, "sessions"), "P02", stimulus, bad, cfg, 2)
    r2 = analyze_session(s2, cfg, aoi_path)
    assert r2["heatmap"] is None, "heatmap should have been refused"
    assert os.path.isfile(r2["scanpath"])

    print("\n--- 3. aggregation over two good sessions ---")
    s3 = write_session(os.path.join(out, "sessions"), "P03", stimulus, good, cfg, 3)
    agg = aggregate_sessions([s1, s3, s2], cfg, os.path.join(out, "aggregate"),
                             aoi_path)
    assert len(agg["included"]) == 2 and len(agg["excluded"]) == 1
    assert os.path.isfile(agg["heatmap"])
    assert os.path.isfile(agg["aoi_report"])

    print("\nALL DEMO CHECKS PASSED. Outputs in demo_output/")


if __name__ == "__main__":
    main()
