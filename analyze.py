"""Analysis: fixations, heatmap, scan path, AOI report, aggregation.

Coordinate spaces
-----------------
Gaze is logged in SCREEN pixels. Fixation detection (I-DT) runs in screen
space so the dispersion threshold is in the same units as the calibration
error. Fixation centroids are then mapped into STIMULUS IMAGE pixels (via
the letterbox rect stored in session.json) for the heatmap, scan path, and
AOIs - AOIs are defined in stimulus-image coordinates.

Honest-scope gate
-----------------
This is a REGION-LEVEL tool. Every rendered output carries the measured
calibration error (px and degrees). If the session's calibration validation
error exceeds `max_validation_error_px`, heatmap export is REFUSED - the
data is not precise enough for a spatial density map to be honest.

The pure-math parts (detect_fixations, aoi_report, splat_fixations) have no
camera or file dependencies and are unit-tested on synthetic data.
"""

import argparse
import glob
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")  # render without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_config, px_to_degrees


class CalibrationTooPoorError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Session loading
# ---------------------------------------------------------------------------

def load_session(session_dir: str) -> tuple[pd.DataFrame, dict]:
    meta_path = os.path.join(session_dir, "session.json")
    csv_path = os.path.join(session_dir, "gaze.csv")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    df = pd.read_csv(csv_path)
    return df, meta


def valid_gaze(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fixation detection: valid flag set, coordinates present."""
    out = df[(df["valid"] == 1)].dropna(subset=["gaze_x", "gaze_y"]).copy()
    return out.reset_index(drop=True)


def screen_to_image(x: np.ndarray, y: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Map screen-pixel gaze to stimulus-image pixels using the letterbox rect."""
    rect = meta["display_rect"]
    stim = meta["stimulus"]
    ix = (np.asarray(x, dtype=float) - rect["x"]) * (stim["width"] / rect["w"])
    iy = (np.asarray(y, dtype=float) - rect["y"]) * (stim["height"] / rect["h"])
    return ix, iy


# ---------------------------------------------------------------------------
# Fixation detection: I-DT (pure math, unit-tested)
# ---------------------------------------------------------------------------

def detect_fixations(t: np.ndarray, x: np.ndarray, y: np.ndarray,
                     dispersion_px: float = 120.0,
                     min_duration_ms: float = 120.0,
                     max_gap_ms: float = 150.0) -> pd.DataFrame:
    """Dispersion-threshold (I-DT) fixation detection.

    A fixation is a run of consecutive samples whose dispersion
    (max(x)-min(x)) + (max(y)-min(y)) stays within `dispersion_px` for at
    least `min_duration_ms`. Data gaps longer than `max_gap_ms` (dropped
    blinks / lost face) break any fixation in progress.

    Defaults are tuned for webcam noise (120 px, 120 ms), configurable.

    Returns a DataFrame with columns:
      start, end, duration (seconds), cx, cy (centroid), n_samples
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert len(t) == len(x) == len(y)

    min_dur = min_duration_ms / 1000.0
    max_gap = max_gap_ms / 1000.0
    fixations = []

    # split into contiguous segments at large time gaps
    segment_starts = [0]
    for k in range(1, len(t)):
        if t[k] - t[k - 1] > max_gap:
            segment_starts.append(k)
    segment_starts.append(len(t))

    def dispersion(lo, hi):  # inclusive lo, exclusive hi
        return ((x[lo:hi].max() - x[lo:hi].min())
                + (y[lo:hi].max() - y[lo:hi].min()))

    for s in range(len(segment_starts) - 1):
        lo_seg, hi_seg = segment_starts[s], segment_starts[s + 1]
        i = lo_seg
        while i < hi_seg:
            # grow a window to at least min_duration
            j = i + 1
            while j < hi_seg and t[j - 1] - t[i] < min_dur:
                j += 1
            if t[j - 1] - t[i] < min_dur:
                break  # not enough time left in this segment
            if dispersion(i, j) > dispersion_px:
                i += 1
                continue
            # window qualifies: extend while dispersion holds
            while j < hi_seg and dispersion(i, j + 1) <= dispersion_px:
                j += 1
            fixations.append({
                "start": t[i],
                "end": t[j - 1],
                "duration": t[j - 1] - t[i],
                "cx": float(x[i:j].mean()),
                "cy": float(y[i:j].mean()),
                "n_samples": int(j - i),
            })
            i = j

    return pd.DataFrame(fixations,
                        columns=["start", "end", "duration", "cx", "cy",
                                 "n_samples"])


def fixations_for_session(df: pd.DataFrame, meta: dict, cfg: dict) -> pd.DataFrame:
    """Run I-DT in screen space, then add image-space centroid columns."""
    v = valid_gaze(df)
    fx_cfg = cfg["fixation"]
    fixations = detect_fixations(
        v["t"].to_numpy(), v["gaze_x"].to_numpy(), v["gaze_y"].to_numpy(),
        dispersion_px=fx_cfg["dispersion_px"],
        min_duration_ms=fx_cfg["min_duration_ms"],
        max_gap_ms=fx_cfg["max_gap_ms"],
    )
    if len(fixations):
        ix, iy = screen_to_image(fixations["cx"].to_numpy(),
                                 fixations["cy"].to_numpy(), meta)
        fixations["img_x"] = ix
        fixations["img_y"] = iy
    else:
        fixations["img_x"] = []
        fixations["img_y"] = []
    return fixations


# ---------------------------------------------------------------------------
# Error / quality gate
# ---------------------------------------------------------------------------

def calibration_error(meta: dict) -> tuple[float, float, float]:
    """(error_px, error_deg, threshold_px) from the embedded profile."""
    val = meta["calibration_profile"]["validation"]
    return (float(val["mean_error_px"]), float(val["mean_error_deg"]),
            float(val["max_validation_error_px"]))


def require_heatmap_quality(meta: dict, max_error_px: float | None = None):
    err_px, err_deg, stored_threshold = calibration_error(meta)
    threshold = max_error_px if max_error_px is not None else stored_threshold
    if err_px > threshold:
        raise CalibrationTooPoorError(
            f"REFUSING to export a heatmap: calibration validation error is "
            f"{err_px:.0f} px (~{err_deg:.1f} deg), above the configured "
            f"threshold of {threshold:.0f} px. A spatial density map at this "
            f"accuracy would be misleading. Recalibrate and re-record, or "
            f"raise the threshold only if a coarser map is genuinely "
            f"acceptable for your question.")


def _error_caption(meta: dict) -> str:
    err_px, err_deg, _ = calibration_error(meta)
    val = meta["calibration_profile"]["validation"]
    return (f"Gaze error: +/-{err_px:.0f} px (~{err_deg:.1f} deg) | assumes "
            f"{val['degrees_assume_screen_width_cm']:.1f} cm screen at "
            f"{val['degrees_assume_viewing_distance_cm']:.0f} cm | "
            f"region-level accuracy only")


# ---------------------------------------------------------------------------
# Heatmap (gaussian density of fixations weighted by duration)
# ---------------------------------------------------------------------------

def splat_fixations(fixations: pd.DataFrame, img_w: int, img_h: int) -> np.ndarray:
    """Duration-weighted impulse map of fixation centroids (pre-blur).

    Summing gaussians of equal sigma is equivalent to splatting the weights
    and blurring once - cheaper and exactly as correct.
    """
    canvas = np.zeros((img_h, img_w), dtype=np.float64)
    for _, f in fixations.iterrows():
        px, py = int(round(f["img_x"])), int(round(f["img_y"]))
        if 0 <= px < img_w and 0 <= py < img_h:
            canvas[py, px] += float(f["duration"])
    return canvas


def render_heatmap(stimulus_bgr: np.ndarray, heat: np.ndarray, sigma: float,
                   alpha: float, caption: str, out_path: str):
    blurred = cv2.GaussianBlur(heat, (0, 0), sigmaX=sigma, sigmaY=sigma)
    peak = blurred.max()
    norm = blurred / peak if peak > 0 else blurred
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha_map = (norm * alpha)[..., None]
    out = (stimulus_bgr.astype(np.float64) * (1 - alpha_map)
           + colored.astype(np.float64) * alpha_map).astype(np.uint8)

    # caption with a dark box for legibility
    (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    h = out.shape[0]
    cv2.rectangle(out, (8, h - th - 22), (16 + tw, h - 8), (0, 0, 0), -1)
    cv2.putText(out, caption, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, out)


def heatmap_sigma(meta: dict, cfg: dict) -> float:
    """Blur bandwidth: configured value, else the measured calibration error
    (never below 60 px) - so the smoothing honestly reflects uncertainty."""
    configured = cfg["heatmap"]["sigma_px"]
    if configured:
        return float(configured)
    err_px, _, _ = calibration_error(meta)
    return float(max(60.0, err_px))


# ---------------------------------------------------------------------------
# Scan path
# ---------------------------------------------------------------------------

def render_scanpath(stimulus_bgr: np.ndarray, fixations: pd.DataFrame,
                    caption: str, out_path: str):
    rgb = cv2.cvtColor(stimulus_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(rgb.shape[1] / 100, rgb.shape[0] / 100),
                           dpi=100)
    ax.imshow(rgb)
    if len(fixations):
        xs = fixations["img_x"].to_numpy()
        ys = fixations["img_y"].to_numpy()
        sizes = 300 + 2500 * (fixations["duration"].to_numpy()
                              / max(fixations["duration"].max(), 1e-9))
        ax.plot(xs, ys, "-", color="white", linewidth=1.5, alpha=0.8, zorder=1)
        ax.scatter(xs, ys, s=sizes, facecolors="tab:orange", alpha=0.55,
                   edgecolors="white", linewidths=1.5, zorder=2)
        for i, (px, py) in enumerate(zip(xs, ys), start=1):
            ax.annotate(str(i), (px, py), color="black", ha="center",
                        va="center", fontsize=9, weight="bold", zorder=3)
    ax.set_title(caption, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# AOI report (pure math, unit-tested)
# ---------------------------------------------------------------------------

def load_aois(path: str) -> list[dict]:
    """AOI config: JSON list of {"name", "x", "y", "w", "h"} in stimulus-image px."""
    with open(path, "r", encoding="utf-8") as fh:
        aois = json.load(fh)
    for a in aois:
        for key in ("name", "x", "y", "w", "h"):
            if key not in a:
                raise ValueError(f"AOI entry missing '{key}': {a}")
    return aois


def _in_aoi(px: float, py: float, aoi: dict) -> bool:
    return (aoi["x"] <= px < aoi["x"] + aoi["w"]
            and aoi["y"] <= py < aoi["y"] + aoi["h"])


def aoi_report(fixations: pd.DataFrame, aois: list[dict],
               session_duration: float) -> pd.DataFrame:
    """Per-AOI metrics from an image-space fixation list.

    Columns: aoi, time_to_first_fixation_s (NaN if never fixated),
    total_dwell_s, fixation_count, revisit_count, pct_of_session.
    A "visit" is a maximal run of consecutive fixations inside the AOI;
    revisit_count = visits - 1 (0 if never or only once visited).
    """
    rows = []
    fx = fixations.sort_values("start").reset_index(drop=True)
    for aoi in aois:
        inside = [
            _in_aoi(f["img_x"], f["img_y"], aoi) for _, f in fx.iterrows()
        ] if len(fx) else []
        dwell = float(fx.loc[inside, "duration"].sum()) if len(fx) else 0.0
        count = int(sum(inside))
        ttff = float(fx.loc[inside, "start"].iloc[0]) if count else float("nan")
        visits = 0
        prev = False
        for flag in inside:
            if flag and not prev:
                visits += 1
            prev = flag
        rows.append({
            "aoi": aoi["name"],
            "time_to_first_fixation_s": ttff,
            "total_dwell_s": dwell,
            "fixation_count": count,
            "revisit_count": max(visits - 1, 0),
            "pct_of_session": (100.0 * dwell / session_duration
                               if session_duration > 0 else float("nan")),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Single-session analysis
# ---------------------------------------------------------------------------

def analyze_session(session_dir: str, cfg: dict, aoi_path: str | None = None,
                    max_error_px: float | None = None,
                    skip_heatmap_gate: bool = False) -> dict:
    df, meta = load_session(session_dir)
    out_dir = os.path.join(session_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    # Sessions recorded before the offscreen column existed simply skip this.
    if "offscreen" in df.columns and len(df):
        off_frac = float(pd.to_numeric(df["offscreen"],
                                       errors="coerce").fillna(0).mean())
        if off_frac > cfg.get("offscreen_warn_fraction", 0.25):
            print(f"[analyze] *** WARNING: {off_frac:.0%} of frames in "
                  f"{session_dir} were flagged OFF-SCREEN (raw prediction "
                  f"outside the screen). The calibration likely did not "
                  f"transfer to this session - treat all outputs with "
                  f"suspicion and re-record back-to-back with a fresh "
                  f"calibration. ***")

    stimulus = cv2.imread(meta["stimulus"]["path"])
    if stimulus is None:
        raise FileNotFoundError(
            f"Stimulus image not found at recorded path "
            f"{meta['stimulus']['path']}. Re-run with --stimulus to point at "
            f"its new location.")

    fixations = fixations_for_session(df, meta, cfg)
    fixations.to_csv(os.path.join(out_dir, "fixations.csv"), index=False)
    caption = _error_caption(meta)
    results = {"session": session_dir, "n_fixations": len(fixations)}

    # Heatmap - gated on calibration quality (the honest-scope requirement).
    try:
        if not skip_heatmap_gate:
            require_heatmap_quality(meta, max_error_px)
        heat = splat_fixations(fixations, meta["stimulus"]["width"],
                               meta["stimulus"]["height"])
        sigma = heatmap_sigma(meta, cfg)
        hm_path = os.path.join(out_dir, "heatmap.png")
        render_heatmap(stimulus, heat, sigma, cfg["heatmap"]["alpha"],
                       caption, hm_path)
        results["heatmap"] = hm_path
        print(f"[analyze] heatmap  -> {hm_path} (sigma={sigma:.0f}px)")
    except CalibrationTooPoorError as exc:
        results["heatmap"] = None
        print(f"[analyze] {exc}")

    sp_path = os.path.join(out_dir, "scanpath.png")
    render_scanpath(stimulus, fixations, caption, sp_path)
    results["scanpath"] = sp_path
    print(f"[analyze] scanpath -> {sp_path}")

    if aoi_path:
        aois = load_aois(aoi_path)
        report = aoi_report(fixations, aois, meta["duration_s"])
        aoi_csv = os.path.join(out_dir, "aoi_report.csv")
        report.to_csv(aoi_csv, index=False)
        results["aoi_report"] = aoi_csv
        print(f"[analyze] AOI report -> {aoi_csv}")
        print(report.to_string(index=False))

    return results


# ---------------------------------------------------------------------------
# Multi-participant aggregation
# ---------------------------------------------------------------------------

def aggregate_sessions(session_dirs: list[str], cfg: dict, out_dir: str,
                       aoi_path: str | None = None,
                       max_error_px: float | None = None) -> dict:
    """Combine several sessions of the SAME stimulus.

    Heatmap: each session's fixation splat is normalized to unit mass before
    averaging, so one long session cannot dominate. Sessions whose
    calibration fails the quality gate are EXCLUDED (loudly).
    AOI table: per-AOI mean and standard deviation across included sessions.
    """
    os.makedirs(out_dir, exist_ok=True)
    included, excluded = [], []
    stim_ref = None
    combined = None
    aoi_tables = []
    worst_err = (0.0, 0.0)

    for sdir in session_dirs:
        df, meta = load_session(sdir)
        err_px, err_deg, stored_thr = calibration_error(meta)
        threshold = max_error_px if max_error_px is not None else stored_thr
        if err_px > threshold:
            excluded.append((sdir, err_px))
            print(f"[aggregate] EXCLUDING {sdir}: calibration error "
                  f"{err_px:.0f}px exceeds threshold {threshold:.0f}px.")
            continue

        stim = (meta["stimulus"]["filename"], meta["stimulus"]["width"],
                meta["stimulus"]["height"])
        if stim_ref is None:
            stim_ref = stim
            stim_meta = meta
        elif stim != stim_ref:
            raise ValueError(
                f"Session {sdir} used stimulus {stim}, but the first session "
                f"used {stim_ref}. Aggregate only sessions of the same "
                f"stimulus.")

        fixations = fixations_for_session(df, meta, cfg)
        splat = splat_fixations(fixations, meta["stimulus"]["width"],
                                meta["stimulus"]["height"])
        if splat.sum() > 0:
            splat = splat / splat.sum()
        combined = splat if combined is None else combined + splat
        worst_err = max(worst_err, (err_px, err_deg))
        included.append(sdir)

        if aoi_path:
            aois = load_aois(aoi_path)
            table = aoi_report(fixations, aois, meta["duration_s"])
            table["session"] = sdir
            aoi_tables.append(table)

    if not included:
        raise CalibrationTooPoorError(
            "No sessions passed the calibration quality gate - nothing to "
            "aggregate.")

    stimulus = cv2.imread(stim_meta["stimulus"]["path"])
    if stimulus is None:
        raise FileNotFoundError(
            f"Stimulus not found at {stim_meta['stimulus']['path']}.")

    caption = (f"n={len(included)} participants | worst calibration error "
               f"+/-{worst_err[0]:.0f}px (~{worst_err[1]:.1f} deg) | "
               f"region-level accuracy only")
    sigma = heatmap_sigma(stim_meta, cfg)
    hm_path = os.path.join(out_dir, "aggregate_heatmap.png")
    render_heatmap(stimulus, combined, sigma, cfg["heatmap"]["alpha"],
                   caption, hm_path)
    print(f"[aggregate] heatmap -> {hm_path} ({len(included)} sessions, "
          f"{len(excluded)} excluded)")

    results = {"included": included, "excluded": excluded, "heatmap": hm_path}
    if aoi_tables:
        stacked = pd.concat(aoi_tables, ignore_index=True)
        metrics = ["time_to_first_fixation_s", "total_dwell_s",
                   "fixation_count", "revisit_count", "pct_of_session"]
        agg = stacked.groupby("aoi")[metrics].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg = agg.reset_index()
        agg_csv = os.path.join(out_dir, "aggregate_aoi_report.csv")
        agg.to_csv(agg_csv, index=False)
        results["aoi_report"] = agg_csv
        print(f"[aggregate] AOI report -> {agg_csv}")
        print(agg.to_string(index=False))
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Analyze recorded gaze sessions.")
    ap.add_argument("sessions", nargs="+",
                    help="One session dir, or several (with --aggregate). "
                         "Globs allowed, e.g. sessions/P01/*")
    ap.add_argument("--aoi", default=None, help="AOI JSON config")
    ap.add_argument("--aggregate", action="store_true",
                    help="Combine all given sessions into one heatmap + AOI table")
    ap.add_argument("--out", default="aggregate_output",
                    help="Output dir for --aggregate")
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-error-px", type=float, default=None,
                    help="Override the heatmap quality gate threshold")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dirs = []
    for pattern in args.sessions:
        matches = sorted(glob.glob(pattern))
        dirs.extend(matches if matches else [pattern])

    if args.aggregate:
        aggregate_sessions(dirs, cfg, args.out, args.aoi, args.max_error_px)
    else:
        for d in dirs:
            analyze_session(d, cfg, args.aoi, args.max_error_px)


if __name__ == "__main__":
    main()
