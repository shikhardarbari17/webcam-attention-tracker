# Webcam Screen Attention Tracker

Region-level gaze tracking for UX research using an ordinary webcam.
Local only: no cloud, no video ever written to disk, participant IDs
instead of names, consent screen before the camera turns on.

**Honesty first: a webcam is not a lab eye tracker.** Expect roughly
3-5 degrees of visual angle (~120-180 px on a typical laptop screen at
normal viewing distance). That is enough to answer "did they look at the
hero banner, the nav, or the price?" It is NOT enough for "which word did
they read?" Every output carries its measured error margin, and the tool
refuses to export heatmaps when calibration validation error exceeds a
configurable threshold (default 180 px), because a density map at that
accuracy would be misleading.

---

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

mediapipe 0.10.33+ removed the legacy FaceMesh API, so the FaceLandmarker
model file is required (one-time, ~3.7 MB):

```bash
mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

If the download fails or gets blocked by a proxy, you may end up with a
tiny text file under that name - the tracker detects this and tells you to
delete and re-download.

Verify the math pipeline before ever using a camera:

```bash
pytest tests/            # 34 synthetic-data tests, no camera needed
python demo_synthetic.py # full end-to-end analysis run on fabricated sessions
```

---

## Workflow

### 1. Calibrate (per participant, per sitting)

```bash
python calibrate.py --participant P01 --output profiles/P01.json
```

Participant looks at 13 dots (3x3 inner grid + 4 mid-edge points), shown
**center-out**: the dead-center point first, then progressively outward,
ending on the four near-edge points last - so you're oriented and the
tracker is locked on before the hardest points, rather than starting cold
on an extreme edge. Each dot settles for 1.3 s before sampling begins,
then ~36 valid frames are collected per point (blinks and face-loss
discarded). Three points are held out for validation; the model (Ridge
regression on 14 head-pose/iris features) is scored on them and the error
is reported in **pixels and degrees** before refitting on all 13.

You will see a report like:

```
Validation error: 132 px  (~2.9 deg)   [threshold 180 px]  PASS
```

If it says FAIL: better light, sit closer, keep the head steadier, recalibrate.
Profiles are JSON - inspect them, version them, diff them.

### 2. Record a session

```bash
python record.py run --participant P01 --profile profiles/P01.json \
  --stimulus mockup.png --duration 30
```

Consent screen first (Y to consent, ESC declines - camera never opens on
decline). Then a **pre-flight calibration-transfer check**: you look at a
single center dot for ~2 s and the model's RAW predictions are compared to
it. If the median prediction is more than `max_center_error_px` (default
350) from the dot, the session refuses to start - because a calibration
that passed its own validation can still fail to transfer if you re-seat,
change posture, or glasses glare shifts, and a linear model extrapolating
outside its calibrated range fails silently and catastrophically (e.g.
pinning gaze to the top edge for every frame). Fix: recalibrate and record
back-to-back in the same seat. `--skip-preflight` bypasses the check.

After pre-flight passes, the stimulus is shown letterboxed; gaze is
estimated per frame and appended to `sessions/P01/<timestamp>/gaze.csv`
with per-frame validity flags (blink / no face / low light / drift /
off-screen). Frames whose raw prediction lands further than
`offscreen_tolerance_px` (default 150) outside the screen are flagged
`offscreen`, marked invalid, and warned about on sustained runs -
analyze.py additionally prints a loud warning if more than 25% of a
session was off-screen. **No frames are ever written.**
A red dot indicates recording. If the participant moves outside the
calibration envelope for >1 s you get a drift warning on the console and a
flag in the data.

Delete everything for a participant:

```bash
python record.py delete --participant P01
```

### 3. Analyze

```bash
python analyze.py sessions/P01/* --aoi aois.json
```

Produces per session, under `<session>/analysis/`:

- `fixations.csv` - I-DT fixation detection (defaults: 120 px dispersion,
  120 ms minimum duration, gaps > 150 ms split fixations)
- `heatmap.png` - fixation-duration-weighted, Gaussian sigma = your measured
  calibration error (so the blur honestly reflects the uncertainty), with
  the error margin printed on the image. **Refused** if calibration
  validation error > threshold.
- `scanpath.png` - numbered fixation sequence, circle size = duration
- `aoi_report.csv` - per AOI: time to first fixation (NaN if never fixated),
  total dwell, fixation count, revisit count, % of session

AOI file format (image-pixel coordinates):

```json
[
  {"name": "hero", "x": 450, "y": 250, "w": 500, "h": 400},
  {"name": "nav",  "x": 0,   "y": 0,   "w": 400, "h": 200}
]
```

Aggregate across participants (same stimulus enforced; gate-failing
sessions excluded loudly):

```bash
python analyze.py sessions/*/* --aoi aois.json --aggregate --out results/
```

---

## Interpreting the numbers

- **Error margin on every output.** "+/-132 px (~2.9 deg)" means a fixation
  centroid is a *region*, not a point. Treat any AOI smaller than the error
  margin as unresolvable - merge it with its neighbours.
- **Degrees assume** a 34.4 cm-wide screen viewed at 60 cm (typical 14" laptop).
  Set `screen_width_cm` / `viewing_distance_cm` in a config JSON if your
  setup differs; the assumption used is recorded in every profile and caption.
- **The refuse-gate is a feature.** If you raise `max_validation_error_px`
  to force a heatmap out, you are choosing to publish a blurrier claim -
  the caption will still carry the real number.

## Privacy

- Consent screen before any camera access; declining closes the program.
- Raw video frames are never written to disk. Only derived numbers
  (gaze coordinates, head-pose angles, validity flags) are stored.
- Participants are identified by IDs you choose (use codes, not names).
- `record.py delete --participant <id>` removes all their data.

## Configuration

Every threshold lives in `config.py` DEFAULTS and can be overridden with
`--config myconfig.json` (deep-merged). Notables: blink EAR threshold,
samples per calibration point, holdout count, fixation dispersion/duration,
heatmap sigma and alpha, drift tolerances, low-light threshold.

---

## What was verified, and what was not

Verified (in a Linux CI-style sandbox, Python 3.12, versions in
requirements.txt):

- 49/49 unit tests pass - EAR/blink math, iris offsets, head-pose recovery
  of known synthetic rotations to <1 degree, calibration fit + holdout +
  JSON round-trip, quality-gate failure on garbage features, center-out
  calibration point ordering (regression test for a real early bug: random
  ordering could start cold on an extreme edge point with no warm-up),
  I-DT fixation detection including gap-splitting and short-blob rejection,
  AOI metrics including the never-fixated case, letterbox coordinate
  mapping, heatmap mass conservation, off-screen distance math, pre-flight
  verdict logic (including the observed real-world failure mode: raw gaze
  pinned above the screen top), and sustained off-screen episode counting.
- Regression-replicated the first real-world field failure (all 493 frames
  of a session predicting off-screen-top, silently clipped to y=0): under
  the current code the frames are flagged `offscreen`, marked invalid,
  excluded from fixations, and analyze.py prints a loud transfer warning.
- End-to-end synthetic run (`demo_synthetic.py`): sessions fabricated in the
  exact recorder schema -> full analysis, heatmap refusal fires at 250 px
  error and passes at 95 px, aggregation excludes the failing session.
- mediapipe 0.10.33 imports alongside numpy 2.4.4, the version-compat layer
  correctly detects the missing legacy API and selects Tasks, and raises a
  clear error with download instructions when the model file is absent or
  is a corrupt/blocked download.

NOT verified (no camera or display in the build environment):

- Live webcam capture, real face landmarking quality, the fullscreen
  calibration/recording UI, and the actual accuracy achieved on real faces.
  The 3-5 degree figure is the design target based on the method class, not
  a measured result of this implementation. Measure it: your calibration
  report IS the measurement.

## Design decisions and limitations

- Gaze model is per-sitting Ridge regression on head pose + iris offsets +
  interactions. Robust and inspectable; will not beat deep appearance-based
  models. Recalibrate if the participant changes posture or lighting changes.
- Fixation detection runs in screen pixels so its thresholds are in the
  same units as the calibration error; centroids are then mapped into
  stimulus-image coordinates.
- Glasses usually work (iris landmarks degrade with heavy glare), strong
  backlight does not, one face at a time, roughly frontal head poses only.
- 30 fps webcam sampling cannot resolve saccade dynamics; stick to
  fixation-level metrics.
