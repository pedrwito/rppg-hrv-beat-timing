"""UBFC-rPPG access: recordings, videos, landmarks, the finger-PPG reference, and the clocks of both signals.

Clocks (docs/PIPELINE_STANDARD.md section 1; evidence in studies/ubfc_clock_check/README.md):

Dataset 2 (subjectN). ground_truth.txt holds one PPG sample per video frame (row 0 PPG, row 2 timestamps in s), and the
frame count always equals the sample count. The recorder loop grabbed a buffered camera frame, read the oximeter and
stamped the time:
  - finger PPG  -> the timestamps. Its change between samples grows with the timestamp step, and on this clock the
                   beat intervals agree best with the face rPPG.
  - video frames -> the CAMERA clock: the timestamps smoothed by a ~3 s running median. That keeps slow changes of the
                   camera's frame timing (+-40 ms excursions over seconds, e.g. auto-exposure) and the step at each
                   stall, and removes the sub-second wobble (42 ms then 26 ms steps), which is when the loop ran, not
                   when the camera exposed. Window chosen on all 42 videos: 61-151 frames give the lowest rPPG-to-finger
                   timing SD and interval error; 31 frames follow the wobble, a strictly steady clock misses the slow
                   excursions (timing SD 48 vs 30 ms).
  - stalls (timestamp step > STALL_S): the loop stopped and BOTH signals lost that time; at 21 of 22 clean stalls >= 150 ms
                   the face pulse stays in step with the finger pulse by frame index afterwards.
  The uniform clock k/fps used before puts the reference and the video up to +-1 s off true time and inflates the
  reference's beat-to-beat variability (Dataset 2 face-skin reference median RMSSD 42 -> 18.7 ms).
Dataset 1 (d1_*). The video has no timestamps: frame k is at k / fps (container fps). The finger PPG (gtdump.xmp) has
its own sensor clock; reference.py maps it to video time with a per-recording fit t_video = a + b * t_sensor.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter

from . import paths

STALL_S = 0.10          # a timestamp step longer than this is a stall: both signals lost time there
CLOCK_MEDIAN_FRAMES = 91  # running median (~3 s) that removes the read-time wobble, keeps slow timing changes and stall steps
REF_FS = 60.0           # uniform true-time grid (Hz) the reference PPG is resampled to before filtering


def subjects(dataset: int | None = None) -> list[str]:
    """Study ids: subjectN for Dataset 2 (42), d1_* for Dataset 1 (8)."""
    d2 = sorted((p.name for p in (paths.UBFC / "DATASET_2").glob("subject*") if p.is_dir()), key=lambda s: int(s[7:]))
    d1 = list(paths.D1)
    return d1 if dataset == 1 else d2 if dataset == 2 else d1 + d2


def is_d1(subject: str) -> bool:
    return subject.startswith("d1_")


def folder(subject: str) -> Path:
    return paths.UBFC / "DATASET_1" / paths.D1[subject] if is_d1(subject) else paths.UBFC / "DATASET_2" / subject


def video_path(subject: str) -> Path:
    return folder(subject) / "vid.avi"


def landmarks(subject: str, variant: str | None = None):
    """Saved MediaPipe landmarks: (landmarks (N,478,2) px, valid (N,) bool)."""
    z = np.load(paths.LANDMARKS / (f"{subject}__{variant}.npz" if variant else f"{subject}.npz"))
    return z["landmarks"], z["valid"]


# ------------------------------------------------------------------ raw ground truth
@lru_cache(maxsize=None)
def _d2_raw(subject: str):
    g = np.loadtxt(folder(subject) / "ground_truth.txt")
    return g[0].copy(), g[2] - g[2, 0]


@lru_cache(maxsize=None)
def _d1_raw(subject: str):
    r = np.loadtxt(folder(subject) / "gtdump.xmp", delimiter=",")
    return r[:, 3].copy(), (r[:, 0] - r[0, 0]) / 1000.0


@lru_cache(maxsize=None)
def container_fps(subject: str) -> float:
    import cv2
    cap = cv2.VideoCapture(str(video_path(subject)))
    fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    return float(fps)


# ------------------------------------------------------------------ clocks
def stalls(subject: str) -> list[tuple[float, float]]:
    """Dataset 2 stalls as (last time before, first time after), in seconds on the shared clock. Dataset 1: none known."""
    if is_d1(subject):
        return []
    _, ts = _d2_raw(subject)
    i = np.flatnonzero(np.diff(ts) > STALL_S)
    return [(float(ts[k]), float(ts[k + 1])) for k in i]


def frame_interval(subject: str) -> float:
    """Camera frame interval T0 (s). Dataset 2: mean timestamp step outside stalls (the wobble cancels within a
    stretch). Dataset 1: 1 / container fps."""
    if is_d1(subject):
        return 1.0 / container_fps(subject)
    _, ts = _d2_raw(subject)
    dt = np.diff(ts)
    return float(dt[dt <= STALL_S].mean())


def video_times(subject: str, n_frames: int | None = None) -> np.ndarray:
    """Time (s) of each video frame on the camera clock, on the same origin as the reference times.
    Dataset 2: k * T0 plus a CLOCK_MEDIAN_FRAMES running median of (timestamps - k * T0), which keeps each stall's
    step and slow timing changes and removes the read-time wobble. Dataset 1: k / fps."""
    T0 = frame_interval(subject)
    if is_d1(subject):
        n = n_frames if n_frames is not None else int(round(_d1_raw(subject)[1][-1] / T0)) + 1
        return np.arange(n) * T0
    _, ts = _d2_raw(subject)
    k = np.arange(len(ts))
    v = k * T0 + median_filter(ts - k * T0, size=CLOCK_MEDIAN_FRAMES, mode="nearest")
    if n_frames is not None and n_frames != len(v):
        raise ValueError(f"{subject}: {n_frames} frames but {len(v)} timestamps")
    return v


def uniform_times(subject: str, n_frames: int, fps: float | None = None) -> np.ndarray:
    """The legacy clock k / fps, kept only for comparisons with earlier results."""
    return np.arange(n_frames) / (fps or 1.0 / frame_interval(subject))


# ------------------------------------------------------------------ reference
def reference(subject: str) -> dict:
    """Finger PPG on a uniform true-time grid, ready for filtering.

    Returns dict(t, ppg, fs, clock, stalls). Dataset 2: samples placed at their timestamps (duplicate timestamps
    averaged), resampled to REF_FS by a cubic spline; clock='video' (shared with video_times). Dataset 1: sensor time,
    clock='sensor' (map with reference.fit_clock). Values inside stalls are interpolation only: score inside
    stall exclusion windows is never used."""
    if is_d1(subject):
        v, ts = _d1_raw(subject); clock = "sensor"
    else:
        v, ts = _d2_raw(subject); clock = "video"
    u, inv = np.unique(ts, return_inverse=True)
    y = np.bincount(inv, weights=v) / np.bincount(inv)
    t = np.arange(u[0], u[-1] + 1e-9, 1.0 / REF_FS)
    ppg = CubicSpline(u, y)(t)
    st = stalls(subject) if clock == "video" else [(float(u[i]), float(u[i + 1])) for i in np.flatnonzero(np.diff(u) > STALL_S)]
    return dict(t=t, ppg=ppg, fs=REF_FS, clock=clock, stalls=st)
