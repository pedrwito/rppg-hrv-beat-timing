"""Finger-PPG reference records (standard sections 1, 5 and 6): reference beats on the shared clock, one rPPG-to-finger
delay per recording, the analysis window and the excluded intervals.

Reference beats: the PPG on its true clock (ubfc.reference), 0.5-8 Hz zero-phase band-pass (2nd order: a narrower band
moves an asymmetric pulse's peak by a constant 15-30 ms; 8 Hz keeps it within ~5 ms), oriented so the upstroke is
fast, peaks by beats.detect.

Delay: one per recording, from the face-skin POS beats (on the camera clock), used unchanged for every signal and every
processed variant of that recording. Candidates are about one beat apart and on UBFC the match count does not separate
them reliably; the delay is a property of the setup, so the chosen candidate is the one nearest the cohort centre (the
median of the per-recording best-count delays, separately for Dataset 1 and Dataset 2).

Dataset 1: sensor time is mapped to video time by t = b * t_sensor (b absorbs the 18-293 ms/min clock drift), with
(a, b) refined by least squares on the matched beats.

Analysis window: from 2 s after the first reference beat (and 2 s into the video) to 2 s before the last one.
Excluded intervals: every stall +- STALL_MARGIN_S, in reference time AND shifted by the delay (where the rPPG side of
the stall falls), merged.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import ubfc, beats, match
from .methods import pulse
from .signal import bandpass, fill_nan, zs, orient

STALL_MARGIN_S = 1.0
EDGE_S = 2.0
REF_BAND = (0.5, 8.0)


def reference_beats(raw):
    """Beat times on the reference's own clock, the oriented filtered PPG, and the derivative skew before orienting."""
    x = zs(bandpass(fill_nan(raw["ppg"]), raw["fs"], *REF_BAND, order=2))
    d = np.diff(x); d = (d - d.mean()) / (d.std() + 1e-12); sk = float(np.mean(d ** 3))
    up = x if sk >= 0 else -x
    return beats.detect(up, raw["fs"], raw["t"]), up, sk


def face_beats(subject, face_rgb):
    """Face-skin POS beats on the camera clock."""
    t = ubfc.video_times(subject, len(face_rgb))
    fs = 1.0 / ubfc.frame_interval(subject)
    return beats.detect(orient(pulse(face_rgb, fs, "pos")), fs, t), t


def fit_clock(rb, ref_sensor, b_span=0.006, b_step=0.0002):
    """Dataset 1: rate factor b (t_video = a + b t_sensor) maximising the beat-match count over a."""
    best = (-1, 1.0)
    for b in np.arange(1 - b_span, 1 + b_span + 1e-12, b_step):
        n = max(match.count_at(rb, ref_sensor * b, a) for a in np.arange(-1.2, 1.2, 0.01))
        if n > best[0]:
            best = (n, b)
    return float(best[1])


def refine_clock(rb, ref_sensor, a, b, passes=2):
    """Least-squares (a, b) on the beats matched within 150 ms under the current pairing."""
    for _ in range(passes):
        off = match.nearest_offsets(rb, a + b * ref_sensor, 0.15); ok = np.isfinite(off)
        if ok.sum() > 10:
            b, a = np.polyfit(ref_sensor[ok], (a + b * ref_sensor + off)[ok], 1)
    return float(a), float(b)


def merge(intervals, lo=-np.inf, hi=np.inf):
    out = []
    for a, b in sorted((max(lo, a), min(hi, b)) for a, b in intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([float(a), float(b)])
    return [tuple(x) for x in out]


def prepare(subject: str, face_rgb: np.ndarray) -> dict:
    """Stage 1, per recording: reference beats, face beats, Dataset-1 clock factor, delay candidates."""
    raw = ubfc.reference(subject)
    rbeats, up, sk = reference_beats(raw)
    pk, vt = face_beats(subject, face_rgb)
    b = fit_clock(pk, rbeats) if raw["clock"] == "sensor" else 1.0
    cands = match.delay_candidates(pk, b * rbeats)
    return dict(subject=subject, raw=raw, rbeats=rbeats, up=up, skew=sk, pk=pk, b=b, video_end=float(vt[-1]),
                n_frames=len(face_rgb), cands=cands, count_choice=max(cands, key=lambda c: c[1])[0],
                period=float(np.median(np.diff(rbeats))))


def finalize(P: dict, center: float, out_dir: Path | None = None) -> dict:
    """Stage 2: pick the candidate nearest the cohort centre, refine the Dataset-1 clock, set window and exclusions.
    Saves <out_dir>/<subject>.npz and returns a summary row."""
    a = min(P["cands"], key=lambda c: abs(c[0] - center))[0]
    b = P["b"]; rbeats = P["rbeats"]
    if P["raw"]["clock"] == "sensor":
        a, b = refine_clock(P["pk"], rbeats, a, b)
    beats_v = b * rbeats
    st = [(b * s0, b * s1) for s0, s1 in P["raw"]["stalls"]]
    excl = merge([(s0 - STALL_MARGIN_S, s1 + STALL_MARGIN_S) for s0, s1 in st] +
                 [(s0 - STALL_MARGIN_S - a, s1 + STALL_MARGIN_S - a) for s0, s1 in st])
    t0 = max(beats_v[0] + EDGE_S, EDGE_S - a); t1 = min(beats_v[-1] - EDGE_S, P["video_end"] - EDGE_S - a)
    rec = dict(subject=P["subject"], dataset=1 if ubfc.is_d1(P["subject"]) else 2, n_frames=P["n_frames"],
               frame_interval_s=ubfc.frame_interval(P["subject"]), video_end_s=P["video_end"], ref_clock=P["raw"]["clock"],
               polarity_skew=P["skew"], n_ref_beats=int(((beats_v >= t0) & (beats_v <= t1)).sum()), t0_s=t0, t1_s=t1,
               n_stalls=len(st), excluded_s=float(sum(min(y, t1) - max(x, t0) for x, y in excl if y > t0 and x < t1)),
               ref_hr_bpm=60.0 / P["period"], cohort_center_s=center, delay_s=float(a), clock_b=float(b),
               drift_ms_per_min=float((b - 1) * 60000), count_choice_s=P["count_choice"],
               differs_from_count_choice=abs(P["count_choice"] - a) > 0.1, n_candidates=len(P["cands"]))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"{P['subject']}.npz", beats=beats_v, delay_s=a, clock_b=b, t0=t0, t1=t1,
                            exclude=np.asarray(excl, float).reshape(-1, 2), ref_t=P["raw"]["t"] * b, ref_up=P["up"])
    return rec


EXTRA_OFFSET_TOL_S = 0.30


def extra_offset(rb, R, tolerance=EXTRA_OFFSET_TOL_S):
    """A signal source's own constant offset (s) after the record's delay: the median matched offset of its beats
    (camera clock) from the reference beats, inside the window and outside exclusions. For sources whose phase differs
    from face-skin POS (learned models); estimate it on the original recording and reuse it unchanged for every
    processed version. Returns (offset, n matched, n reference beats); offset 0 if fewer than 10 matches."""
    from .hrv import in_intervals
    ref = np.sort(R["beats"]); ref = ref[~in_intervals(ref, R["exclude"])]
    v = np.sort(np.asarray(rb, float)) - R["delay"]; v = v[~in_intervals(v, R["exclude"])]
    m = match.match(ref, v, tolerance)
    off = match.offsets(m)[(m[0] >= R["t0"]) & (m[0] <= R["t1"])]
    n = int(np.isfinite(off).sum())
    return (float(np.nanmedian(off)) if n >= 10 else 0.0), n, len(off)


def cohort_centers(prepared: list[dict]) -> dict[int, float]:
    """Median best-count delay per dataset."""
    out = {}
    for ds in (1, 2):
        v = [P["count_choice"] for P in prepared if (1 if ubfc.is_d1(P["subject"]) else 2) == ds]
        if v:
            out[ds] = float(np.median(v))
    return out


def load(subject: str, ref_dir: Path) -> dict:
    """Reference record for scoring."""
    z = np.load(ref_dir / f"{subject}.npz")
    return dict(subject=subject, beats=z["beats"], delay=float(z["delay_s"]), t0=float(z["t0"]), t1=float(z["t1"]),
                exclude=[tuple(g) for g in z["exclude"]], ref_t=z["ref_t"], ref_up=z["ref_up"])
