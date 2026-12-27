"""Beat detection (standard section 4). Detection works on sample positions; `to_times` maps them through the signal's
own clock, which is how the camera clock (video) and the timestamp clock (finger) are kept apart.

Detectors (positions are refined to a fractional sample by a parabola through the peak and its two neighbours):
  "msptdfast"  the standard since 19 Oct 2026. MSPTDfast v2 (Charlton et al., Physiol Meas 2025, 46:035002), ported
               from the neurokit2 0.2.13 implementation (method "msptdfast") and checked to give the same peaks on all
               50 UBFC face POS and finger signals. Two fixes, which change nothing on signals neurokit2 accepts:
               window lengths are rounded, so any sampling rate works (neurokit2 needs an integer rate, ~30 fps video is
               not); and a peak within the tolerance of a window start is searched in a clipped segment (neurokit2's
               negative slice start searches the wrong samples there). Vectorised scalograms: same output, ~7x faster.
  "tracked"    the previous standard: systolic peaks with a locally tracked heart rate. Same results as MSPTDfast on
               UBFC (methods_audit A, D32); kept for comparison and for the legacy studies.

Fiducial points: "peak" (systolic peak, the default) or "midup", the mid-upslope point: the foot is the sample
minimum within 0.6 local beat periods before the peak, the level is (foot + peak) / 2, and the time is the last upward
crossing of that level before the peak, linearly interpolated (Peralta 2019; Charlton 2022 "mid-amplitude point";
E0c-ubfc, D35). A beat whose foot window is cut by the signal start has no mid-upslope point and is dropped.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, medfilt, detrend
from .signal import dominant_hz

DETECTOR = "msptdfast"
FIDUCIAL = "peak"

# tracked detector
PROMINENCE_SD = 0.25   # minimum peak prominence, in SDs of the signal
SPACING = 0.55         # minimum beat spacing, as a fraction of the local beat period
HR_WIN_S, HR_HOP_S = 8.0, 1.0

# MSPTDfast v2 settings (neurokit2 0.2.13 values)
MSPTD_WIN_S = 6.0          # analysis window (v1: 8 s)
MSPTD_OVERLAP = 0.2        # window overlap
MSPTD_DS_HZ = 20.0         # downsample to about this rate before the scalogram
MSPTD_MIN_HR_BPM = 30.0    # scales slower than this are not computed
MSPTD_TOL_S = 0.15         # search +- this around each candidate for the true maximum (0.1 s below 20 Hz, 0.2 s below 10)

# mid-upslope
FOOT_FRAC = 0.6


def _refine(x, idx):
    """Parabolic vertex through each peak and its two neighbours (fractional sample positions)."""
    out = []
    for i in idx:
        if 0 < i < len(x) - 1:
            y0, y1, y2 = x[i - 1], x[i], x[i + 1]
            den = y0 - 2 * y1 + y2
            out.append(i + (0.5 * (y0 - y2) / den if den != 0 else 0.0))
        else:
            out.append(float(i))
    return np.asarray(out, float)


# ------------------------------------------------------------------ MSPTDfast
def _msptd_window(x, fs):
    """Peaks and onsets (sample indices) of one window: local maxima / minima scalogram over scales down to 30 bpm, cut
    at the scale with the most maxima (minima); a sample is a peak if it is a maximum on every remaining scale."""
    n = len(x)
    L = int(np.ceil(n / 2) - 1)
    if L < 1:
        return np.array([], int), np.array([], int)
    scales = np.arange(1, L + 1)
    inc = (L / scales) / (n / fs) >= MSPTD_MIN_HR_BPM / 60
    if not inc.any():
        return np.array([], int), np.array([], int)
    max_scale = int(np.where(inc)[0][-1] + 1)
    x = detrend(x, type="linear")
    mx = np.zeros((max_scale, n), bool); mn = np.zeros((max_scale, n), bool)
    for k in range(1, max_scale + 1):
        c = x[k:n - k]
        mx[k - 1, k:n - k] = (c > x[:n - 2 * k]) & (c > x[2 * k:])
        mn[k - 1, k:n - k] = (c < x[:n - 2 * k]) & (c < x[2 * k:])
    lam_max = int(np.argmax(mx.sum(axis=1))); lam_min = int(np.argmax(mn.sum(axis=1)))
    pk = np.where(mx[:lam_max + 1].all(axis=0))[0]
    on = np.where(mn[:lam_min + 1].all(axis=0))[0]
    return pk, on


def msptdfast(x, fs):
    """MSPTDfast v2 peaks and onsets (sorted unique sample indices)."""
    x = np.asarray(x, float); n = len(x)
    nwin = int(round(MSPTD_WIN_S * fs))
    if n <= nwin:
        starts, ends = [0], [n - 1]
    else:
        off = int(round(nwin * (1 - MSPTD_OVERLAP)))
        starts = list(range(0, n - nwin + 1, off))
        ends = [s + 1 + nwin for s in starts]
        if ends[-1] < n:
            starts.append(n - 1 - nwin); ends.append(n)
    ds = int(np.floor(fs / MSPTD_DS_HZ)) if fs > MSPTD_DS_HZ else 1
    rel_fs = fs / ds
    tol_s = 0.2 if rel_fs < 10 else 0.1 if rel_fs < 20 else MSPTD_TOL_S
    tol = int(np.ceil(rel_fs * tol_s))
    peaks, onsets = set(), set()
    for s, e in zip(starts, ends):
        w = x[s:e]
        p, o = _msptd_window(w[::ds], rel_fs)
        for idx, out, f in ((p * ds, peaks, np.argmax), (o * ds, onsets, np.argmin)):
            for i in idx:
                a = max(0, i - tol)
                seg = w[a:i + tol + 1]
                if len(seg):
                    out.add(int(s + a + f(seg)))
    return np.array(sorted(peaks), int), np.array(sorted(onsets), int)


# ------------------------------------------------------------------ tracked (previous standard)
def tracked_peaks(x, fs):
    """Integer systolic-peak indices. The heart rate is tracked in 8 s windows (1 s hop, median of 5) so a periodic
    artefact in part of the recording cannot set the beat spacing for all of it; a window whose dominant frequency is
    about twice the recording's median (locked on the second harmonic) is halved first, which otherwise halved the beat
    spacing and added 7 false beats to the d1_7 reference. Candidates are kept strongest first if at least 0.55 local
    periods from every kept peak."""
    x = np.asarray(x, float); n = len(x)
    W, H = int(HR_WIN_S * fs), max(1, int(HR_HOP_S * fs))
    starts = list(range(0, max(1, n - W + 1), H))
    hr = np.array([dominant_hz(x[s:s + W], fs) for s in starts])
    med = np.median(hr)
    hr = np.where(np.abs(hr / med - 2) < 0.3, hr / 2, hr)          # a window locked on the 2nd harmonic -> fundamental
    if len(hr) >= 5:
        hr = medfilt(hr, 5)
    hr_t = np.interp(np.arange(n), [s + W / 2 for s in starts], hr)
    cand, _ = find_peaks(x, prominence=PROMINENCE_SD * np.std(x))
    keep = []
    for i in cand[np.argsort(-x[cand])]:
        d = SPACING * fs / max(hr_t[i], 0.7)
        if all(abs(i - k) >= d for k in keep):
            keep.append(i)
    return np.array(sorted(keep), int)


# ------------------------------------------------------------------ positions, fiducials, times
def peak_positions(x, fs, detector=None):
    """Fractional sample positions of systolic peaks."""
    x = np.asarray(x, float)
    det = detector or DETECTOR
    if det == "msptdfast":
        idx = msptdfast(x, fs)[0]
    elif det == "tracked":
        idx = tracked_peaks(x, fs)
    else:
        raise ValueError(f"unknown detector {det!r}")
    return _refine(x, idx)


def local_period(p):
    """Per beat: median of up to 2 neighbouring peak-to-peak intervals on each side (samples)."""
    d = np.diff(p); out = np.full(len(p), np.nan)
    for i in range(len(p)):
        nb = d[max(0, i - 2):min(len(d), i + 2)]
        if len(nb):
            out[i] = np.median(nb)
    return out


def mid_upslope(y, p):
    """Fractional sample position of each beat's mid-upslope point (NaN where undefined). p: peak positions on y."""
    y = np.asarray(y, float); n = len(y); p = np.asarray(p, float)
    per = local_period(p); mid = np.full(len(p), np.nan)
    for i, (pk, P) in enumerate(zip(p, per)):
        ip = min(max(int(round(pk)), 0), n - 1)
        if not np.isfinite(P):
            continue
        a = max(0, int(np.floor(ip - FOOT_FRAC * P)))
        if ip - a < 2:
            continue
        f = a + int(np.argmin(y[a:ip + 1]))
        if f == a and a == 0 and ip - FOOT_FRAC * P < 0:      # foot window cut by the signal start: undefined
            continue
        if ip - f < 1 or y[ip] <= y[f]:
            continue
        level = 0.5 * (y[f] + y[ip])
        j = ip - 1
        while j > f and y[j] > level:
            j -= 1
        mid[i] = j + (level - y[j]) / (y[j + 1] - y[j])
    return mid


def positions(x, fs, fiducial=None, detector=None):
    """Fractional sample positions of each beat's fiducial point ("peak" or "midup"); undefined beats dropped."""
    p = peak_positions(x, fs, detector)
    fid = fiducial or FIDUCIAL
    if fid == "peak":
        return p
    if fid == "midup":
        m = mid_upslope(x, p)
        return m[np.isfinite(m)]
    raise ValueError(f"unknown fiducial {fid!r}")


def to_times(pos, times):
    """Map fractional sample positions to seconds on the signal's clock (linear between samples)."""
    return np.interp(pos, np.arange(len(times)), times)


def detect(x, fs, times=None, fiducial=None, detector=None):
    """Beat times (s). `times` is the clock of each sample; default k / fs."""
    p = positions(x, fs, fiducial, detector)
    return p / fs if times is None else to_times(p, times)
