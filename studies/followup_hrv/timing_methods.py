"""Candidate beat-timing methods compared in E0b-synth and E0b-real. One implementation for both.

Every method runs with both fiducial points ("peak", "midup"; rppg.beats). Input: a pulse already band-passed with the
standard 0.7-3.5 Hz filter and oriented (fast upstroke up).

  standard      MSPTDfast on the standard pulse (the standard pipeline)
  tracked       the previous standard detector (HR-tracked peaks) on the standard pulse; kept as a check on weak pulses
  fixed_W       zero-phase Butterworth (order 2) band-pass f0 +- W Hz around the dominant frequency, W 0.3/0.5/0.75/1.0
  hrprop        band-pass f0/2 to 1.5 f0 (a width proportional to the heart rate, Carson-style: keeps beat-to-beat changes)
  smooth_med3   standard beats, then each interval replaced by the median of 3 (beat times rebuilt from the intervals)
  smooth_ma5    standard beats, then a moving average of 5 intervals
  gudi, hrvcam, he_snr, naito_hr   published HR-centred / adaptive filters, reimplemented (published_methods.py, E0f)
"""
from __future__ import annotations
import numpy as np
from scipy.signal import medfilt

from rppg import beats
from rppg.signal import bandpass, zs, dominant_hz
from e0_band_limit import variant as band_variant
import published_methods as PM

METHODS = ["standard", "tracked", "fixed_0.3", "fixed_0.5", "fixed_0.75", "fixed_1.0", "hrprop", "smooth_med3", "smooth_ma5"]
FIDUCIALS = ["peak", "midup"]
BANDS = ["fixed_0.3", "fixed_0.5", "fixed_0.75", "fixed_1.0", "hrprop"]


def smooth_intervals(bt, kind, n):
    if len(bt) < n + 1:
        return bt
    nn = np.diff(bt)
    s = medfilt(nn, n) if kind == "med" else np.convolve(np.pad(nn, n // 2, mode="edge"), np.ones(n) / n, mode="valid")
    return bt[0] + np.r_[0, np.cumsum(s)]


def filtered(x, fs, method):
    """The signal the method takes its beat times from."""
    if method in ("standard", "tracked") or method.startswith("smooth"):
        return x
    if method == "hrvcam_desa":                                      # the band of HRVCam; its beats come from DESA
        return PM.hrvcam(x, fs)
    if method in PM.PUBLISHED:
        return PM.PUBLISHED[method](x, fs)
    if method == "hrprop":
        f0 = dominant_hz(x, fs)
        y = zs(bandpass(x, fs, max(0.3, f0 / 2), 1.5 * f0, order=2))
        return y if np.corrcoef(y, x)[0, 1] >= 0 else -y
    return band_variant(x, fs, method)


def estimate(x, fs, method, fiducial="peak", times=None, with_detected=False):
    """Beat times (s) of one method and fiducial; `times` = clock of each sample (default k / fs).
    Smoothing methods rebuild beat times from smoothed intervals, so those times drift away from the true beats;
    with_detected=True also returns the detected beats they come from (same order and length), which is what missed /
    extra beats and the ectopic matching must use. For every other method the two are the same."""
    if method == "hrvcam_desa":                                      # HRVCam with frequency demodulation: one
        bt = PM.hrvcam_desa(x, fs, times, fiducial)                  # beat per cycle of the demodulated pulse
        return (bt, bt) if with_detected else bt
    det = "tracked" if method == "tracked" else None
    raw = beats.detect(filtered(x, fs, method), fs, times, fiducial=fiducial, detector=det)
    bt = raw
    if method == "smooth_med3":
        bt = smooth_intervals(raw, "med", 3)
    elif method == "smooth_ma5":
        bt = smooth_intervals(raw, "ma", 5)
    return (bt, raw) if with_detected else bt


def ectopic_evidence(b, kind, bt, tol=0.15, bt_values=None, with_index=False):
    """Per ectopic beat (kind == 1) of the true pulse times b: (found, prematurity kept).
    found  = a detected beat matched to it within tol (optimal matching, rppg.match)
    kept   = estimated prematurity / true prematurity, prematurity = (b[i-1] - b[i-3]) / 2 - (b[i] - b[i-1]), i.e. the
             mean of the two intervals before the preceding beat minus the interval ending at the ectopic beat
             (0 if not found; NaN if a neighbour needed for the estimate is not matched).
    bt_values: the method's output times in the same order as bt (smoothing methods: matched on the detected beats bt,
    prematurity measured on the smoothed series). with_index=True returns (i, found, kept) triples."""
    from rppg import match
    b = np.asarray(b, float); bt = np.asarray(bt, float)
    vals = bt if bt_values is None else np.asarray(bt_values, float)
    order = np.argsort(bt)
    c, v, pr = match.match(b, bt, tol)
    m = np.full(len(b), np.nan)
    if len(pr):
        m[pr[:, 0]] = vals[order][pr[:, 1]]
    out = []
    for i in np.flatnonzero(np.asarray(kind) == 1):
        if i < 3:
            continue
        true_prem = (b[i - 1] - b[i - 3]) / 2 - (b[i] - b[i - 1])
        if not np.isfinite(m[i]):
            r = (False, 0.0)
        elif np.isfinite(m[i - 1]) and np.isfinite(m[i - 3]) and true_prem > 0:
            r = (True, float(((m[i - 1] - m[i - 3]) / 2 - (m[i] - m[i - 1])) / true_prem))
        else:
            r = (True, np.nan)
        out.append((int(i),) + r if with_index else r)
    return out
