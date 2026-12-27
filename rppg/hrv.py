"""The standard HRV set (standard section 7), computed the same way for rPPG and reference beats.

NN intervals: 0.30-2.00 s, then the 20 % local-median rule (an interval is an artefact if it differs from the median of
up to 5 kept neighbours on each side by more than 20 %; at least 3 neighbours needed). Intervals that touch an
excluded interval (stall +- margin) are dropped. Successive differences use only consecutive kept intervals.

HRV_METRICS, grouped by the time scale they reflect:
  level         hr       mean heart rate (bpm) = 60 / mean NN
  overall       sdnn     SD of NN (ddof = 1)
                sd2      Poincare long axis, sqrt(2 SDNN^2 - SD1^2)
  beat-to-beat  rmssd    root mean square of successive differences
                pnn50    % of successive differences > 50 ms
                pnn20    % of successive differences > 20 ms (suits short, high-HR recordings)
                sd1      Poincare short axis, sqrt(var(successive differences) / 2)
  ratio         sd1_sd2
  frequency     hf_ln    ln HF power (0.15-0.40 Hz): Lomb-Scargle on the cleaned NN series, HF share of 0.04-0.5 Hz
                         power times the NN variance. EXPLORATORY: needs >= 45 s and >= 30 intervals; LF needs ~2 min
                         and is not computed.
"""
from __future__ import annotations
import numpy as np

NN_MIN_S, NN_MAX_S = 0.30, 2.00
CLEAN_FRAC, CLEAN_HALF = 0.20, 5

HRV_METRICS = [("hr", "Mean HR (bpm)", "level"), ("sdnn", "SDNN (ms)", "overall"), ("sd2", "SD2 (ms)", "overall"),
               ("rmssd", "RMSSD (ms)", "beat-to-beat"), ("pnn50", "pNN50 (%)", "beat-to-beat"),
               ("pnn20", "pNN20 (%)", "beat-to-beat"), ("sd1", "SD1 (ms)", "beat-to-beat"),
               ("sd1_sd2", "SD1/SD2", "ratio"), ("hf_ln", "ln HF (ln ms^2, exploratory)", "frequency")]
HRV_KEYS = [k for k, _, _ in HRV_METRICS]


def in_intervals(t, intervals):
    t = np.asarray(t, float); m = np.zeros(len(t), bool)
    for g0, g1 in intervals:
        m |= (t >= g0) & (t <= g1)
    return m


def nn_keep(beats, clean=True, exclude=()):
    """NN intervals (s) of sorted beat times and the mask of intervals kept for HRV."""
    b = np.sort(np.asarray(beats, float))
    nn = np.diff(b)
    keep = (nn >= NN_MIN_S) & (nn <= NN_MAX_S)
    if clean:
        idx = np.flatnonzero(keep); v = nn[idx]; flag = np.zeros(len(nn), bool)
        for j in range(len(v)):
            nb = np.r_[v[max(0, j - CLEAN_HALF):j], v[j + 1:j + 1 + CLEAN_HALF]]
            if len(nb) >= 3 and abs(v[j] - np.median(nb)) > CLEAN_FRAC * np.median(nb):
                flag[idx[j]] = True
        keep &= ~flag
    if len(exclude) and len(b) > 1:
        touch = in_intervals(b[:-1], exclude) | in_intervals(b[1:], exclude)
        for g0, g1 in exclude:
            touch |= (b[:-1] < g0) & (b[1:] > g1)
        keep &= ~touch
    return nn, keep


def _hf_ln(t, nn_ms):
    from scipy.signal import lombscargle
    if len(t) < 30 or t[-1] - t[0] < 45:
        return np.nan
    y = nn_ms - np.polyval(np.polyfit(t, nn_ms, 1), t)
    f = np.arange(0.04, 0.5001, 0.0025)
    p = lombscargle(t, y, 2 * np.pi * f)
    hf = p[(f >= 0.15) & (f <= 0.40)].sum() / max(p.sum(), 1e-12)
    return float(np.log(max(hf * np.var(y), 1e-6)))


def hrv(beats, exclude=(), clean=True):
    """Standard HRV set from beat times (s). Returns {metric: value, 'n_nn': kept intervals}."""
    b = np.sort(np.asarray(beats, float))
    if len(b) < 5:
        return {**{k: np.nan for k in HRV_KEYS}, "n_nn": 0}
    nn, keep = nn_keep(b, clean, exclude)
    k = nn[keep]; cons = keep[:-1] & keep[1:]; d = np.diff(nn)[cons]
    sdnn = 1000 * np.std(k, ddof=1) if len(k) > 2 else np.nan
    sd1 = 1000 * np.sqrt(0.5 * np.var(d, ddof=1)) if len(d) > 2 else np.nan
    sd2 = np.sqrt(max(2 * sdnn ** 2 - sd1 ** 2, 0)) if np.isfinite(sdnn) and np.isfinite(sd1) else np.nan
    return dict(hr=60 / np.mean(k) if len(k) else np.nan, sdnn=sdnn, sd2=sd2,
                rmssd=1000 * np.sqrt(np.mean(d ** 2)) if len(d) > 1 else np.nan,
                pnn50=100 * np.mean(np.abs(d) > 0.05) if len(d) > 1 else np.nan,
                pnn20=100 * np.mean(np.abs(d) > 0.02) if len(d) > 1 else np.nan,
                sd1=sd1, sd1_sd2=sd1 / sd2 if np.isfinite(sd1) and np.isfinite(sd2) and sd2 > 0 else np.nan,
                hf_ln=_hf_ln(b[1:][keep], 1000 * k), n_nn=int(keep.sum()))
