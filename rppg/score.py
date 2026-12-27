"""Scoring rPPG beats against a reference record (standard sections 6-8). One function, used by every study.

score(rb, R): rb are rPPG beat times on the camera clock; R comes from reference.load(). rPPG beats are moved into
reference time by subtracting the recording's delay. Beats inside excluded intervals are dropped on both sides, then
both lists are matched with recording context (match.match) and counted inside the analysis window [t0, t1].

Beat metrics
  missed_pct     reference beats in the window without a match (% of reference beats)
  extra_pct      rPPG beats in the window without a match (% of reference beats); counted in exactly the scored
                 window (the follow-up v2 code counted them in a window 0.2 s wider on each side)
  ibi_mae_ms     median |rPPG interval - reference interval|, over intervals consecutive in both lists
  ibi_rms_ms     RMS of the same interval errors; ibi_p90_ms their 90th percentile
  timing_sd_ms   SD of the per-beat offsets (rPPG - reference - delay); timing_median_ms their median
HRV metrics: for every key in hrv.HRV_KEYS, <k> (rPPG), <k>_ref (reference, same window and exclusions) and
<k>_bias (rPPG - reference).

Cohort accuracy (agreement): bias, MAE, Bland-Altman limits, Lin's CCC and Pearson r across recordings.
"""
from __future__ import annotations
import numpy as np
from . import match
from .hrv import hrv, in_intervals, HRV_KEYS

BEAT_KEYS = ["missed_pct", "extra_pct", "ibi_mae_ms", "ibi_rms_ms", "ibi_p90_ms", "timing_sd_ms"]


def score(rb, R, tolerance=match.TOLERANCE_S, with_offsets=False):
    a, t0, t1, excl = R["delay"], R["t0"], R["t1"], R["exclude"]
    ref_all = np.sort(np.asarray(R["beats"], float))
    rbs = np.sort(np.asarray(rb, float)) - a
    ref_all = ref_all[~in_intervals(ref_all, excl)]
    rbs = rbs[~in_intervals(rbs, excl)]
    m = match.match(ref_all, rbs, tolerance)
    c, v, pairs = m
    cm = np.zeros(len(c), bool); vm = np.zeros(len(v), bool)
    cm[pairs[:, 0]] = True; vm[pairs[:, 1]] = True
    ci = (c >= t0) & (c <= t1); vi = (v >= t0) & (v <= t1)
    n_ref = int(ci.sum())
    err, mid = match.interval_errors(m, excl)
    err = 1000 * err[(mid >= t0) & (mid <= t1)]
    off = match.offsets(m)[ci]
    out = dict(n_ref=n_ref, n_rppg=int(vi.sum()),
               missed_pct=100 * (ci & ~cm).sum() / n_ref if n_ref else np.nan,
               extra_pct=100 * (vi & ~vm).sum() / max(1, n_ref),
               ibi_mae_ms=float(np.median(np.abs(err))) if len(err) > 2 else np.nan,
               ibi_rms_ms=float(np.sqrt(np.mean(err ** 2))) if len(err) > 2 else np.nan,
               ibi_p90_ms=float(np.percentile(np.abs(err), 90)) if len(err) > 2 else np.nan,
               timing_sd_ms=float(1000 * np.nanstd(off)) if np.isfinite(off).sum() > 2 else np.nan,
               timing_median_ms=float(1000 * np.nanmedian(off)) if np.isfinite(off).any() else np.nan)
    h_r = hrv(v[vi], excl); h_g = hrv(c[ci], excl)
    for k in HRV_KEYS:
        out[k] = h_r[k]; out[f"{k}_ref"] = h_g[k]; out[f"{k}_bias"] = h_r[k] - h_g[k]
    if with_offsets:
        out["offsets"] = off; out["ref_beats"] = c[ci]
    return out


def agreement(est, ref):
    """Cohort-level accuracy of one metric: n, bias, MAE, Bland-Altman 95 % limits, Lin's CCC, Pearson r."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref); e, r = est[ok], ref[ok]
    if len(e) < 3:
        return dict(n=len(e), bias=np.nan, mae=np.nan, loa_low=np.nan, loa_high=np.nan, ccc=np.nan, r=np.nan)
    d = e - r; sd = np.std(d, ddof=1)
    ccc = 2 * np.cov(e, r, ddof=1)[0, 1] / (np.var(e, ddof=1) + np.var(r, ddof=1) + (e.mean() - r.mean()) ** 2)
    return dict(n=len(e), bias=float(d.mean()), mae=float(np.abs(d).mean()), loa_low=float(d.mean() - 1.96 * sd),
                loa_high=float(d.mean() + 1.96 * sd), ccc=float(ccc), r=float(np.corrcoef(e, r)[0, 1]))
