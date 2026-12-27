"""E1 (foundation / replication of the first paper): per-video timing offsets between face regions.

Per video, method (GREEN, CHROM, POS, ICA) and region pair A-B:
  beat level   each region's systolic peaks (camera clock, C.beats_of) matched to the finger beats by the standard
               scorer (C.score: optimal ordered matching, +-0.15 s around reference + the recording's delay; reference
               beats inside the analysis window and outside the exclusions). Every region is matched against the same
               reference beats, so the per-beat difference A - B (both matched) is paired. Per-video median, 95%
               bootstrap CI (2000 resamples of beats), and the medians of the first and second half of the window
               (reproducibility)
  xcorr        narrow-band (dominant face HR +-0.5 Hz) cross-correlation lag with parabolic refinement, as in the first
               paper; whole window and each half (split at the window's time midpoint on the camera clock); peak
               correlation r. Lags in samples are converted with the camera frame interval (C.fs)
  rs_bound     rolling-shutter worst case for this video: (mean row of B - mean row of A) / frame height x frame period
               (frame period = camera frame interval; readout assumed to take the whole frame period, real readout can
               only be shorter)
Signals: rppg.methods.pulse (standard post-processing), each region's sign set to agree with the oriented face-skin POS
signal (so all regions of a video share one polarity). The window [t0, t1] (reference time) is located in the video
signals on the camera clock: samples with camera time in [t0 + delay, t1 + delay].
Quality (the first paper's rule): each region's HR (dominant frequency in the window) within 10 bpm of the reference
HR, and xcorr r >= 0.7; stored per pair as `quality_ok`. Summaries are given for all videos, for quality_ok videos, and
for videos passing in all four methods (same videos, so method differences are not a quality artefact).
Positive = A later than B. Pairs: forehead-cheeks, forehead-chin, cheeks-chin, top-bottom, cheek_left-cheek_right
(control: same rows, no rolling shutter, expected ~0). cheeks = both cheek masks pooled (pixel-count weighted).
Output: results/e1_per_video.csv, results/e1_summary.csv, results/e1_vs_first_paper.csv

  python e1_offsets.py
"""
from __future__ import annotations
from multiprocessing import Pool
import numpy as np
import pandas as pd
import common as C
from rppg import paths
from rppg.methods import pulse
from rppg.signal import fill_nan, dominant_hz, narrow, xcorr_lag

RES = C.RES
METHODS = C.RGB_METHODS
PAIRS = [("forehead", "cheeks"), ("forehead", "chin"), ("cheeks", "chin"), ("top", "bottom"), ("cheek_left", "cheek_right"),
         ("forehead", "cheek_left"), ("forehead", "cheek_right"), ("cheek_left", "chin"), ("cheek_right", "chin")]
FIRST_PAPER_LAGS = C.HERE.parent / "iwinac2026_roi_lag" / "results" / "ubfc_lag_metrics_interpolated.csv"   # first paper, per video
REGS = ["face", "forehead", "cheeks", "chin", "top", "bottom", "cheek_left", "cheek_right"]


def traces(z):
    return C.region_traces(z), C.region_rows(z)


def window(subject, n, R):
    """Sample indices [i0, i1) of the analysis window and the index of its time midpoint, on the camera clock."""
    vt = C.times(subject, n); a = R["delay"]
    i0 = int(np.searchsorted(vt, R["t0"] + a, "left")); i1 = int(np.searchsorted(vt, R["t1"] + a, "right"))
    h = int(np.searchsorted(vt, 0.5 * (R["t0"] + R["t1"]) + a, "left"))
    return i0, i1, h


def signals(subject, tr, method, face_pos, regs):
    fs = C.fs(subject); sig = {}
    for r in regs:
        y = pulse(tr[r], fs, method)
        sig[r] = y if np.corrcoef(y, face_pos)[0, 1] >= 0 else -y
    return sig


def work(subject):
    z = C.traces(subject); R = C.ref(subject)
    fs, t0, t1 = C.fs(subject), R["t0"], R["t1"]
    tr, rows = traces(z)
    H = float(z["height"]); frame_ms = 1000.0 / fs
    face_pos = C.pulse_of(subject, tr["face"], "pos")
    i0, i1, h = window(subject, len(face_pos), R)
    tmid = 0.5 * (t0 + t1)
    rb_in = R["beats"][(R["beats"] >= t0) & (R["beats"] <= t1)]
    ref_hr = 60.0 / np.median(np.diff(rb_in))
    rng = np.random.default_rng(0)
    out = []
    for m in METHODS:
        sig = signals(subject, tr, m, face_pos, REGS)
        f0 = dominant_hz(sig["face"][i0:i1], fs)
        hr_err = {r: abs(60 * dominant_hz(sig[r][i0:i1], fs) - ref_hr) for r in REGS}
        off, refb = {}, None
        for r in REGS:
            sc = C.score(C.beats_of(subject, sig[r]), R, with_offsets=True)
            off[r] = 1000 * sc["offsets"]; refb = sc["ref_beats"]
        nb = {r: narrow(sig[r], fs, f0) for r in REGS}
        for A, B in PAIRS:
            d = off[A] - off[B]; ok = np.isfinite(d)
            row = dict(subject=subject, subset=1 if subject.startswith("d1_") else 2, method=m, pair=f"{A}-{B}",
                       n_beats=int(ok.sum()), hr_hz=f0)
            if ok.sum() >= 20:
                dd = d[ok]
                boots = np.median(rng.choice(dd, (2000, len(dd))), axis=1)
                h1 = d[ok & (refb < tmid)]; h2 = d[ok & (refb >= tmid)]
                row.update(beat_med_ms=float(np.median(dd)), beat_ci_lo=float(np.percentile(boots, 2.5)),
                           beat_ci_hi=float(np.percentile(boots, 97.5)), beat_iqr_ms=float(np.subtract(*np.percentile(dd, [75, 25]))),
                           beat_h1_ms=float(np.median(h1)) if len(h1) >= 10 else np.nan,
                           beat_h2_ms=float(np.median(h2)) if len(h2) >= 10 else np.nan)
            lag, r = xcorr_lag(nb[A][i0:i1], nb[B][i0:i1], fs)
            l1, _ = xcorr_lag(nb[A][i0:h], nb[B][i0:h], fs)
            l2, _ = xcorr_lag(nb[A][h:i1], nb[B][h:i1], fs)
            row.update(hr_err_A=hr_err[A], hr_err_B=hr_err[B], quality_ok=bool(hr_err[A] < 10 and hr_err[B] < 10 and r >= 0.7),
                       xcorr_ms=1000 * lag, xcorr_r=r, xcorr_h1_ms=1000 * l1, xcorr_h2_ms=1000 * l2,
                       rs_bound_ms=(rows[B] - rows[A]) / H * frame_ms, row_sep_frac=(rows[B] - rows[A]) / H)
            out.append(row)
    return out


def boot_median(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(d, variant="all"):
    from scipy.stats import spearmanr, wilcoxon
    d = d[d.n_beats >= 20]
    if variant == "quality":
        d = d[d.quality_ok]
    elif variant == "quality_all_methods":
        okv = d[d.quality_ok].groupby(["subject", "pair"]).method.nunique()
        keep = set(okv[okv == 4].index)
        d = d[[(s_, p_) in keep for s_, p_ in zip(d.subject, d.pair)]]
    rows = []
    ctrl = d[d.pair == "cheek_left-cheek_right"].set_index(["subject", "method"])
    for (m, p), g in d.groupby(["method", "pair"], sort=False):
        g = g[g.n_beats >= 20]
        med, lo, hi = boot_median(g.beat_med_ms)
        amed, alo, ahi = boot_median(g.beat_med_ms.abs())
        xmed, xlo, xhi = boot_median(g.xcorr_ms)
        xa = g.xcorr_ms.abs().median()
        hh = g.dropna(subset=["beat_h1_ms", "beat_h2_ms"])
        rho = spearmanr(hh.beat_h1_ms, hh.beat_h2_ms)[0] if len(hh) > 8 else np.nan
        same_sign = float(np.mean(np.sign(hh.beat_h1_ms) == np.sign(hh.beat_h2_ms))) if len(hh) else np.nan
        ci_excl0 = float(np.mean((g.beat_ci_lo > 0) | (g.beat_ci_hi < 0)))
        # |offset| above the control (left-right cheek) in the same video and method
        j = g.set_index(["subject", "method"]).join(ctrl[["beat_med_ms"]], rsuffix="_ctrl").dropna(subset=["beat_med_ms", "beat_med_ms_ctrl"])
        diff = j.beat_med_ms.abs() - j.beat_med_ms_ctrl.abs()
        p_ctrl = wilcoxon(diff).pvalue if len(diff) > 8 and p != "cheek_left-cheek_right" and np.any(diff != 0) else np.nan
        rows.append(dict(variant=variant, method=m, pair=p, n_videos=len(g),
                         beat_median_ms=med, beat_ci=f"[{lo:.1f}, {hi:.1f}]", pct_A_later=100 * float(np.mean(g.beat_med_ms > 0)),
                         abs_median_ms=amed, abs_ci=f"[{alo:.1f}, {ahi:.1f}]",
                         pct_videos_ci_excl_0=100 * ci_excl0, half_rho=rho, half_same_sign_pct=100 * same_sign,
                         abs_minus_ctrl_median_ms=float(diff.median()) if len(diff) else np.nan, p_vs_ctrl=p_ctrl,
                         xcorr_median_ms=xmed, xcorr_abs_median_ms=float(xa), xcorr_r_median=float(g.xcorr_r.median()),
                         rs_bound_median_ms=float(g.rs_bound_ms.median()),
                         pct_abs_offset_above_rs_bound=100 * float(np.mean(g.beat_med_ms.abs() > g.rs_bound_ms.abs()))))
    return pd.DataFrame(rows)


def main():
    with Pool(C.WORKERS) as pool:
        res = pool.map(work, C.subjects(), chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    d.to_csv(RES / "e1_per_video.csv", index=False)
    s = pd.concat([summarize(d, v) for v in ["all", "quality", "quality_all_methods"]])
    s.to_csv(RES / "e1_summary.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    main_pairs = ["forehead-cheeks", "forehead-chin", "cheeks-chin", "top-bottom", "cheek_left-cheek_right"]
    cols = ["variant", "method", "pair", "n_videos", "beat_median_ms", "beat_ci", "pct_A_later", "pct_videos_ci_excl_0",
            "half_rho", "abs_minus_ctrl_median_ms", "xcorr_median_ms", "xcorr_r_median"]
    print(s[s.pair.isin(main_pairs)][cols].round(2).to_string(index=False))
    compare_first_paper(d)


def compare_first_paper(d):
    """Per video: our POS xcorr lag vs the first paper's published per-video lag (filtered mode, interpolated),
    for the pairs both share. Our masks are skin-restricted polygons; theirs rectangular boxes, 30 fps assumed."""
    old = pd.read_csv(FIRST_PAPER_LAGS)
    old = old[old["mode"] == "filtered"]
    name = {v: k for k, v in paths.D1.items()}
    old["subject"] = [name.get(v, v) for v in old.video_id]
    ren = {"left_cheek": "cheek_left", "right_cheek": "cheek_right"}
    old["pair"] = old.roi_a.replace(ren) + "-" + old.roi_b.replace(ren)
    ours = d[d.method == "pos"][["subject", "pair", "xcorr_ms", "beat_med_ms", "quality_ok"]]
    j = ours.merge(old[["subject", "pair", "global_lag_ms_refined"]], on=["subject", "pair"])
    rows = []
    for p, g in j.groupby("pair"):
        rows.append(dict(pair=p, n=len(g), first_paper_median=g.global_lag_ms_refined.median(), ours_xcorr_median=g.xcorr_ms.median(),
                         ours_beat_median=g.beat_med_ms.median(),
                         r_xcorr=np.corrcoef(g.xcorr_ms, g.global_lag_ms_refined)[0, 1] if len(g) > 4 else np.nan,
                         median_abs_diff=float((g.xcorr_ms - g.global_lag_ms_refined).abs().median())))
    c = pd.DataFrame(rows)
    c.to_csv(RES / "e1_vs_first_paper.csv", index=False)
    print("\nPer-video agreement with the first paper (POS, filtered, their quality-passing videos):")
    print(c.round(2).to_string(index=False))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
