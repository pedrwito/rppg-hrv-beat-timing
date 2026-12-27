"""E3 (H3): does changing which region dominates the average move the face peak in REAL signals, by the predicted
amount, and does it change HRV? With controls that remove the timing difference.

Signals: real pixel averages of two regions of the same video, A (upper) and B (lower):
  pair top/bottom      the two halves of face skin (split at the nose tip): together they ARE the face
  pair forehead/cheeks the pair with the largest, most reproducible offset (E1)
Each region's RGB trace is first divided by its own mean colour (per channel), so both have the same brightness and
colour; mixing then changes only which pulse dominates, not brightness or colour (those effects belong to E4). This is
a controlled composition intervention, not a natural pixel mixture.
Mix:  x(t) = w(t) A(t) + (1 - w(t)) B(t), w alternating between w_hi and w_lo every P s of camera-clock time
      (P = 1, 2, 5, 10), abrupt or cross-faded over 1 s. Weight swings dw = w_hi - w_lo = 0.2 (around the natural pixel
      share), 0.5, 1.0 (complete switch between the regions).
Arms:
  mix             as above (B keeps its natural timing)
  aligned         B first shifted (exact FFT shift, rppg.signal.shift) by the measured A-B lag so the two pulses
                  coincide: same composition changes, no timing difference -> any remaining effect is not the lag
  double          B shifted the other way (lag doubled): positive control, effect should double
  static          constant w = mean of w_hi and w_lo: same average composition, no switching (HRV baseline; not a row,
                  every d_ column is relative to it)
  aligned_static  static, with the aligned B (added in this port, audit/REVIEW.md 5.4): the static baseline of the
                  aligned arm. Without it the aligned arm's change includes the static alignment difference.
  double_static   static, with the doubled-lag B: the static baseline of the positive control
Per arm: per-beat offsets vs the finger beats (rppg.score, optimal matching within 0.15 s); phase effect = mean offset
while A-heavy minus while B-heavy (beats within 0.3 s of a switch or inside a cross-fade left out; for the static arms
this is a placebo split on the same schedule); the standard metric set (common.DELTA_KEYS: beat accuracy and the bias
of every HRV metric), reported as change vs the static arm; jump at switches = mean |successive offset difference|
across a switch minus elsewhere.
Contrasts (per video, paired):
  switch         aligned - static                         (v2 definition; includes the static alignment difference)
  switch_did     aligned - aligned_static                 switching artefact with no timing difference
  timing         mix - aligned                            (v2 definition, naive)
  timing_did     (mix - static) - (aligned - aligned_static)   the timing part, difference-in-differences
  timing_x2      double - aligned                         (v2 positive control, naive)
  timing_x2_did  (double - double_static) - (aligned - aligned_static)
  static_align   aligned_static - static                  what the naive contrasts wrongly attribute to switching
Prediction: effect = (p_hi - p_lo) x L, with L the measured A-B lag (narrow-band xcorr, + = A later) and p the pulse
share of A, p = w aA / (w aA + (1 - w) aB), aX = pulse amplitude of region X (band-passed green AC/DC).
Clock (pipeline standard): video samples are on the camera clock (common.times), sample rate common.fs; beats are
mapped through the camera clock (common.beats_of); the scored window and exclusions come from the reference record.
Output: results/e3_per_video.csv, results/e3_summary.csv, results/e3_contrasts.csv

  python e3_composition.py [--reuse]
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import common as C
from rppg.methods import pulse
from rppg.signal import fill_nan, bandpass, narrow, dominant_hz, xcorr_lag, shift
from rppg.hrv import HRV_METRICS

RES = C.RES
METHODS = C.RGB_METHODS
PAIRS = [("top", "bottom"), ("forehead", "cheeks")]
PERIODS = [1.0, 2.0, 5.0, 10.0]
DWS = [0.2, 0.5, 1.0]
XFADE = 1.0
HRV = C.DELTA_KEYS                                         # standard set: beat accuracy + every HRV metric bias
ARMS = ["mix", "aligned", "double", "aligned_static", "double_static"]


traces = C.region_traces


def weights(t, fs, w_hi, w_lo, period, xfade):
    """Weight of A per sample: w_hi in even periods of the camera-clock time t, w_lo in odd ones; optional cross-fade
    (moving average over xfade s)."""
    hi = ((t // period) % 2) == 0
    w = np.where(hi, w_hi, w_lo).astype(float)
    if xfade > 0:
        k = max(1, int(round(xfade * fs)))
        w = np.convolve(np.r_[np.full(k // 2, w[0]), w, np.full(k - 1 - k // 2, w[-1])], np.ones(k) / k, mode="valid")
    return w, hi


def phase_stats(sc, a, t, hi, sw, xf):
    """Phase effect (A-heavy minus B-heavy mean offset, ms) and jump at switches (ms) from a with_offsets score."""
    off, rb = 1000 * sc["offsets"], sc["ref_beats"] + a                     # rb: reference beats on the camera clock
    hb = np.interp(rb, t, hi.astype(float)) > 0.5
    dist = np.min(np.abs(rb[:, None] - sw[None, :]), axis=1) if len(sw) else np.full(len(rb), 9.0)
    far = dist > (0.3 + xf / 2)
    ok = np.isfinite(off)
    e_hi, e_lo = off[ok & far & hb], off[ok & far & ~hb]
    eff = float(e_hi.mean() - e_lo.mean()) if len(e_hi) > 4 and len(e_lo) > 4 else np.nan
    d = np.abs(np.diff(off))
    straddle = np.array([np.any((sw > rb[i]) & (sw < rb[i + 1])) for i in range(len(rb) - 1)], bool)
    okd = np.isfinite(d)
    jump = float(np.nanmean(d[okd & straddle]) - np.nanmean(d[okd & ~straddle])) if (okd & straddle).sum() > 3 else np.nan
    return eff, jump


def work(subject):
    z = C.traces(subject); R = C.ref(subject)
    fs, a, t0, t1 = C.fs(subject), R["delay"], R["t0"], R["t1"]
    tr = traces(z)
    n = len(tr["face"]); t = C.times(subject, n)
    face_pos = C.pulse_of(subject, tr["face"])
    i0, i1 = int(np.searchsorted(t, t0 + a)), int(np.searchsorted(t, t1 + a))   # scored window, video samples
    f0 = dominant_hz(face_pos[i0:i1], fs)
    cnt = {"top": z["n_top"], "bottom": z["n_bottom"], "forehead": z["n_forehead"],
           "cheeks": z["n_cheek_left"] + z["n_cheek_right"]}
    beats = lambda x: C.beats_of(subject, x)
    rows = []
    for A, B in PAIRS:
        XA, XB = tr[A] / np.nanmean(tr[A], 0), tr[B] / np.nanmean(tr[B], 0)          # same mean colour, ~1
        amp = {k: np.std(bandpass(x[:, 1], fs)[i0:i1]) for k, x in (("A", XA), ("B", XB))}
        w0 = float(np.median(cnt[A] / np.maximum(cnt[A] + cnt[B], 1)))
        for m in METHODS:
            def sig(x):
                y = pulse(x, fs, m)
                return y if np.corrcoef(y, face_pos)[0, 1] >= 0 else -y
            L = xcorr_lag(narrow(sig(XA), fs, f0)[i0:i1], narrow(sig(XB), fs, f0)[i0:i1], fs)[0]   # + = A later
            XB_al = shift(XB, -L, fs); XB_db = shift(XB, L, fs)
            L_al = xcorr_lag(narrow(sig(XA), fs, f0)[i0:i1], narrow(sig(XB_al), fs, f0)[i0:i1], fs)[0]
            Bs = {"mix": XB, "aligned": XB_al, "double": XB_db}
            for dw in DWS:
                if dw >= 1.0:
                    w_hi, w_lo = 1.0, 0.0
                else:
                    c = float(np.clip(w0, dw / 2, 1 - dw / 2)); w_hi, w_lo = c + dw / 2, c - dw / 2
                share = lambda w: w * amp["A"] / (w * amp["A"] + (1 - w) * amp["B"])
                p_hi, p_lo = share(w_hi), share(w_lo)
                wm = 0.5 * (w_hi + w_lo)
                stat = {arm: C.score(beats(sig(wm * XA + (1 - wm) * Bs[arm])), R, with_offsets=True)
                        for arm in ("mix", "aligned", "double")}
                st = stat["mix"]                                                   # the static arm (HRV baseline)
                for P in PERIODS:
                    for xf in (0.0, XFADE):
                        w, hi = weights(t, fs, w_hi, w_lo, P, xf)
                        sw = np.arange(t[0] - t[0] % P + P, t[-1], P)               # switch times (camera clock)
                        base = dict(subject=subject, pair=f"{A}-{B}", method=m, dw=dw, w_hi=w_hi, w_lo=w_lo, period_s=P,
                                    xfade_s=xf, lag_ms=1000 * L, lag_after_align_ms=1000 * L_al, pulse_share_hi=p_hi,
                                    pulse_share_lo=p_lo, pred_effect_ms=1000 * (p_hi - p_lo) * L)
                        for arm in ARMS:
                            if arm.endswith("_static"):
                                sc = stat[arm[:-7]]
                            else:
                                x = w[:, None] * XA + (1 - w[:, None]) * Bs[arm]
                                sc = C.score(beats(sig(x)), R, with_offsets=True)
                            eff, jump = phase_stats(sc, a, t, hi, sw, xf)
                            r = dict(base, arm=arm, effect_ms=eff, jump_ms=jump, missed_pct=sc["missed_pct"])
                            for k in HRV:
                                r[f"d_{k}"] = sc[k] - st[k]
                            rows.append(r)
    return rows


def summarize(d):
    out = []
    for keys, g in d.groupby(["pair", "method", "dw", "period_s", "xfade_s", "arm"], sort=False):
        r = dict(zip(["pair", "method", "dw", "period_s", "xfade_s", "arm"], keys), n=len(g),
                 lag_median_ms=g.lag_ms.median(), pred_effect_ms=g.pred_effect_ms.median(),
                 effect_ms=g.effect_ms.median(), jump_ms=g.jump_ms.median())
        ok = g.dropna(subset=["effect_ms", "pred_effect_ms"])
        if len(ok) > 8 and ok.pred_effect_ms.std() > 0:
            r["slope_meas_vs_pred"] = float(np.polyfit(ok.pred_effect_ms, ok.effect_ms, 1)[0])
            r["r_meas_vs_pred"] = float(np.corrcoef(ok.pred_effect_ms, ok.effect_ms)[0, 1])
        for k in HRV:
            r[f"d_{k}"] = g[f"d_{k}"].median()
        out.append(r)
    return pd.DataFrame(out)


CONTRASTS = {   # name -> (arm weights): the per-video contrast is sum(weight * arm value)
    "switch": {"aligned": 1},
    "switch_did": {"aligned": 1, "aligned_static": -1},
    "timing": {"mix": 1, "aligned": -1},
    "timing_did": {"mix": 1, "aligned": -1, "aligned_static": 1},
    "timing_x2": {"double": 1, "aligned": -1},
    "timing_x2_did": {"double": 1, "double_static": -1, "aligned": -1, "aligned_static": 1},
    "static_align": {"aligned_static": 1},
}


def contrast_frames(d):
    """Per-video paired contrasts as long frames with the score column names, one per contrast type (CONTRASTS)."""
    key = ["subject", "pair", "method", "dw", "period_s", "xfade_s"]
    vals = [f"d_{k}" for k in HRV] + ["jump_ms"]
    w = d.pivot_table(index=key, columns="arm", values=vals, dropna=False)
    out = {}
    for name, cw in CONTRASTS.items():
        fr = pd.DataFrame({v[2:] if v.startswith("d_") else v: sum(c * w[(v, arm)] for arm, c in cw.items())
                           for v in vals}).reset_index()
        fr["contrast"] = name
        out[name] = fr
    return out


def contrasts(d):
    from scipy.stats import wilcoxon
    fr = contrast_frames(d)
    long = pd.concat(fr.values())
    keys = ["contrast", "pair", "method", "dw", "period_s", "xfade_s"]
    med = long.groupby(keys).median(numeric_only=True).reset_index()
    pv = []
    for name in ("timing", "timing_did", "switch_did", "timing_x2_did"):
        for k_, g in fr[name].groupby(keys[1:]):
            r = dict(zip(keys[1:], k_), contrast=name)
            for v in [c for c in g.columns if c not in keys and c not in ("subject", "contrast")]:
                x = g[v].dropna()
                r[f"p_{v}"] = float(wilcoxon(x).pvalue) if len(x) > 8 and np.any(x != 0) else np.nan
            pv.append(r)
    return med.merge(pd.DataFrame(pv), on=keys, how="left")


from report import GROUP_ORDER, BEAT_LABELS, SHORT, LEGEND, table  # noqa: E402




def report(d, s, c):
    pd.set_option("display.width", 330); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    print("Alignment check, |lag after aligning| median (ms):", round(float(d.lag_after_align_ms.abs().median()), 2))
    print(LEGEND)
    fr = contrast_frames(d)
    for pair in ["top-bottom", "forehead-cheeks"]:
        q = s[(s.pair == pair) & (s.xfade_s == 0)]
        print(f"\n=== {pair}: phase effect (ms) A-heavy minus B-heavy, abrupt switches; predicted vs measured per arm")
        pv = q.pivot_table(index=["method", "dw"], columns="arm", values="effect_ms").join(
            q[q.arm == "mix"].groupby(["method", "dw"])[["pred_effect_ms", "lag_median_ms", "slope_meas_vs_pred", "r_meas_vs_pred"]].median())
        print(pv[["lag_median_ms", "pred_effect_ms", "mix", "aligned", "double", "aligned_static", "slope_meas_vs_pred",
                  "r_meas_vs_pred"]].round(2).to_string())
        for name, lab in (("timing", "TIMING part, naive (mix - aligned)"),
                          ("timing_did", "TIMING part, diff-in-diff ((mix - static) - (aligned - aligned static))"),
                          ("timing_x2_did", "timing doubled, diff-in-diff"),
                          ("switch_did", "SWITCHING artefact (aligned - aligned static)"),
                          ("static_align", "static alignment difference (aligned static - static)")):
            g = fr[name]; g = g[(g.pair == pair) & (g.dw == 1.0)]
            print(f"\n=== {pair}, complete switch (dw = 1): {lab}, median over videos")
            print(table(g, ["method", "xfade_s", "period_s"]).to_string())


def main(reuse=False):
    if reuse and (RES / "e3_per_video.csv").exists():
        d = pd.read_csv(RES / "e3_per_video.csv")
    else:
        with Pool(C.WORKERS) as pool:
            res = pool.map(work, C.subjects(), chunksize=1)
        d = pd.DataFrame([r for a in res for r in a])
        d.to_csv(RES / "e3_per_video.csv", index=False)
    s = summarize(d)
    s.to_csv(RES / "e3_summary.csv", index=False)
    c = contrasts(d)
    c.to_csv(RES / "e3_contrasts.csv", index=False)
    report(d, s, c)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main(reuse="--reuse" in sys.argv)
