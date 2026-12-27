"""E4 mechanism check: is the full face's extra damage under PARTIAL light caused by mixing zones of different skin
colour (chromaticity)?

Hypothesis: a light gain g on one zone changes that zone's weight in the face mixture; if the zones differ in colour
(R:G:B proportions), the mixture's normalised colour then changes unequally across channels (not along [1,1,1]), which
POS's projection cannot cancel.
Tests (POS, ideal camera, +100% light, abrupt, every 1 and 2 s on the camera clock; scenarios upper and lower; 50 videos;
standard scoring via C.score, full beat + HRV metric set):
  1. control "face_samecolour": every zone trace rescaled per channel so its mean colour equals the face's mean colour
     (identical chromaticity AND brightness, pulse untouched), then the same light and mixing. If the hypothesis holds,
     the damage drops to the uniform-light level. (Equalising per channel changes both chromaticity and brightness;
     e4_mechanism.py splits the two.)
  2. dose-response: per video, the face's damage vs the chromaticity distance between the lit zones and the rest
     (Euclidean distance of mean (r, g) chromaticity, r = R/(R+G+B), g = G/(R+G+B)); Spearman correlation.
  3. the channel-unequal step itself: the size of the light-on/off step of the face mixture's normalised colour
     projected onto POS's plane (component orthogonal to [1,1,1]), with natural vs equalised colours.
Output: results/e4_colour_check.csv
Run from studies/followup_hrv:  python e4_colour_check.py
"""
from __future__ import annotations
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import common as C
from rppg.methods import pulse
from e4_light import load, polarity_to, schedule, mix, GAMMA


def work(subject):
    zt, n, face_pos, fs, t, R = load(subject)
    allk = list(zt)
    face0 = mix(zt, allk); fmean = np.nanmean(face0, 0)
    zt_same = {k: (x / np.nanmean(x, 0) * fmean, nn) for k, (x, nn) in zt.items()}
    orient_face = polarity_to(face_pos)

    def sc(x):
        return C.score(C.beats_of(subject, orient_face(pulse(x, fs, "pos"))), R)

    def chroma(x):
        m = np.nanmean(x, 0); return m[:2] / m.sum()
    rows = []
    base = {"natural": sc(face0), "samecolour": sc(mix(zt_same, allk))}
    for scen in ("upper", "lower"):
        lit = [k for k in allk if k[0] == scen]; rest = [k for k in allk if k[0] != scen]
        dist = float(np.linalg.norm(chroma(mix(zt, lit)) - chroma(mix(zt, rest))))
        for P in (1.0, 2.0):
            on, hi = schedule(t, P, 0.0)
            g = {k: ((1 + 1.0 * on) if k in lit else np.ones(n))[:, None] ** (1 / GAMMA) * np.ones((1, 3)) for k in allk}
            for name, zz in (("natural", zt), ("samecolour", zt_same)):
                x = mix(zz, allk, g)
                s_ = sc(x)
                # channel-unequal step: normalised colour, component orthogonal to [1,1,1], light on minus off
                cn = x / np.nanmean(x, 0); u = np.ones(3) / np.sqrt(3)
                orth = cn - (cn @ u)[:, None] * u[None, :]
                step = float(np.linalg.norm(np.nanmean(orth[hi], 0) - np.nanmean(orth[~hi], 0)))
                rows.append(dict(subject=subject, scenario=scen, period_s=P, colours=name, chroma_dist=dist, orth_step=step,
                                 **{f"d_{k}": s_[k] - base[name][k] for k in C.DELTA_KEYS}))
    print(subject, "done", flush=True)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    with Pool(C.WORKERS) as pool:
        res = pool.map(work, C.subjects(), chunksize=1)
    d = pd.DataFrame([r for a in res for r in a]); d.to_csv(C.RES / "e4_colour_check.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = ["d_missed_pct", "d_extra_pct", "d_ibi_mae_ms", "d_ibi_rms_ms", "d_timing_sd_ms", "d_hr_bias", "d_sdnn_bias",
            "d_sd2_bias", "d_rmssd_bias", "d_pnn50_bias", "d_pnn20_bias", "d_sd1_bias", "d_sd1_sd2_bias", "d_hf_ln_bias", "orth_step"]
    print("Median change vs unperturbed (POS, +100% light, abrupt):")
    print(d.groupby(["scenario", "period_s", "colours"])[cols].median().round(4).to_string())
    print("\nPaired natural - samecolour (median, Wilcoxon p):")
    for (sc_, P), g in d.groupby(["scenario", "period_s"]):
        w = g.pivot(index="subject", columns="colours", values="d_rmssd_bias"); x = (w.natural - w.samecolour).dropna()
        w2 = g.pivot(index="subject", columns="colours", values="d_ibi_rms_ms"); x2 = (w2.natural - w2.samecolour).dropna()
        print(f"  {sc_:6s} every {P:g} s: RMSSD {x.median():+.2f} ms (p={wilcoxon(x).pvalue:.3g}), IBI {x2.median():+.2f} ms (p={wilcoxon(x2).pvalue:.3g})")
    print("\nDose-response (natural colours): Spearman of face damage vs chromaticity distance lit zone vs rest")
    for (sc_, P), g in d[d.colours == "natural"].groupby(["scenario", "period_s"]):
        print(f"  {sc_:6s} every {P:g} s: RMSSD rho={spearmanr(g.chroma_dist, g.d_rmssd_bias, nan_policy='omit')[0]:.2f} "
              f"(p={spearmanr(g.chroma_dist, g.d_rmssd_bias, nan_policy='omit')[1]:.3g}); orth-step rho={spearmanr(g.chroma_dist, g.orth_step)[0]:.2f}; "
              f"RMSSD vs orth-step rho={spearmanr(g.orth_step, g.d_rmssd_bias, nan_policy='omit')[0]:.2f} "
              f"(p={spearmanr(g.orth_step, g.d_rmssd_bias, nan_policy='omit')[1]:.3g})")
