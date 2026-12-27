"""E4 summary: per scenario, change vs unperturbed for the full face, the lag-aligned face and single regions (median
over videos), the paired timing part (face - face_aligned) with Wilcoxon p, and the composition actually produced.
Input: results/e4_per_video.csv (e4_light.py; scored with the standard pipeline: camera clock, optimal matcher at
0.15 s, extra beats in the scored window, exclusions on both sides).
Output: results/e4_summary.csv, results/e4_timing.csv
Run from studies/followup_hrv:  python e4_summary.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C
from e4_light import table, LEGEND

if __name__ == "__main__":
    d = pd.read_csv(C.RES / "e4_per_video.csv")
    keys = [k for k in C.DELTA_KEYS if k in d.columns]
    grp = ["method", "camera", "scenario", "A", "period_s", "xfade_s", "signal"]
    s = d.groupby(grp)[keys + ["d_upper_pulse_share"]].median().reset_index()
    s.to_csv(C.RES / "e4_summary.csv", index=False)
    # paired timing part
    k2 = ["subject"] + grp[:-1]
    w = d.pivot_table(index=k2, columns="signal", values=keys)
    rows = []
    for g, sub in w.groupby(level=[1, 2, 3, 4, 5, 6]):
        r = dict(zip(grp[:-1], g))
        for k in keys:
            x = (sub[(k, "face")] - sub[(k, "face_aligned")]).dropna()
            r[k] = float(x.median()); r[f"p_{k}"] = float(wilcoxon(x).pvalue) if len(x) > 8 and np.any(x != 0) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(C.RES / "e4_timing.csv", index=False)
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    print(LEGEND)
    for m in ["pos", "chrom"]:
        q = d[(d.method == m) & (d.A == 1.0) & (d.period_s == 2.0) & (d.camera == "ideal")]
        for xf in (0.0, 1.0):
            print(f"\n=== {m.upper()}, light +100%, every 2 s, {'abrupt' if xf == 0 else '1 s fade'}, ideal camera: change vs unperturbed")
            print(table(q[q.xfade_s == xf], ["scenario", "signal"]).to_string())
    print("\n=== Timing part (face - face_aligned), POS, ideal camera, abrupt; median and p")
    q = t[(t.method == "pos") & (t.camera == "ideal") & (t.xfade_s == 0.0)]
    print(q.set_index(["scenario", "A", "period_s"])[["ibi_rms_ms", "rmssd_bias", "pnn50_bias", "pnn20_bias", "sd1_bias", "sdnn_bias",
                                                     "sd2_bias", "hr_bias", "p_ibi_rms_ms", "p_rmssd_bias"]].round(3).to_string())
    print("\n=== Composition produced: change of the upper zones' pulse share, light on - off (median over videos, POS, ideal)")
    print(d[(d.method == "pos") & (d.camera == "ideal") & (d.signal == "face") & (d.xfade_s == 0)].groupby(["scenario", "A"]).d_upper_pulse_share.median().round(3).unstack().to_string())
    print("\n=== Auto-exposure vs ideal, POS, face, +100%, every 2 s, abrupt: RMSSD bias change")
    print(s[(s.method == "pos") & (s.signal == "face") & (s.A == 1.0) & (s.period_s == 2.0) & (s.xfade_s == 0)].pivot(index="scenario", columns="camera", values="rmssd_bias").round(1).to_string())
    print("\n=== All four methods, face, +100%, every 2 s, abrupt, ideal: RMSSD / IBI change")
    print(s[(s.signal == "face") & (s.A == 1.0) & (s.period_s == 2.0) & (s.xfade_s == 0) & (s.camera == "ideal")].pivot(index="scenario", columns="method", values=["rmssd_bias", "ibi_rms_ms"]).round(1).to_string())
