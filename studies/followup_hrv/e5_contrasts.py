"""E5 paired contrasts per video (classical methods: e5_per_video.csv; deep-learning models: e5_dl_per_video.csv).
  classical: timing = method - aligned;  switching cost = method - frozen;  fix by cross-fade = method - smooth
  deep learning: timing = method - aligned_video;  attention movement cost = method - frozen_attn
Median over videos and Wilcoxon p for each metric of the standard set (every beat metric of rppg.score and every HRV
bias). The static fusion control is labelled tile_chrom_fusion (li_static before the port).
Output: results/e5_contrasts.csv (and e5_dl_contrasts.csv when e5_dl_per_video.csv exists).
Run from studies/followup_hrv:  python e5_contrasts.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C
from e5_run import table

RES = C.RES


def contrasts(d, pairs):
    out = []
    keys = [k for k in C.DELTA_KEYS if k in d.columns]
    for m, g in d.groupby("method"):
        w = g.pivot_table(index="subject", columns="variant", values=keys)
        for name, (a, b) in pairs.items():
            if (keys[0], a) not in w or (keys[0], b) not in w:
                continue
            diff = pd.DataFrame({k: w[(k, a)] - w[(k, b)] for k in keys})
            r = dict(method=m, contrast=name, n=int(diff.notna().all(1).sum()))
            for k in keys:
                x = diff[k].dropna()
                r[k] = float(x.median()) if len(x) else np.nan
                r[f"p_{k}"] = float(wilcoxon(x).pvalue) if len(x) > 8 and np.any(x != 0) else np.nan
            out.append(r)
    return pd.DataFrame(out)


def show(c, title):
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 40)
    print(title)
    print(table(c, ["contrast", "method"]).to_string())
    pc = [f"p_{k}" for k in ("ibi_rms_ms", "hr_bias", "sdnn_bias", "sd2_bias", "rmssd_bias", "pnn50_bias", "pnn20_bias",
                             "sd1_bias", "sd1_sd2_bias", "hf_ln_bias") if f"p_{k}" in c.columns]
    print(c.set_index(["contrast", "method"])[pc].round(3).to_string(), "\n")


if __name__ == "__main__":
    d = pd.read_csv(RES / "e5_per_video.csv")
    c = contrasts(d, {"timing (method - aligned)": ("method", "aligned"), "switching (method - frozen)": ("method", "frozen"),
                      "cross-fade fix (method - smooth)": ("method", "smooth")})
    c.to_csv(RES / "e5_contrasts.csv", index=False)
    show(c, "CLASSICAL METHODS: paired per-video differences, median over 50 videos")
    p = RES / "e5_dl_per_video.csv"
    if p.exists():
        d2 = pd.read_csv(p)
        c2 = contrasts(d2, {"timing (method - aligned_video)": ("method", "aligned_video"),
                            "attention movement (method - frozen_attn)": ("method", "frozen_attn")})
        c2.to_csv(RES / "e5_dl_contrasts.csv", index=False)
        show(c2, "DEEP LEARNING: paired per-video differences")
