"""E0f: the published HR-centred / adaptive filters for rPPG HRV on the PPG + ECG bench. What does each one remove
from TRUE heart-rate variability, and do ectopic beats and AF survive?

  python e0f_published_methods.py [vitaldb] [mimic] [ecg] [report]   -> results/e0f/

HOW THIS WAS MADE
  Same bench, noise levels, seeds, exclusions and scoring as E0b-real and E0e; only the method list changes:
    [VitalDB / MIMIC finger PPG] -> 30 Hz + white noise (clean | ubfc_median | ubfc_worst, calibrated on UBFC interval
    error) -> standard 0.7-3.5 Hz pulse -> METHOD (below) -> beats (MSPTDfast; peak and mid-upslope)
      vs the ECG-anchored pulse truth (e0b_real: missed/extra, interval error, ectopic found + prematurity kept,
      AF nRMSSD and AF flag) and vs the ECG beats (e0e: full HRV set per 2-min window, "closer to the ECG than the
      standard" share).
  Methods: standard, fixed_0.5 and smooth_med3 (references from E0) and the published ones, reimplemented in
  published_methods.py: gudi (Gudi 2020, 0.47 Hz running band), hrvcam (Pai 2021, adaptive band, without DESA),
  he_19 / he_snr (He 2021, CWT band Fmax(1 +- p), p = 19 % or by maximum SNR), naito_hr (Naito 2026 HR-guided band).
  DESIGN CHOICES: the reimplementation details listed in published_methods.py (window hops, FIR design, CWT wavelet,
    the extra he_19 variant, Chebyshev stop-band), beats from the filtered pulse instead of HRVCam's DESA, the
    standard NN cleaning applied to every method (Gudi's 1-SD rule not used).
  REPRODUCE: python studies/followup_hrv/e0f_published_methods.py
  LIMITS: reimplementations from the papers' text, not the authors' code; monitor finger PPG with white noise, not a
    face video; the input is already band-passed 0.7-3.5 Hz, so methods wider than that cannot widen it.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker: the 6 workers with
    os.environ.setdefault(_v, "1")                                         # all-core BLAS ran ~20x slower (27 Oct)
import json
import sys
import numpy as np
import pandas as pd

import common as C
import timing_methods as TM
import e0b_real as E
import e0e_ecg_reference as EE

PUB = ["standard", "fixed_0.5", "smooth_med3", "gudi", "hrvcam", "he_19", "he_snr", "naito_hr"]
OUT = C.RES / "e0f"
_LEVELS_FILE = E.OUT / "noise_levels.json"                  # the calibrated noise levels of E0b-real, unchanged

# module-level overrides: they also run in every spawned worker, which re-imports this module
TM.METHODS = PUB
EE.METHODS = PUB
E.OUT = OUT
EE.OUT = OUT / "ecg"
E.levels = lambda: E.add_face(json.loads(_LEVELS_FILE.read_text()))   # + real face noise
E.WORKERS = EE.WORKERS = int(os.environ.get("RPPG_WORKERS", 12))


def report():
    """One compact table per question, peak fiducial, from the saved CSVs."""
    lines = []
    say = lambda *a: (print(*a, flush=True), lines.append(" ".join(str(x) for x in a)))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    order = [m for m in PUB]
    w = pd.read_csv(OUT / "ecg" / "windows.csv")
    w = w[w.fiducial.isin(["peak", "-"])]
    for grp in ["VitalDB sinus (NN)", "MIMIC non-AF", "MIMIC AF"]:
        g = w[w.group == grp]
        if g.empty:
            continue
        say(f"\n=== {grp}: median signed RMSSD error vs ECG (ms) | median |error| | SDNN error | pNN50 error")
        rows = {}
        pt = g[g.method == "pulse_truth"]
        rows["perfect PPG"] = dict(clean=pt.rmssd_err.median())
        for lvl in E.LEVELS:
            for m in order:
                s = g[(g.method == m) & (g.level == lvl)]
                rows.setdefault(m, {})[lvl] = s.rmssd_err.median()
                rows[m][lvl + " |e|"] = s.rmssd_err.abs().median()
                rows[m][lvl + " sdnn"] = s.sdnn_err.median()
                rows[m][lvl + " pnn50"] = s.pnn50_err.median()
        say(pd.DataFrame(rows).T.round(1).to_string())
    cl = pd.read_csv(OUT / "ecg" / "closer_to_ecg.csv")
    cl = cl[(cl.fiducial == "peak") & (cl.metric == "rmssd")]
    say("\n=== % of windows where the method's RMSSD is closer to the ECG than the standard's (peak)")
    say(cl.pivot_table(index="method", columns=["group", "level"], values="closer_to_ecg_pct").reindex(order).round(0).to_string())
    e = pd.read_csv(OUT / "vitaldb_ectopics.csv")
    say("\n=== VitalDB isolated ectopics: share found / median prematurity kept (peak)")
    e = e[e.fiducial == "peak"]
    say(e.pivot_table(index="method", columns=["kind", "level"], values="found", aggfunc="mean").reindex(order).round(2).to_string())
    say(e.pivot_table(index="method", columns=["kind", "level"], values="kept", aggfunc="median").reindex(order).round(2).to_string())
    say("prematurity kept among the ectopics that were found (median)")
    say(e[e.found].pivot_table(index="method", columns=["kind", "level"], values="kept", aggfunc="median").reindex(order).round(2).to_string())
    h = pd.read_csv(OUT / "mimic_hrv_windows.csv")
    h = h[h.fiducial == "peak"].assign(flag=lambda z: z.nrmssd_est > 0.10)
    say("\n=== MIMIC AF: median nRMSSD (true %.3f) | AF windows flagged | non-AF windows flagged (nRMSSD > 0.10)"
        % h[h.af & (h.level == "clean") & (h.method == "standard")].nrmssd_true.median())
    t = pd.DataFrame({lvl: h[h.af & (h.level == lvl)].groupby("method").nrmssd_est.median() for lvl in E.LEVELS})
    t = t.join(pd.DataFrame({lvl + " sens": h[h.af & (h.level == lvl)].groupby("method").flag.mean() for lvl in E.LEVELS}))
    t = t.join(pd.DataFrame({lvl + " FP": h[~h.af & (h.level == lvl)].groupby("method").flag.mean() for lvl in E.LEVELS}))
    say(t.reindex(order).round(3).to_string())
    b = pd.read_csv(OUT / "vitaldb_beats.csv")
    say("\n=== VitalDB interval error RMS (ms, median over cases), peak")
    say(b[b.fiducial == "peak"].pivot_table(index="method", columns="level", values="ibi_rms_ms", aggfunc="median")[E.LEVELS].reindex(order).round(1).to_string())
    (OUT / "e0f_report.log").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    (OUT / "ecg").mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["vitaldb", "mimic", "ecg", "report"]
    if "vitaldb" in parts:
        E.vitaldb()
    if "mimic" in parts:
        E.mimic()
    (OUT / ("e0f_" + "_".join(p for p in parts if p in ("vitaldb", "mimic")) + ".log")).write_text("\n".join(E.LOG), encoding="utf-8")
    if "ecg" in parts:
        EE.main()
    if "report" in parts:
        report()
