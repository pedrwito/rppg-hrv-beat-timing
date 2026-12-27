"""E0e: when a timing method changes the HRV of a real PPG, is the change error removed or real variability lost?
The ECG is the reference.

  python e0e_ecg_reference.py        -> results/e0e/{windows.csv, summary.csv, e0e.log}

HOW THIS WAS MADE
  [ECG beats: VitalDB annotated R-peaks | MIMIC neurokit2 R-peaks]      = HRV TRUTH (heart-rate variability)
  [finger PPG] -> ECG-anchored pulses (e0b_real.anchored_pulses)          = the PPG's own pulse times (pulse-rate
                                                                            variability, PRV: HRV + pulse-transit
                                                                            variability)
              -> signal level: clean (finger at 30 Hz) | ubfc_median | ubfc_worst (white noise giving UBFC's interval
                 error; e0b_real.camera, same seeds)
              -> 9 timing methods x 2 fiducials (timing_methods.py), constant offset removed (e0b_real.run_method)
              -> beat times moved to ECG time (minus the record's ECG-to-PPG delay D)
  Per 2-min window (>= 40 usable ECG intervals), full HRV set from:
     ECG beats (truth) | anchored PPG pulses ("pulse_truth": what a perfect PPG detector gives) | each method
  Errors vs the ECG: err_k = metric_k(method) - metric_k(ECG). The question per method:
     |err| smaller than the standard method's |err| -> what the filter removed was mostly error;
     larger -> it removed real variability (or added error).
  Groups: VitalDB sinus (NN): every interval touching an ECG-labelled ectopic beat (from the beat before to the beat
  after) is excluded on BOTH sides, so ECG and PPG are compared on normal-to-normal intervals only (the ECG counts
  ectopic beats that often have no pulse; E0b-real covers the ectopics themselves); standard NN cleaning on top.
  MIMIC non-AF (cleaned); MIMIC AF (raw intervals: the 20 % rule would delete AF itself; the ECG still counts beats
  without a pulse, which the "pulse_truth" row shows as the floor any PPG method has). Exclusions and windows as in e0b_real (ECG-time exclusions = PPG-time minus D).
 DESIGN CHOICES: ECG beats from the VitalDB annotation (N/S/V, all kept as beats) and neurokit2 for
  MIMIC; 2-min windows; the same exclusions, noise levels and seeds as E0b-real.
  REPRODUCE: python studies/followup_hrv/e0e_ecg_reference.py
  LIMITS: monitor PPG with white noise, not a face video; MIMIC R-peaks are detector output; in AF the ECG-PPG pairing
  includes beats without a pulse (pulse deficit), which no PPG method can see.
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

import common as C
import timing_methods as TM
import e0b_real as E
from rppg import hrv as H

OUT = C.RES / "e0e"
KEYS = H.HRV_KEYS
METHODS = TM.METHODS + ["fixed_1.5"]          # every band of E0
WORKERS = 6
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


MIN_NN = 40
CONFIRMED = False           # D64 (set by e0i_paper_tables): also score each method on confirmed intervals only, i.e.
                            # without the intervals within PAD of a reference pulse it missed or of a beat it added
                            # (one-to-one matching, 0.15 s); the ECG reference is computed on the same intervals.
                            # Rows then carry scoring = "all" | "confirmed".
PAD = 0.6


def windows(t0, t1, excl, beats):
    """2-min windows holding at least MIN_NN ECG intervals that touch no exclusion (heavy ectopy leaves gaps)."""
    out = []
    b = np.asarray(beats, float)
    for w0 in np.arange(t0, t1 - E.WIN_S + 1e-9, E.WIN_S):
        w1 = w0 + E.WIN_S
        bb = b[(b >= w0) & (b < w1)]
        if len(bb) < 2:
            continue
        a_, c_ = bb[:-1], bb[1:]
        ok = np.ones(len(a_), bool)
        for g0, g1 in excl:
            ok &= ~((a_ <= g1) & (c_ >= g0))
        if ok.sum() >= MIN_NN:
            out.append((w0, w1))
    return out


def hrv_set(b, excl, clean):
    h = H.hrv(b, excl, clean=clean)
    out = {k: h[k] for k in KEYS}
    out["n_nn"] = h["n_nn"]
    raw = H.hrv(b, excl, clean=False)
    out["rmssd_raw"] = raw["rmssd"]
    out["nrmssd_raw"] = raw["rmssd"] / (60000 / raw["hr"]) if np.isfinite(raw["hr"]) and raw["hr"] > 0 else np.nan
    return out


def evaluate(group, name, r_t, P, pleth, fs, excl_ppg, pres, lv, seed_key, clean, extra_excl=()):
    """Rows per window x (truth | pulse_truth | method x fiducial x level)."""
    D = float(P["delay"])
    excl = sorted([(a - D, b - D) for a, b in excl_ppg] + list(extra_excl))     # ECG time
    ecg_b = np.asarray(r_t, float)
    t0, t1 = ecg_b.min() + 2, ecg_b.max() - 2
    wins = windows(t0, t1, excl, ecg_b)
    if not wins:
        return []
    series = {("ecg", "-", "-"): ecg_b}; zones = {}
    for fid in TM.FIDUCIALS:
        use = pres & np.isfinite(P[fid])
        series[("pulse_truth", fid, "-")] = P[fid][use] - D
    for level in E.LEVELS:
        x = E.camera(pleth, fs, lv[level], E.seed_of(seed_key, level), np.asarray(r_t, float) + D)
        for fid in TM.FIDUCIALS:
            use = pres & np.isfinite(P[fid])
            truth = P[fid][use]
            for m in METHODS:
                bt, det = E.run_method(x, truth, m, fid, excl_ppg)
                series[(m, fid, level)] = bt - D
                if CONFIRMED:
                    from rppg import match
                    tr = truth[~H.in_intervals(truth, excl_ppg)]; dv = det[~H.in_intervals(det, excl_ppg)]
                    c, v, pr = match.match(tr, dv, 0.15)
                    cm = np.zeros(len(c), bool); vm = np.zeros(len(v), bool); cm[pr[:, 0]] = True; vm[pr[:, 1]] = True
                    zones[(m, fid, level)] = E.merge_intervals(list(excl) + [(t - D - PAD, t - D + PAD) for t in np.r_[c[~cm], v[~vm]]])
    rows = []
    for w0, w1 in wins:
        ecg_w = ecg_b[(ecg_b >= w0) & (ecg_b < w1)]
        ref = hrv_set(ecg_w, excl, clean)
        for (m, fid, level), b in series.items():
            if m == "ecg":
                continue
            for scoring in (("all", "confirmed") if CONFIRMED and (m, fid, level) in zones else ("all",)):
                ex = excl if scoring == "all" else zones[(m, fid, level)]
                rf = ref if scoring == "all" else hrv_set(ecg_w, ex, clean)
                if scoring == "confirmed" and rf["n_nn"] < MIN_NN:
                    continue
                est = hrv_set(b[(b >= w0) & (b < w1)], ex, clean)
                row = dict(group=group, record=name, w0=w0, method=m, fiducial=fid, level=level)
                if CONFIRMED:
                    row["scoring"] = scoring
                for k in list(KEYS) + ["rmssd_raw", "nrmssd_raw"]:
                    row[f"{k}_ecg"] = rf[k]; row[f"{k}"] = est[k]; row[f"{k}_err"] = est[k] - rf[k]
                rows.append(row)
    return rows


def vdb_job(args):
    case, lv = args
    try:
        ecg, pleth, a = E.vdb_load(case)
        kind = a.beat_type.map(E.KIND).values; r_t = a.t.values
        P = E.anchored_pulses(r_t, kind, pleth, E.FS_SRC)
        rok = a.rhythm_label.isin(E.OK_RHYTHMS).values & ~a.bad_signal_quality.astype(bool).values & (kind != 3)
        ok = rok & ((kind != 0) | P["present"])
        excl = E.exclusions(r_t + P["delay"], kind, ok)
        pres = P["present"] & rok
        if pres.sum() < E.MIN_PULSES or P["delay_share"] < E.MIN_ALIGN:
            return []
        ect = [(r_t[i - 1] + 0.05, r_t[i + 1] - 0.05) for i in np.flatnonzero((kind == 1) | (kind == 2)) if 0 < i < len(r_t) - 1]
        return evaluate("VitalDB sinus (NN)", str(case), r_t, P, pleth, E.FS_SRC, excl, pres, lv, case, True, ect)
    except Exception as e:
        print("VitalDB", case, "failed:", e, flush=True); return []


def mimic_job(args):
    path, af, lv = args
    name = Path(path).name
    try:
        ecg, ppg, fs = E.mimic_load(path)
        r_t = E.ecg_r_peaks(ecg, fs); kind = np.zeros(len(r_t), int)
        P = E.anchored_pulses(r_t, kind, ppg, fs)
        keep_all = af and E.AF_ALL_BEATS
        ok = P["present"] if not keep_all else np.ones(len(r_t), bool)
        excl = E.exclusions(r_t + P["delay"], kind, ok, gaps=2.5 if not keep_all else 3.0)
        if P["present"].sum() < E.MIN_PULSES or P["delay_share"] < E.MIN_ALIGN:
            return []
        return evaluate("MIMIC AF" if af else "MIMIC non-AF", name, r_t, P, ppg, fs, excl, P["present"], lv, name, not af)
    except Exception as e:
        print("MIMIC", name, "failed:", e, flush=True); return []


def summarise(d):
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    keys = list(KEYS) + ["rmssd_raw", "nrmssd_raw"]
    g = d.groupby(["group", "level", "method", "fiducial"])
    summ = g[[f"{k}_err" for k in keys]].median()
    for k in keys:
        summ[f"{k}_abs_err"] = g[f"{k}_err"].apply(lambda v: np.nanmedian(np.abs(v)))
    summ["n_windows"] = g.size()
    summ = summ.reset_index(); summ.to_csv(OUT / "summary.csv", index=False)
    ecg_vals = d[(d.method == "pulse_truth") & (d.fiducial == "peak")].groupby("group")[[f"{k}_ecg" for k in keys]].median()
    say("\nECG reference values (median of windows):\n" + ecg_vals.round(2).to_string())
    for grp in d.group.unique():
        say(f"\n=== {grp}: median |error vs ECG| (and median signed error), peak fiducial")
        q = summ[(summ.group == grp) & (summ.fiducial.isin(["peak", "-"]))]
        q = q.assign(col=np.where(q.method == "pulse_truth", "pulse_truth (perfect PPG)", q.method + " | " + q.level))
        cols = ["rmssd_abs_err", "rmssd_err", "sdnn_abs_err", "sdnn_err", "pnn50_err", "sd1_sd2_err", "hr_err", "rmssd_raw_err", "nrmssd_raw_err"]
        order = ["pulse_truth (perfect PPG)"] + [f"{m} | {l}" for l in E.LEVELS for m in METHODS]
        say(q.set_index("col").reindex(order)[cols].round(2).to_string())
    # was the removed variability error? per window, compare |err| of each band method with the standard (same level)
    rows = []
    for (grp, lvl, fid), sub in d[d.method != "pulse_truth"].groupby(["group", "level", "fiducial"]):
        base = sub[sub.method == "standard"].set_index(["record", "w0"])
        for m in METHODS:
            if m == "standard":
                continue
            s = sub[sub.method == m].set_index(["record", "w0"])
            for k in ("rmssd", "sdnn", "rmssd_raw", "nrmssd_raw"):
                a_ = (base[f"{k}_err"].abs() - s[f"{k}_err"].abs()).dropna()
                rows.append(dict(group=grp, level=lvl, fiducial=fid, method=m, metric=k, n=len(a_),
                                 closer_to_ecg_pct=100 * float((a_ > 0).mean()) if len(a_) else np.nan,
                                 median_gain_ms=float(a_.median()) if len(a_) else np.nan))
    cl = pd.DataFrame(rows); cl.to_csv(OUT / "closer_to_ecg.csv", index=False)
    for grp in d.group.unique():
        say(f"\n=== {grp}: % of windows where the method's {('RMSSD')} is CLOSER to the ECG than the standard's (peak)")
        q = cl[(cl.group == grp) & (cl.fiducial == "peak") & (cl.metric.isin(["rmssd", "rmssd_raw"] if "AF" in grp and "non" not in grp else ["rmssd"]))]
        say(q.pivot_table(index="method", columns=["metric", "level"], values=["closer_to_ecg_pct", "median_gain_ms"]).round(1).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lv = E.levels()
    d0, s, v = E.vdb_cases()
    jobs_v = [(c, lv) for c in s + v]
    jobs_m = [(p, af, lv) for p, af in E.mimic_records()]
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.map(vdb_job, jobs_v) for r in rs]
        rows += [r for rs in pool.map(mimic_job, jobs_m) for r in rs]
    d = pd.DataFrame(rows); d.to_csv(OUT / "windows.csv", index=False)
    say("windows:", d[d.method == "pulse_truth"].groupby("group").record.agg(["nunique", "size"]).to_string())
    summarise(d)
    (OUT / "e0e.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
