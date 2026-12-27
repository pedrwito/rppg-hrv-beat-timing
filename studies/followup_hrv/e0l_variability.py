"""E0l (1 Dec 2026): does the error of the narrow bands depend on how variable the person is, inside one dataset?
And: what does the mid-upslope point add to each band? Both from outputs of E0i; nothing is run on the signals.

How this was made
    [results/e0i/ecg/windows.csv] VitalDB sinus (NN), 2-min windows, clean, confirmed
        -> variability of each patient = median over windows of the RMSSD of the ECG (scoring "all": same for every method)
        -> groups fixed before looking: < 10, 10-20, >= 20 ms  (20 ms = about the median of the MIMIC non-AF patients, 19.4)
        -> error against the ECG per patient (median over windows) -> median over patients, 95 % CI (bootstrap of patients)
        -> slope of the error on the ECG value (Theil-Sen over patients), 95 % CI (bootstrap of patients)
        -> the same by window (each 2-min window is grouped by its own ECG RMSSD; patients resampled as clusters)
    [results/e0i/ubfc_per_recording.csv] UBFC, face minus finger, recordings grouped in thirds of the finger RMSSD + slope
    [results/e0i/ecg/windows.csv] MIMIC AF, raw nRMSSD method / ECG per window -> kept per patient, peak and mid-upslope
  Why       a reader pointed out that "patients with higher variability" rests on 14 MIMIC patients, so the dataset and
            the variability are confounded; inside VitalDB the monitor, the patients and the ECG labels are the same.
            Windows of the same patient are not independent, so cutting the recordings adds precision per patient but no
            patients: hence the bootstrap over patients also in the window version.
  DESIGN CHOICES: the groups, Theil-Sen, thirds on UBFC, the bootstrap (2000, as E0i), nRMSSD against the ECG.
  REPRODUCE: python studies/followup_hrv/e0l_variability.py   (repository root) Output: studies/followup_hrv/results/e0l/*.csv, e0l.log
  LIMITS: VitalDB patients are anaesthetised (few above 20 ms); the ECG RMSSD is also part of the error (error = method -
    ECG), so noise in it alone makes the slope a little negative for EVERY method: compare methods, not slopes with 0;
    high RMSSD in a window can be unlabelled ectopy. UBFC: the reference is the finger PPG.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import theilslopes
HERE = Path(__file__).resolve().parent; RES = HERE / "results/e0i"; OUT = HERE / "results/e0l"; OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["standard", "fixed_1.5", "fixed_1.0", "fixed_0.75", "fixed_0.5", "fixed_0.3", "gudi", "hrvcam", "he_19", "naito_hr"]
KEYS = ["hr", "sdnn", "sd2", "rmssd", "pnn50", "pnn20", "sd1", "sd1_sd2"]
EDGES, NAMES = [-1, 10, 20, 1e9], ["<10", "10-20", ">=20"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def boot(v, fn=np.median, n=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan, np.nan
    b = fn(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))], axis=1); return tuple(np.percentile(b, [2.5, 97.5]))


def slope(x, y, n=500):
    ok = np.isfinite(x) & np.isfinite(y); x, y = np.asarray(x)[ok], np.asarray(y)[ok]; r = np.random.default_rng(0)
    s = theilslopes(y, x)[0]; b = []
    for _ in range(n):
        i = r.integers(0, len(x), len(x)); b.append(theilslopes(y[i], x[i])[0])
    return s, *np.percentile(b, [2.5, 97.5])


w = pd.read_csv(RES / "ecg/windows.csv", dtype={"record": str}, low_memory=False); w = w[w.level.isin(["clean"]) & w.method.isin(METHODS)]
v = w[w.group == "VitalDB sinus (NN)"]
ref = v[(v.method == "standard") & (v.fiducial == "peak") & (v.scoring == "all")]
var_p = ref.groupby("record").rmssd_ecg.median(); grp_p = pd.cut(var_p, EDGES, labels=NAMES, right=False)
var_w = ref.set_index(["record", "w0"]).rmssd_ecg; grp_w = pd.cut(var_w, EDGES, labels=NAMES, right=False)
say("patients per group (ECG RMSSD, ms):", grp_p.value_counts().reindex(NAMES).to_dict(), "| windows:", grp_w.value_counts().reindex(NAMES).to_dict(),
    "| patients with a window in the group:", {n: grp_w[grp_w == n].index.get_level_values(0).nunique() for n in NAMES})
q = v[v.scoring == "confirmed"]; rows, rw, rs = [], [], []
for (m, f), g in q.groupby(["method", "fiducial"]):
    for k in KEYS:
        per = g.groupby("record")[f"{k}_err"].median(); tr = g.groupby("record")[f"{k}_ecg"].median()
        for n in NAMES:
            z = per[per.index.map(grp_p) == n]; lo, hi = boot(z)
            rows.append(dict(method=m, fiducial=f, metric=k, group=n, n_patients=len(z), ecg_median=tr.reindex(z.index).median(), err=z.median(), lo=lo, hi=hi))
        if k == "rmssd":
            s = slope(var_p.reindex(per.index).values, per.values); rs.append(dict(data="VitalDB patients", method=m, fiducial=f, slope=s[0], lo=s[1], hi=s[2], n=len(per)))
    gi = g.set_index(["record", "w0"]); lab = grp_w.reindex(gi.index)
    for n in NAMES:
        z = gi[(lab == n).values]; by = [a.rmssd_err.values for _, a in z.groupby(level=0)]; r = np.random.default_rng(0)
        b = [np.nanmedian(np.concatenate([by[i] for i in r.integers(0, len(by), len(by))])) for _ in range(1000)]
        rw.append(dict(method=m, fiducial=f, group=n, n_windows=len(z), n_patients=len(by), err=z.rmssd_err.median(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
G = pd.DataFrame(rows); G.to_csv(OUT / "vitaldb_groups.csv", index=False); W = pd.DataFrame(rw); W.to_csv(OUT / "vitaldb_windows.csv", index=False)
for f in ("peak", "midup"):
    z = G[(G.metric == "rmssd") & (G.fiducial == f)]; z = z.assign(t=[f"{a:.1f} ({b:.1f} to {c:.1f}) n={n}" for a, b, c, n in zip(z.err, z.lo, z.hi, z.n_patients)])
    say(f"\nVitalDB, RMSSD error against the ECG by variability of the patient, {f}\n" + z.pivot(index="method", columns="group", values="t").reindex(METHODS)[NAMES].to_string())
z = W[W.fiducial == "peak"]; z = z.assign(t=[f"{a:.1f} ({b:.1f} to {c:.1f})" for a, b, c in zip(z.err, z.lo, z.hi)])
say("\nthe same by 2-min window, peak\n" + z.pivot(index="method", columns="group", values="t").reindex(METHODS)[NAMES].to_string())
say("ECG RMSSD median per group:", G[(G.metric == "rmssd") & (G.method == "standard") & (G.fiducial == "peak")].set_index("group").ecg_median.round(1).to_dict())

u = pd.read_csv(RES / "ubfc_per_recording.csv"); u = u[u.method.isin(METHODS)]; ru = []
base = u[(u.method == "standard") & (u.fiducial == "peak")].set_index("subject").finger_std_rmssd; third = pd.qcut(base, 3, labels=["low", "mid", "high"])
say("\nUBFC finger RMSSD thirds:", base.groupby(third, observed=True).agg(["median", "min", "max", "size"]).round(1).to_string())
for (m, f), g in u.groupby(["method", "fiducial"]):
    g = g.set_index("subject"); d = g.rppgc_rmssd - g.fingerc_rmssd
    s = slope(base.reindex(d.index).values, d.values); rs.append(dict(data="UBFC recordings", method=m, fiducial=f, slope=s[0], lo=s[1], hi=s[2], n=len(d)))
    for n in ("low", "mid", "high"):
        z = d[third.reindex(d.index) == n]; lo, hi = boot(z, np.mean); ru.append(dict(method=m, fiducial=f, third=n, n=len(z), finger=base.reindex(z.index).mean(), diff=z.mean(), lo=lo, hi=hi, removed_from_finger=(g.finger_var_rmssd - g.finger_std_rmssd).reindex(z.index).mean()))
U = pd.DataFrame(ru); U.to_csv(OUT / "ubfc_thirds.csv", index=False); S = pd.DataFrame(rs); S.to_csv(OUT / "slopes.csv", index=False)
for f in ("peak", "midup"):
    z = U[U.fiducial == f]; z = z.assign(t=[f"{a:.1f} ({b:.1f} to {c:.1f}) fing {r:.1f}" for a, b, c, r in zip(z["diff"], z.lo, z.hi, z.removed_from_finger)])
    say(f"\nUBFC face minus finger by third of the finger RMSSD, {f} (fing = change on the finger itself)\n" + z.pivot(index="method", columns="third", values="t").reindex(METHODS)[["low", "mid", "high"]].to_string())
z = S.assign(t=[f"{a:.2f} ({b:.2f} to {c:.2f})" for a, b, c in zip(S.slope, S.lo, S.hi)]); say("\nslopes (ms of error per ms of reference)\n" + z.pivot(index="method", columns=["data", "fiducial"], values="t").reindex(METHODS).to_string())

a = w[(w.group == "MIMIC AF") & (w.scoring == "confirmed")]; ra = []
for (m, f), g in a.groupby(["method", "fiducial"]):
    per = (g.nrmssd_raw / g.nrmssd_raw_ecg).groupby(g.record).median(); lo, hi = boot(per); ra.append(dict(method=m, fiducial=f, n=len(per), kept=per.median(), lo=lo, hi=hi))
A = pd.DataFrame(ra); A.to_csv(OUT / "af_kept_vs_ecg.csv", index=False); z = A.assign(t=[f"{x:.2f} ({y:.2f} to {h:.2f})" for x, y, h in zip(A.kept, A.lo, A.hi)])
say("\nAF, nRMSSD kept against the ECG\n" + z.pivot(index="method", columns="fiducial", values="t").reindex(METHODS).to_string())
# What the band removes against the PPG's own error (what is removed from a clean PPG can be true variability or the PPG's own error)
pw = pd.read_csv(RES / "ecg/windows.csv", dtype={"record": str}, low_memory=False); pw = pw[(pw.group == "VitalDB sinus (NN)") & (pw.fiducial == "peak") & (pw.method == "pulse_truth")].groupby("record").rmssd_err.median(); rp = []
for n in NAMES:
    z = pw[pw.index.map(grp_p) == n]; lo, hi = boot(z); rp.append(dict(what="PPG pulses - ECG", group=n, n=len(z), value=z.median(), lo=lo, hi=hi))
sp = q[(q.method == "standard") & (q.fiducial == "peak")].set_index(["record", "w0"]).rmssd_err
for m in METHODS[1:]:
    z = q[(q.method == m) & (q.fiducial == "peak")].set_index(["record", "w0"]).rmssd_err; d = (z - sp.reindex(z.index)).groupby(level=0).median()
    for n in NAMES:
        x = d[d.index.map(grp_p) == n]; lo, hi = boot(x); rp.append(dict(what=m + " - standard", group=n, n=len(x), value=x.median(), lo=lo, hi=hi))
PP = pd.DataFrame(rp); PP.to_csv(OUT / "vitaldb_removed_vs_ppg_error.csv", index=False); say("\nVitalDB: PPG's own error, and change of each method against the standard (peak)\n" + PP.assign(t=[f"{a:.1f} ({b:.1f} to {c:.1f})" for a, b, c in zip(PP.value, PP.lo, PP.hi)]).pivot(index="what", columns="group", values="t")[NAMES].to_string())
(OUT / "e0l.log").write_text("\n".join(LOG), encoding="utf-8")
