"""E0o (1 Dec 2026): every HRV index of the paper in AF, against the ECG (not only the nRMSSD). From E0i outputs; nothing is re-run.

How this was made
    [results/e0i/ecg/windows.csv] MIMIC AF, 2-min windows, clean, confirmed, peak and mid-upslope
       -> per window: index of the method / index of the ECG (kept) and method - ECG (error)
       -> median over the windows of a patient -> median over the 19 patients, 95 % CI (bootstrap of patients, 2000)
    [results/e0i/tables/af_indices.csv] AUC AF vs not AF (windows; raw intervals in both groups) for the indices that exist there
  Settings  raw intervals 0.3-2 s in AF (no 20 % rule); RMSSD / mean interval = nRMSSD; reference = ECG in the same windows
            and on the same scored intervals as each method.
  Why       why only nRMSSD, why not all the indices the paper says it uses (Poincare etc.)?
 DESIGN CHOICES: kept = ratio per window; the AUC only where it was computed on raw
            intervals in both groups (windows.csv cleans the non-AF group, so an AUC from it would not be fair).
  REPRODUCE: python studies/followup_hrv/e0o_af_all_indices.py   (repository root) -> results/e0o/af_all.csv
  LIMITS: 19 patients; a ratio of SDNN / SD2 mixes fast and slow changes; the AUC uses the PPG pulses, not the ECG, as truth.
"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; R = H / "results/e0i"; O = H / "results/e0o"; O.mkdir(exist_ok=True)
M = ["standard", "fixed_1.5", "fixed_1.0", "fixed_0.75", "fixed_0.5", "fixed_0.3", "gudi", "he_19", "hrvcam", "naito_hr"]
K = ["hr", "sdnn", "rmssd", "pnn50", "pnn20", "sd1", "sd2", "sd1_sd2", "nrmssd_raw"]
w = pd.read_csv(R / "ecg/windows.csv", dtype={"record": str}, low_memory=False)
w = w[(w.group == "MIMIC AF") & (w.scoring == "confirmed") & (w.level == "clean") & w.method.isin(M)]; out = []
for (m, f), g in w.groupby(["method", "fiducial"]):
    for k in K:
        kp = (g[k] / g[f"{k}_ecg"]).replace([np.inf, -np.inf], np.nan).groupby(g.record).median().dropna(); e = g[f"{k}_err"].groupby(g.record).median()
        v = kp.values; b = np.median(v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))], axis=1)
        out.append(dict(method=m, fiducial=f, index=k, n=len(v), ecg=g[f"{k}_ecg"].groupby(g.record).median().median(), err=e.median(), kept=kp.median(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
t = pd.DataFrame(out); t.to_csv(O / "af_all.csv", index=False); pd.set_option("display.width", 220)
print("ECG:", t[(t.method == "standard") & (t.fiducial == "peak")].set_index("index").ecg.round(2).to_dict())
for f in ("peak", "midup"):
    print("\nkept,", f); print(t[t.fiducial == f].pivot(index="method", columns="index", values="kept").reindex(M)[K].round(2).to_string())
a = pd.read_csv(R / "tables/af_indices.csv"); a = a[(a.scoring == "confirmed") & (a.level == "clean") & a.method.isin(M)]
print("\nAUC (windows)"); print(a.pivot(index="method", columns="index", values="auc_windows").reindex(M).round(2).to_string())
