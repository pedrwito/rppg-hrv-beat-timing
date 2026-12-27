"""E0m (1 Dec 2026): are the wide bands (Naito et al., +-1.5 Hz) truncated by the 0.7-3.5 Hz filter of the standard pulse,
and does it change their results?

How this was made
    E0i:        signal -> 0.7-3.5 Hz (standard pulse) -> wide band -> MSPTDfast
    here, wide: signal ------------------------------> wide band -> MSPTDfast
    clinical [VitalDB, MIMIC] finger PPG (0.3-12 Hz, 30 Hz) | face [UBFC] POS without its own 0.75-3 Hz filter
    -> same references, exclusions, scoring (confirmed), fiducials and statistics as E0i (its functions are called)
  Methods   naito_hr, fixed_1.5 on the unfiltered signal; "standard" = the 0.7-3.5 Hz filter, as a check that this script
            reproduces E0i. The pulse frequency is taken from the standard pulse (as in E0i); only the filtered signal changes.
            The smaller bands are not repeated: their upper edge is below 3.5 Hz except at very high heart rates.
  Why       Naito et al. give a band of 0.5 f to 3 f + 0.5 Hz (up to 5 Hz); after a 0.7-3.5 Hz filter it cannot be reached,
            so "it did not reduce the error" could be our doing.
 DESIGN CHOICES: measuring it instead of only stating it;
            the unfiltered signals; clean level only; f from the standard pulse.
  REPRODUCE: python studies/followup_hrv/e0m_prefilter_check.py   (repository root) Output: studies/followup_hrv/results/e0m/
  LIMITS: POS is rebuilt without its filter by setting a very wide one; on the face the unfiltered signal holds more noise,
    so the wide band can look worse than in its paper (wrist PPG).
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import scipy.signal as SG
sys.argv = [a for a in sys.argv if not a.startswith("--limit")]
import e0i_paper_tables as P
from rppg import beats, reference, hrv as H, methods as RM
from rppg.signal import bandpass, zs, orient, dominant_hz, fill_nan

E, EE, TM, C, E0 = P.E, P.EE, P.TM, P.C, P.E0
import published_methods as PM          # noqa: E402
from scipy.signal import resample_poly, filtfilt  # noqa: E402

OUT = C.RES / "e0m"; OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["standard", "naito_hr", "fixed_1.5"]
TM.METHODS = METHODS; EE.METHODS = METHODS; E.LEVELS = ["clean"]


def same(y, x):
    y = zs(y); return y if np.corrcoef(y, x)[0, 1] >= 0 else -y


def filtered(x, fs, m):
    """x is the UNFILTERED, oriented signal."""
    s = zs(bandpass(x, fs))
    if m == "standard":
        return s
    if m == "naito_hr":
        iv = np.diff(beats.detect(s, fs)); iv = iv[(iv > 0.3) & (iv < 2.0)]
        f0 = 1 / iv.mean() if len(iv) > 5 else dominant_hz(s, fs)
        lo, hi, (b, a) = PM.naito_design(f0, fs); return same(filtfilt(b, a, x), s)
    f0 = dominant_hz(s, fs); w = float(m.split("_")[1]); return same(bandpass(x, fs, max(0.3, f0 - w), f0 + w, order=2), s)


def polar(x, fs):
    y = zs(bandpass(x, fs)); return x if np.array_equal(orient(y), y) else -x


def camera(pleth, fs_src, noise_sd, seed, beat_t=None):
    up, down = (3, 50) if fs_src == 500 else (6, 25)
    return polar(zs(resample_poly(bandpass(pleth, fs_src, 0.3, 12.0, order=2), up, down)), E.FS_CAM)


TM.filtered = filtered
E.camera = camera


def raw_pos(rgb, fs):
    """POS without the 0.75-3 Hz filter of rPPG-Toolbox: its filtfilt is replaced by the identity inside rppg.methods.pos."""
    keep = SG.filtfilt; SG.filtfilt = lambda b, a, x, **k: x
    try:
        return RM.pos(rgb, fs)
    finally:
        SG.filtfilt = keep


def ubfc(s):
    R = C.ref(s); fs = C.fs(s); rgb = fill_nan(C.traces(s)["face"]); t = C.times(s, len(rgb)); x = polar(zs(fill_nan(raw_pos(rgb, fs))), fs)
    x2 = polar(zs(fill_nan(RM.pos(rgb, fs))), fs); rows = []
    for sig, z in (("POS without any filter", x), ("POS with its 0.75-3 Hz filter", x2)):
        for m in METHODS:
            for fid in TM.FIDUCIALS:
                try:
                    bt, det = TM.estimate(z, fs, m, fid, times=t, with_detected=True)
                    off = reference.extra_offset(det - E0.ROUGH[fid], R)[0]; Rm = {**R, "delay": R["delay"] + off}; ex = [tuple(g) for g in R["exclude"]]
                    zones = P.unconfirmed_zones(R["beats"], det - E0.ROUGH[fid] - Rm["delay"], ex)
                    sc = C.score(bt - E0.ROUGH[fid], {**Rm, "exclude": E.merge_intervals(ex + zones)})
                    rows.append(dict(subject=s, signal=sig, method=m, fiducial=fid, face=sc["rmssd"], finger=sc["rmssd_ref"]))
                except Exception as e:
                    rows.append(dict(subject=s, signal=sig, method=m, fiducial=fid, error=str(e)[:100]))
    return rows


def ect(a):
    r = E.vdb_work(a); return r[3]


def main():
    lv = E.levels()
    with Pool(8) as pool:
        u = pd.DataFrame([r for rs in pool.map(ubfc, C.subjects(), chunksize=1) for r in rs]); u.to_csv(OUT / "ubfc.csv", index=False)
        u["d"] = u.face - u.finger; print(u.groupby(["signal", "method", "fiducial"]).d.agg(["mean", "std", "count"]).round(1).to_string(), flush=True)
        _, cases, _ = P.all_cases()
        w = [r for rs in pool.map(EE.mimic_job, [(p, af, lv) for p, af in P.mimic_records()]) for r in rs]
        w += [r for rs in pool.map(EE.vdb_job, [(c, lv) for c in cases], chunksize=2) for r in rs]
        w = pd.DataFrame(w); w.to_csv(OUT / "windows.csv", index=False)
        q = w[(w.scoring == "confirmed") & (w.method != "pulse_truth")]
        print(q.groupby(["group", "method", "fiducial", "record"]).rmssd_err.median().groupby(level=[0, 1, 2]).agg(["median", "count"]).round(1).to_string(), flush=True)
        e = pd.DataFrame([r for rs in pool.map(ect, [(c, "-", lv, False) for c in cases], chunksize=2) for r in rs]); e.to_csv(OUT / "ectopics.csv", index=False)
    f = e[e.found.astype(bool)]; n = f.groupby(["method", "fiducial", "kind", "case"]).kept.agg(["median", "size"]); n = n[n["size"] >= 5]
    print(n.groupby(level=[0, 1, 2])["median"].median().round(2).to_string())


if __name__ == "__main__":
    main()
