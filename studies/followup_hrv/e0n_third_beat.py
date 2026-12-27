"""E0n (1 Dec 2026): the prematurity uses three beats before the ectopic beat; isolation requires only two normal ones.
Does it change the preserved prematurity when the third one must be normal too?

How this was made
    [VitalDB, 301 patients, clean] e0b_real.vdb_work (as E0i) -> every isolated ectopic beat: found, kept
       + kind (N | S | V) of the third beat before it, from the annotation -> table with all | only third beat N
    statistics as E0i table_ectopic (patients with at least 5 detected beats; median of patient medians; bootstrap)
  Check     "all" must equal results/e0i/tables/ectopic.csv.
  Why       open note in the paper (Section 2.6) and point 11 of the reader review: in trigeminy the first of the three is
            an ectopic beat, and its pause makes the interval longer.
 DESIGN CHOICES: measuring it; the method list.
  REPRODUCE: python studies/followup_hrv/e0n_third_beat.py   (repository root) Output: studies/followup_hrv/results/e0n/
  LIMITS: the beats remain those of E0i (two normal before, one after); ectopic beats further away are not excluded.
"""
from multiprocessing import Pool
import numpy as np
import pandas as pd
import e0i_paper_tables as P

E, TM, C = P.E, P.TM, P.C
OUT = C.RES / "e0n"; OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["standard", "fixed_1.0", "fixed_0.75", "fixed_0.5", "fixed_0.3", "gudi", "hrvcam", "he_19", "naito_hr"]
TM.METHODS = METHODS; E.LEVELS = ["clean"]
_orig = TM.ectopic_evidence
CUR = {}


def wrapped(b, kind, bt, tol=0.15, bt_values=None, with_index=False):
    out = _orig(b, kind, bt, tol, bt_values, with_index=True); b = np.asarray(b, float); res = []
    for i, found, kept in out:
        # the pulse times of both fiducials identify the beat: compare with the one whose times hold b[i - 3]
        k3 = "?"
        for fid in TM.FIDUCIALS:
            j = int(np.nanargmin(np.abs(CUR[fid] - b[i - 3])))
            if abs(CUR[fid][j] - b[i - 3]) < 1e-9:
                k3 = "NSVU"[CUR["kind"][j]]
        res.append((i, found, (kept, k3)))
    return res


TM.ectopic_evidence = wrapped


def work(a):
    case, lv = a
    try:
        ecg, pleth, an = E.vdb_load(case); kind = an.beat_type.map(E.KIND).values
        Q = E.anchored_pulses(an.t.values, kind, pleth, E.FS_SRC); CUR.update({f: np.asarray(Q[f], float) for f in TM.FIDUCIALS}, kind=kind)
        return E.vdb_work((case, "-", lv, False))[3]
    except Exception as e:
        print(case, e, flush=True); return []


def main():
    lv = E.levels(); _, cases, _ = P.all_cases()
    with Pool(8) as pool:
        e = pd.DataFrame([r for rs in pool.map(work, [(c, lv) for c in cases], chunksize=2) for r in rs])
    e["k3"] = [t[1] for t in e.kept]; e["kept"] = [t[0] for t in e.kept]; e.to_csv(OUT / "ectopics.csv", index=False)
    rows = []
    for (m, f, k), g0 in e.groupby(["method", "fiducial", "kind"]):
        for n, g in (("all", g0), ("third beat N", g0[g0.k3 == "N"])):
            fp = g.groupby("case").found.mean(); h = g[g.found.astype(bool)]; c = h.groupby("case").size(); kp = h.groupby("case").kept.median()[c >= 5]
            lo, hi = P.ci(kp); rows.append(dict(method=m, fiducial=f, kind=k, subset=n, n_beats=len(g), found=fp.median(), kept=kp.median(), lo=lo, hi=hi, n_patients=len(kp)))
    t = pd.DataFrame(rows); t.to_csv(OUT / "third_beat.csv", index=False); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(e[(e.method == "standard") & (e.fiducial == "peak")].groupby("kind").k3.value_counts().to_string())
    print(t.pivot(index=["fiducial", "kind", "method"], columns="subset", values=["n_beats", "kept", "n_patients"]).round(2).to_string())


if __name__ == "__main__":
    main()
