"""Build the finger-PPG reference records for every UBFC recording (rppg.reference), and score face-skin POS as the
baseline sanity check.

  python build_reference.py            -> results/ref/<subject>.npz, results/reference.csv, results/baseline.csv
"""
from __future__ import annotations
from multiprocessing import Pool
import numpy as np
import pandas as pd
import common as C
from rppg import reference


def _prep(subject):
    return reference.prepare(subject, C.traces(subject)["face"])


def _baseline(subject):
    tr = C.traces(subject); R = C.ref(subject)
    rows = []
    for method in ("pos", "chrom", "green", "ica"):
        rb = C.beats_of(subject, C.pulse_of(subject, tr["face"], method))
        rows.append(dict(subject=subject, method=method, **{k: v for k, v in C.score(rb, R).items()}))
    return rows


def main():
    subs = C.subjects()
    with Pool(8) as pool:
        P = pool.map(_prep, subs, chunksize=1)
    centers = reference.cohort_centers(P)
    rows = [reference.finalize(p, centers[1 if p["subject"].startswith("d1_") else 2], C.REF_DIR) for p in P]
    pd.DataFrame(rows).to_csv(C.RES / "reference.csv", index=False)
    print("cohort centres (s):", centers)
    with Pool(8) as pool:
        out = [r for rs in pool.map(_baseline, subs, chunksize=1) for r in rs]
    df = pd.DataFrame(out); df.to_csv(C.RES / "baseline.csv", index=False)
    cols = ["missed_pct", "extra_pct", "ibi_mae_ms", "ibi_rms_ms", "timing_sd_ms", "rmssd", "rmssd_ref", "sdnn", "sdnn_ref"]
    print(df.groupby("method")[cols].median().round(1).to_string())


if __name__ == "__main__":
    main()
