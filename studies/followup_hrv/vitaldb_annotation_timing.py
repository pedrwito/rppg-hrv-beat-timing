"""Do the VitalDB Arrhythmia beat annotations sit on the R-peak of the ECG, and how much do they jitter? (28 Nov 2026)



How this was made
    [VitalDB Arrhythmia: the 301 analysed recordings]  annotation times (time_second)  +  ECG lead II, 500 Hz (cache)
        |
        v  grid of the annotation times: residual of t x 360 to the nearest integer (are they on a 360 Hz grid?)
        v  ECG: high-pass 0.5 Hz (order 2, zero phase); polarity of the recording = sign of the median extreme at the
        |  annotated beats
        v  for each N beat in sinus rhythm, not flagged: local R-peak = extreme of the oriented ECG within +-60 ms,
        |  refined by parabolic interpolation
        v  offset = local R-peak - annotation; per recording: median offset (a constant offset cannot change intervals)
        |  and robust SD of the offset around it (the jitter that adds to the true RMSSD)
        v  effect: RMSSD of the annotations against RMSSD of the local R-peaks, per 2-min window, median per recording
        v
    vitaldb_annotation_timing.csv / .out
  Design choice: +-60 ms search, 0.5 Hz high-pass, polarity rule, N beats only.
  Run:  python studies/followup_hrv/vitaldb_annotation_timing.py
  Limits: the local extreme of lead II is itself an estimate of the R-peak; wide or notched QRS complexes can move it.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "studies/followup_hrv"))
import e0b_real as E  # noqa: E402  (loader and settings only; the run's flags are not changed here)
from rppg.signal import bandpass  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

FS = E.FS_SRC
W = int(0.06 * FS)


def rmssd(t):
    d = np.diff(np.diff(t)); return 1000 * np.sqrt(np.mean(d ** 2)) if len(d) > 10 else np.nan


def one(case):
    ecg, pleth, a = E.vdb_load(case)
    t_abs = a.time_second.values; grid = np.abs(t_abs * 360 - np.round(t_abs * 360))
    b, c = butter(2, 0.5, btype="highpass", fs=FS); x = filtfilt(b, c, np.nan_to_num(ecg))
    ok = (a.beat_type.values == "N") & a.rhythm_label.isin(["N"]).values & ~a.bad_signal_quality.astype(bool).values
    idx = np.round(a.t.values * FS).astype(int); keep = ok & (idx > W) & (idx < len(x) - W - 1)
    seg = np.array([x[i - W:i + W + 1] for i in idx[keep]])
    if len(seg) < 50:
        return None
    sign = np.sign(np.median(seg.max(1)) + np.median(seg.min(1)))  # whichever extreme is larger in magnitude
    sign = 1.0 if sign >= 0 else -1.0
    seg = sign * seg; j = seg.argmax(1)
    y0 = seg[np.arange(len(j)), np.clip(j - 1, 0, 2 * W)]; y1 = seg[np.arange(len(j)), j]; y2 = seg[np.arange(len(j)), np.clip(j + 1, 0, 2 * W)]
    den = y0 - 2 * y1 + y2; frac = np.where(den != 0, 0.5 * (y0 - y2) / den, 0.0)
    off = (j + frac - W) / FS * 1000
    edge = (j == 0) | (j == 2 * W)
    t_ann = a.t.values[keep]; t_r = t_ann + off / 1000
    med = np.median(off[~edge]); jit = 1.4826 * np.median(np.abs(off[~edge] - med))
    rows_w = []
    for w0 in np.arange(t_ann.min(), t_ann.max() - 120, 120):
        q = (t_ann >= w0) & (t_ann < w0 + 120) & ~edge
        if q.sum() > 60:
            rows_w.append((rmssd(t_ann[q]), rmssd(t_r[q])))
    rw = np.array(rows_w) if rows_w else np.full((1, 2), np.nan)
    return dict(case=case, n=int(keep.sum()), grid360_max_ms=1000 * grid.max() / 360, polarity=sign, offset_median_ms=med, jitter_ms=jit,
                at_edge_pct=100 * edge.mean(), rmssd_annotation=np.nanmedian(rw[:, 0]), rmssd_local_peak=np.nanmedian(rw[:, 1]))


if __name__ == "__main__":
    cases = pd.read_csv(REPO / "docs/followup_paper/reviews/2026-11-16_data_checks/vitaldb_cases.csv")
    cases = cases[cases.reason == "analysed"].case.tolist()
    rows = [r for r in (one(c) for c in cases) if r]
    d = pd.DataFrame(rows); d.to_csv(HERE / "vitaldb_annotation_timing.csv", index=False)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); L.append(s)
    say(f"recordings: {len(d)} | N beats checked: {int(d.n.sum())}")
    say(f"annotation times on a 360 Hz grid: largest residual over all recordings {d.grid360_max_ms.max():.4f} ms (0 = exactly on the grid)")
    for c in ("offset_median_ms", "jitter_ms", "at_edge_pct"):
        say(f"  {c:18s} median {d[c].median():6.2f} | 10th {d[c].quantile(.1):6.2f} | 90th {d[c].quantile(.9):6.2f} | largest {d[c].max():6.2f}")
    dr = d.rmssd_annotation - d.rmssd_local_peak
    say(f"RMSSD from annotations minus RMSSD from the local R-peaks, per recording: median {dr.median():+.2f} ms, 10th {dr.quantile(.1):+.2f}, 90th {dr.quantile(.9):+.2f}")
    say(f"median RMSSD: annotations {d.rmssd_annotation.median():.2f} ms, local R-peaks {d.rmssd_local_peak.median():.2f} ms")
    say("recordings with jitter above 3 ms:", int((d.jitter_ms > 3).sum()), list(d[d.jitter_ms > 3].case)[:15])
    (HERE / "vitaldb_annotation_timing.out").write_text("\n".join(L), encoding="utf-8")
