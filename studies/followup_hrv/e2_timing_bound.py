"""E2 (H2): how much could region takeovers hurt HRV, from timing alone? (timing-only bound)

Idea: if the region that dominates the face signal switches, every later beat moves by that region's offset until
the next switch. We impose exactly that on beat times and measure the HRV change, without any signal processing.
  State s_i in {0, A} per beat (A = offset amplitude); beat i is moved by s_i.
  Switch patterns: every k beats (k = 1, 2, 3, 5, 10, 30), random (switch probability p = 0.1, 0.3, 0.5 per beat,
  20 seeded repetitions averaged), once (one switch mid-window).
  Transition: abrupt (m = 1) or spread linearly over m = 2, 3, 5 or 10 beats (a gradual takeover). When m > k
  (ramp longer than the time between switches) the state never reaches 0 or A: the takeover is partial.
  Amplitudes A: fixed 2.5, 5, 10, 20, 30 ms, and per video: L/2, L and 2L, with L = that video's E1 forehead-cheeks
  offset (POS, beat level; quality-failing videos get the group median), read from results/e1_per_video.csv.
  2.5 ms ~ the realistic composition shifts measured earlier; L = a complete forehead <-> cheeks takeover; 2L = an
  offset twice the measured one (other cameras, methods or people).
Applied to:
  ref    the finger beats themselves (clean timing: the pure effect). These are the reference beats inside the scored
         window [t0, t1], minus those inside excluded intervals (stall +- 1 s), i.e. exactly the beats rppg.score
         uses for the reference HRV.
  rppg   the full-face POS beats (real rPPG noise present: is the effect visible on top of it?), scored with
         rppg.score (optimal ordered matching within 0.15 s, extra beats counted in the scored window, exclusions on
         both sides). Each rPPG beat is moved by the state of its nearest reference beat (within 0.5 s of the window).
Clock (pipeline standard): reference beats on the shared clock; face POS beats on the camera clock (common.beats_of).
Metrics: the standard set (rppg.hrv.HRV_METRICS: HR; SDNN, SD2; RMSSD, pNN50, pNN20, SD1; SD1/SD2; lnHF exploratory) as
change vs the unperturbed beats; for rppg, change of the rPPG-minus-reference bias, plus beat accuracy
(common.BEAT_KEYS: missed, extra, IBI MAE / RMS / p90, timing SD).
Extra metric: pNN100 = % of successive
  differences > 100 ms, on the same kept NN intervals as rppg.hrv (pnn100() below; rppg/ unchanged).
History: 17 Oct 2026 standard re-run with m = 1, 3 and A up to L. 26 Oct 2026: + 2L, m = 2, 5, 10, pNN100.
Prediction (written before running): added successive-difference energy is mean((second difference of s)^2), so
  RMSSD_pred = sqrt(RMSSD0^2 + mean(diff(diff(s))^2)); abrupt switching every k >= 2 beats adds ~2A^2/k, every beat 4A^2.
  This ignores the cross-term with the original successive differences and the RR cleaning: an expectation, not a
  distribution-free bound (audit/REVIEW.md 5.4).
Margin (pending decision): a change counts as beyond the margin if |change| > max(5 ms, 10 % of reference RMSSD),
  i.e. it must exceed BOTH thresholds.
Output: results/e2_per_video.csv, results/e2_summary.csv
"""
from __future__ import annotations
from multiprocessing import Pool
import numpy as np
import pandas as pd
import common as C
from rppg.hrv import hrv, in_intervals, nn_keep, HRV_KEYS, HRV_METRICS

RES = C.RES
KS = [1, 2, 3, 5, 10, 30]
PS = [0.1, 0.3, 0.5]
FIXED_A = [2.5, 5.0, 10.0, 20.0, 30.0]
TRANSITIONS = [1, 2, 3, 5, 10]                            # beats over which each step is spread (1 = abrupt)
METRICS = HRV_KEYS + ["pnn100"]                           # the standard set + pNN100 (deviation, see docstring)
N_RANDOM = 20
E1_CSV = RES / "e1_per_video.csv"


def pnn100(beats, exclude=()):
    """% of successive NN differences > 100 ms, on exactly the intervals rppg.hrv.hrv uses."""
    b = np.sort(np.asarray(beats, float))
    if len(b) < 5:
        return np.nan
    nn, keep = nn_keep(b, True, exclude)
    d = np.diff(nn)[keep[:-1] & keep[1:]]
    return 100 * float(np.mean(np.abs(d) > 0.10)) if len(d) > 1 else np.nan


def hrv_plus(beats, exclude=()):
    return {**hrv(beats, exclude), "pnn100": pnn100(beats, exclude)}


def score_plus(rb, R):
    """rppg.score.score plus pNN100 of the rPPG and reference beats, selected exactly as score() selects them."""
    sc = C.score(rb, R)
    a, t0, t1, excl = R["delay"], R["t0"], R["t1"], R["exclude"]
    ref = np.sort(np.asarray(R["beats"], float)); v = np.sort(np.asarray(rb, float)) - a
    ref = ref[~in_intervals(ref, excl)]; v = v[~in_intervals(v, excl)]
    sc["pnn100_bias"] = pnn100(v[(v >= t0) & (v <= t1)], excl) - pnn100(ref[(ref >= t0) & (ref <= t1)], excl)
    return sc


def states(n, pattern, m, rng=None):
    """Per-beat state in [0, 1] (multiplied by A later)."""
    if pattern.startswith("every"):
        k = int(pattern[5:]); s = ((np.arange(n) // k) % 2).astype(float)
    elif pattern.startswith("rand"):
        p = float(pattern[4:]); s = (np.cumsum(rng.random(n) < p) % 2).astype(float)
    elif pattern == "once":
        s = (np.arange(n) >= n // 2).astype(float)
    else:
        raise ValueError(pattern)
    if m > 1:                                                     # spread each step linearly over m beats
        s = np.convolve(np.r_[np.full(m - 1, s[0]), s], np.ones(m) / m, mode="valid")
    return s


def video_L(path=E1_CSV):
    e1 = pd.read_csv(path)
    q = e1[(e1.method == "pos") & (e1.pair == "forehead-cheeks")]
    grp = float(q[q.quality_ok].beat_med_ms.median())
    return {r.subject: (abs(r.beat_med_ms) if r.quality_ok and np.isfinite(r.beat_med_ms) else grp) for r in q.itertuples()}, grp


def work(args):
    subject, L = args
    R = C.ref(subject); a, t0, t1, excl = R["delay"], R["t0"], R["t1"], R["exclude"]
    face = C.pulse_of(subject, C.traces(subject)["face"])
    pk = C.beats_of(subject, face)                                # camera clock
    ref = R["beats"][(R["beats"] >= t0) & (R["beats"] <= t1)]
    ref = ref[~in_intervals(ref, excl)]
    h0 = hrv_plus(ref, excl); sc0 = score_plus(pk, R)
    amps = [(f"{A:g}ms", A) for A in FIXED_A] + [("L/2", L / 2), ("L", L), ("2L", 2 * L)]
    patterns = [f"every{k}" for k in KS] + [f"rand{p:g}" for p in PS] + ["once"]
    # rPPG beats moved by the state of the nearest reference beat (reference time = camera time - delay)
    v = pk - a
    j = np.clip(np.searchsorted(ref, v), 0, len(ref) - 1)
    jm = np.clip(j - 1, 0, len(ref) - 1)
    near = np.where(np.abs(ref[jm] - v) < np.abs(ref[j] - v), jm, j)
    inside = (v >= ref[0] - 0.5) & (v <= ref[-1] + 0.5)
    rows = []
    for pat in patterns:
        reps = N_RANDOM if pat.startswith("rand") else 1
        for m in TRANSITIONS:
            for aname, A in amps:
                acc = {f"{t}_{x}": [] for t in ("ref", "rppg") for x in METRICS}; pred = []
                acc.update({f"rppg_{b}": [] for b in C.BEAT_KEYS})
                for rep in range(reps):
                    rng = np.random.default_rng(1000 + rep)
                    s = states(len(ref), pat, m, rng) * A / 1000.0
                    h = hrv_plus(ref + s, excl)                           # reference beats moved
                    for x in METRICS:
                        acc[f"ref_{x}"].append(h[x] - h0[x])
                    pred.append(np.sqrt(h0["rmssd"] ** 2 + np.mean((1000 * np.diff(np.diff(s))) ** 2)) - h0["rmssd"])
                    sc = score_plus(pk + np.where(inside, s[near], 0.0), R)
                    for x in METRICS:
                        acc[f"rppg_{x}"].append(sc[f"{x}_bias"] - sc0[f"{x}_bias"])
                    for b in C.BEAT_KEYS:
                        acc[f"rppg_{b}"].append(sc[b] - sc0[b])
                row = dict(subject=subject, pattern=pat, transition_beats=m, amplitude=aname, A_ms=A,
                           rmssd_ref0=h0["rmssd"], rppg_rmssd_bias0=sc0["rmssd_bias"], ref_rmssd_pred_change=float(np.mean(pred)))
                row.update({k: float(np.nanmean(v_)) for k, v_ in acc.items()})
                rows.append(row)
    return rows


def summarize(d):
    out = []
    for (pat, m, amp), g in d.groupby(["pattern", "transition_beats", "amplitude"], sort=False):
        r = dict(pattern=pat, transition_beats=m, amplitude=amp, A_ms_median=g.A_ms.median(), n=len(g))
        for t in ("ref", "rppg"):
            for x in METRICS + (C.BEAT_KEYS if t == "rppg" else []):
                r[f"{t}_{x}_change"] = g[f"{t}_{x}"].median()
        r["ref_rmssd_pred_change"] = g.ref_rmssd_pred_change.median()
        r["ref_rmssd_change_pct"] = float(np.median(100 * g.ref_rmssd / g.rmssd_ref0))
        # proposed margin (pending decision): RMSSD change > max(5 ms, 10% of the reference RMSSD)
        thr = np.maximum(5.0, 0.10 * g.rmssd_ref0)
        r["pct_videos_ref_rmssd_beyond_margin"] = 100 * float(np.mean(g.ref_rmssd.abs() > thr))
        r["pct_videos_rppg_rmssd_beyond_margin"] = 100 * float(np.mean(g.rppg_rmssd.abs() > thr))
        out.append(r)
    return pd.DataFrame(out)


from report import GROUP_ORDER, BEAT_LABELS, SHORT, LEGEND, table  # noqa: E402




def main():
    Ls, grp = video_L()
    with Pool(C.WORKERS) as pool:
        res = pool.map(work, [(s, Ls.get(s, grp)) for s in C.subjects()], chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    d.to_csv(RES / "e2_per_video.csv", index=False)
    s = summarize(d)
    s.to_csv(RES / "e2_summary.csv", index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30)
    print(f"L (per-video forehead-cheeks offset, POS): group median {grp:.1f} ms. " + LEGEND + chr(10))
    order = [f"every{k}" for k in KS] + [f"rand{p:g}" for p in PS] + ["once"]
    for amp in ["L", "10ms", "2.5ms"]:
        q = d[(d.amplitude == amp) & (d.transition_beats == 1)]
        for t, lab in (("ref", "FINGER beats moved (pure timing effect)"), ("rppg", "rPPG face beats moved (change of rPPG bias)")):
            tb = table(q, "pattern", prefix=f"{t}_", suffix="", beat=(t == "rppg")).reindex(order)
            print(f"=== amplitude {amp}, abrupt: {lab}, median change")
            print(tb.to_string(), chr(10))
    q = d[d.amplitude == "L"]
    print("=== amplitude L, FINGER beats: abrupt (1) vs gradual over 3 beats (3)")
    print(table(q, ["pattern", "transition_beats"], prefix="ref_", suffix="", beat=False).to_string(), chr(10))
    pv = s[(s.transition_beats == 1)].pivot(index="pattern", columns="amplitude", values="ref_rmssd_pred_change")
    print("Prediction for the finger-beat RMSSD change (ms):")
    print(pv.reindex([f"every{k}" for k in KS] + ["once"])[[f"{A:g}ms" for A in FIXED_A] + ["L/2", "L", "2L"]].round(1).to_string())
    full = ["hr", "sdnn", "sd2", "rmssd", "pnn50", "pnn20", "pnn100", "sd1", "sd1_sd2", "hf_ln"]
    for amp in ["L/2", "L", "2L"]:
        q = s[(s.amplitude == amp) & (s.transition_beats == 1)].set_index("pattern").reindex(order)
        print(f"{chr(10)}=== {amp}, abrupt, FINGER beats, median change (full set incl. pNN100)")
        print(q[[f"ref_{x}_change" for x in full]].round(2).to_string())
    print(f"{chr(10)}=== ramp sweep, FINGER beats, RMSSD median change, L (columns = beats per ramp)")
    q = s[s.amplitude == "L"].pivot(index="pattern", columns="transition_beats", values="ref_rmssd_change").reindex(order)
    print(q.round(2).to_string())


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
