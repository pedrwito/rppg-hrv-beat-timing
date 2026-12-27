"""E0: beat-timing noise and band-limiting. Does taking beat times from a band-limited pulse (narrow band around the
heart rate) remove rPPG timing noise, what does it cost on the real variability, and is the gain systematic?
Every variant is run with both fiducial points: the systolic peak and the mid-upslope point.

  python e0_band_limit.py [real] [synthetic]     -> results/e0_*.csv, results/e0_examples.json, printed summary

HOW THIS WAS MADE
  REAL (all 50 UBFC recordings; standard reference, face-skin POS):
    [face POS pulse 0.7-3.5 Hz]  [finger PPG 0.5-8 Hz]
        -> band variant: standard (none) | fixed_W = zero-phase Butterworth (order 2) band-pass f0 +- W around the
           recording's dominant frequency f0, W in {0.3, 0.5, 0.75, 1.0, 1.5} Hz (the SAME filter on face and finger)
        -> beats: MSPTDfast (standard detector, D37) -> fiducial: peak | mid-upslope (rppg.beats)
        -> rPPG: own constant offset (reference.extra_offset after a rough shift), standard exclusions and window
        -> three comparisons, full HRV set:
             (1) rPPG variant vs finger STANDARD (peak, no extra filter) = accuracy against the truth
             (2) finger variant (same filter, same fiducial) vs finger standard = what the filter costs on real HRV
             (3) rPPG variant vs finger variant = like for like
        -> per recording, |rPPG error vs true finger| of each variant against the standard peak: wins out of 50,
           Wilcoxon p, bootstrap 95 % CI of the median gain.
    Beat metrics: missed, extra, interval error (RMS of rPPG interval - finger interval over beat pairs that are
    consecutive in both lists, rppg.match.interval_errors), timing SD (SD of per-beat offsets).
  SYNTHETIC (known truth, 30 seeds per cell): beat series at 92 bpm (120 beats); scenarios S1 RSA only (0.25 Hz,
    +-25 ms), S2 RSA + random beat-level variability (SD 10 ms), S3 RSA + alternans (+-10 ms, long-short), S4 RSA + one
    premature beat (180 ms early, then a fully compensatory +180 ms pause); a 30 fps asymmetric pulse (rise 0.12 s, fall
    0.25 s) at the true beats; then per-beat timing jitter (SD 0 / 15 / 30 ms) + white waveform noise (SD 0.15).
    Each variant x fiducial: full HRV error vs truth, missed / extra beats, and for S4 the premature beat's evidence:
    a beat detected within 0.15 s of it, and how much of its 180 ms prematurity is left in the estimated intervals.
  DESIGN CHOICES: widths, filter order 2, synthetic parameters (92 bpm, RSA +-25 ms, noise 0.15, 30 seeds), the
    premature beat at beat 61, the "prematurity kept" definition (estimated prematurity / true prematurity, where
    prematurity = median of the 5 preceding intervals - the interval ending at the premature beat).
    The HR-tracking band (track_W) of the first run is no longer run: it added its own artefacts.
  REPRODUCE: python studies/followup_hrv/e0_band_limit.py real synthetic
  LIMITS: UBFC is calm and healthy, finger PPG (not ECG) reference; synthetic noise is white.
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import stft, istft

import common as C
from rppg import beats, reference, match, hrv as H
from rppg.signal import bandpass, zs, dominant_hz, fill_nan
from rppg.score import agreement

WIDTHS = [0.3, 0.5, 0.75, 1.0, 1.5]
VARIANTS = ["standard"] + [f"fixed_{w}" for w in WIDTHS]
FIDUCIALS = ["peak", "midup"]
ROUGH = {"peak": 0.0, "midup": -0.15}          # mid-upslope lies ~150 ms before the peak: rough shift before the offset fit
KEYS = [k for k in H.HRV_KEYS]


def tracked_hr(x, fs, win_s=8.0, hop_s=1.0):
    from scipy.signal import medfilt
    W, Hs = int(win_s * fs), max(1, int(hop_s * fs))
    starts = list(range(0, max(1, len(x) - W + 1), Hs))
    hr = np.array([dominant_hz(x[s:s + W], fs) for s in starts])
    hr = np.where(np.abs(hr / np.median(hr) - 2) < 0.3, hr / 2, hr)
    if len(hr) >= 5:
        hr = medfilt(hr, 5)
    return np.interp(np.arange(len(x)), [s + W / 2 for s in starts], hr)


def band_track(x, fs, w):
    """Time-varying band-pass: STFT mask |f - f_hr(t)| <= w with 0.1 Hz cosine edges, zero phase."""
    n = len(x); nper = int(8 * fs); hop = int(fs)
    f, tt, Z = stft(x, fs, window="hann", nperseg=nper, noverlap=nper - hop, boundary="even", padded=True)
    hr = tracked_hr(x, fs)
    centre = np.interp(tt * fs, np.arange(n), hr)
    d = np.abs(f[:, None] - centre[None, :])
    edge = 0.1
    mask = np.clip((w + edge - d) / edge, 0, 1)
    mask = 0.5 - 0.5 * np.cos(np.pi * mask)
    _, y = istft(Z * mask, fs, window="hann", nperseg=nper, noverlap=nper - hop, boundary=True)
    return y[:n]


def variant(x, fs, name):
    if name == "standard":
        return x
    kind, w = name.split("_"); w = float(w)
    if kind == "fixed":
        f0 = dominant_hz(x, fs)
        y = bandpass(x, fs, max(0.3, f0 - w), f0 + w, order=2)
    else:
        y = band_track(x, fs, w)
    y = zs(y)
    return y if np.corrcoef(y, x)[0, 1] >= 0 else -y


# ------------------------------------------------------------------ real data
def work(s):
    R = C.ref(s); fs = C.fs(s); rgb = fill_nan(C.traces(s)["face"]); t = C.times(s, len(rgb))
    x = C.pulse_of(s, rgb)
    ft, fy = R["ref_t"], R["ref_up"]; ffs = 1.0 / float(np.median(np.diff(ft)))
    win = lambda b: b[(b >= R["t0"]) & (b <= R["t1"])]
    f_std = H.hrv(win(beats.detect(fy, ffs, ft)), R["exclude"])
    rows = []
    for v in VARIANTS:
        xv, fv = variant(x, fs, v), variant(fy, ffs, v)
        for fid in FIDUCIALS:
            f_var = H.hrv(win(beats.detect(fv, ffs, ft, fiducial=fid)), R["exclude"])
            rb = beats.detect(xv, fs, t, fiducial=fid) - ROUGH[fid]
            off = reference.extra_offset(rb, R)[0]
            sc = C.score(rb, {**R, "delay": R["delay"] + off})
            row = dict(subject=s, variant=v, fiducial=fid, **{k: sc[k] for k in ("missed_pct", "extra_pct", "ibi_mae_ms",
                                                                              "ibi_rms_ms", "timing_sd_ms")})
            for k in KEYS:
                row[f"rppg_{k}"] = sc[k]; row[f"finger_std_{k}"] = f_std[k]; row[f"finger_var_{k}"] = f_var[k]
            rows.append(row)
    return rows


def real():
    with Pool(C.WORKERS) as pool:
        d = pd.DataFrame([r for rs in pool.map(work, C.subjects(), chunksize=1) for r in rs])
    d.to_csv(C.RES / "e0_real_per_video.csv", index=False)
    pd.set_option("display.width", 250)
    summ = []
    for (v, fid), g in d.groupby(["variant", "fiducial"], sort=False):
        for k in KEYS:
            for comp, a, b in (("rppg_vs_true_finger", f"rppg_{k}", f"finger_std_{k}"),
                               ("filter_cost_on_finger", f"finger_var_{k}", f"finger_std_{k}"),
                               ("rppg_vs_filtered_finger", f"rppg_{k}", f"finger_var_{k}")):
                summ.append(dict(variant=v, fiducial=fid, metric=k, comparison=comp, **agreement(g[a], g[b])))
    summ = pd.DataFrame(summ); summ.to_csv(C.RES / "e0_real_agreement.csv", index=False)
    beat = d.groupby(["fiducial", "variant"], sort=False)[["missed_pct", "extra_pct", "ibi_rms_ms", "timing_sd_ms"]].median().round(1)
    print("\nREAL, beat timing (median of 50)\n", beat.to_string())
    for comp in ("rppg_vs_true_finger", "filter_cost_on_finger", "rppg_vs_filtered_finger"):
        q = summ[summ.comparison == comp].pivot_table(index=["fiducial", "variant"], columns="metric", values=["bias", "ccc"], sort=False)
        print(f"\nREAL {comp}: bias and CCC per metric\n", q.round(2).to_string())
    from scipy.stats import wilcoxon
    base = d[(d.variant == "standard") & (d.fiducial == "peak")].set_index("subject")
    rng = np.random.default_rng(0); wins = []
    for (v, fid), g in d.groupby(["variant", "fiducial"], sort=False):
        if v == "standard" and fid == "peak":
            continue
        g = g.set_index("subject")
        for k in KEYS:
            e_std = (base[f"rppg_{k}"] - base[f"finger_std_{k}"]).abs()
            e_var = (g[f"rppg_{k}"] - g[f"finger_std_{k}"]).abs()
            diff = (e_std - e_var).dropna()
            boots = [np.median(rng.choice(diff.values, len(diff))) for _ in range(2000)]
            wins.append(dict(variant=v, fiducial=fid, metric=k, wins=int((diff > 0).sum()), n=len(diff), median_gain=diff.median(),
                             ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5),
                             p=wilcoxon(diff).pvalue if (diff != 0).any() else np.nan))
    wins = pd.DataFrame(wins); wins.to_csv(C.RES / "e0_real_wins.csv", index=False)
    print("\nREAL: recordings where |error vs true finger| is smaller than the standard peak's (RMSSD, SDNN)\n",
          wins[wins.metric.isin(["rmssd", "sdnn"])].round(3).to_string(index=False))


# ------------------------------------------------------------------ synthetic
def pulse_wave(beat_t, t):
    x = np.zeros_like(t)
    for b in beat_t:
        d = t - b
        x += np.where(d < 0, np.exp(-(d / 0.12) ** 2), np.exp(-(d / 0.25) ** 2))
    return x


def synth_beats(scenario, rng, n=120, ibi=0.652):
    k = np.arange(n); t = np.cumsum(np.r_[0.5, np.full(n - 1, ibi)])
    intervals = np.full(n - 1, ibi) + 0.025 * np.sin(2 * np.pi * 0.25 * t[1:])
    if scenario == "S2":
        intervals += rng.normal(0, 0.010, n - 1)
    if scenario == "S3":
        intervals += 0.010 * np.where(k[1:] % 2 == 0, 1, -1)
    if scenario == "S4":
        intervals[60] -= 0.180; intervals[61] += 0.180
    return np.cumsum(np.r_[0.5, intervals])


def premature_evidence(bt, true_b, i=61, tol=0.15):
    """S4: is there a detected beat within tol of the premature beat, and what share of its prematurity is left?
    Prematurity = median of the 5 preceding intervals - the interval ending at the premature beat (true: ~180 ms)."""
    if len(bt) < 8:
        return False, 0.0
    j = int(np.argmin(np.abs(bt - true_b[i])))
    normal = np.median(np.diff(true_b[i - 6:i]))
    true_prem = normal - (true_b[i] - true_b[i - 1])
    if j < 6 or abs(bt[j] - true_b[i]) > tol:
        return False, 0.0
    est_prem = np.median(np.diff(bt[j - 6:j])) - (bt[j] - bt[j - 1])
    return True, float(est_prem / true_prem)


def synthetic():
    fs = 30.0; rows = []; examples = {}
    for scen in ("S1", "S2", "S3", "S4"):
        for jit in (0.0, 0.015, 0.030):
            for seed in range(30):
                rng = np.random.default_rng(seed)
                true_b = synth_beats(scen, rng)
                t = np.arange(0, true_b[-1] + 1.0, 1 / fs)
                obs = true_b + rng.normal(0, jit, len(true_b)) if jit else true_b
                x = zs(pulse_wave(obs, t) + rng.normal(0, 0.15, len(t)))
                x = zs(bandpass(x, fs))
                truth = H.hrv(true_b[2:-2], clean=False)
                keep_ex = scen == "S4" and seed == 0 and jit == 0.015
                if keep_ex:
                    examples = dict(t=np.round(t, 4).tolist(), raw=np.round(x, 3).tolist(), true=np.round(true_b, 4).tolist(),
                                    premature=float(true_b[61]), variants={})
                for v in VARIANTS:
                    xv = variant(x, fs, v)
                    for fid in FIDUCIALS:
                        bt = beats.detect(xv, fs, fiducial=fid)
                        mm = match.match(true_b, bt, 0.3); off = match.offsets(mm)
                        bt = bt - (np.nanmedian(off) if np.isfinite(off).any() else 0.0)
                        bt = bt[(bt > true_b[2] - 0.2) & (bt < true_b[-3] + 0.2)]
                        c, vv, pr = match.match(true_b[2:-2], bt, 0.15)
                        h = H.hrv(bt, clean=False)
                        row = dict(scenario=scen, jitter_ms=1000 * jit, seed=seed, variant=v, fiducial=fid, n_beats=len(bt),
                                   n_true=len(true_b) - 4, missed_pct=100 * (len(c) - len(pr)) / len(c),
                                   extra_pct=100 * (len(vv) - len(pr)) / len(c))
                        for k in KEYS:
                            row[f"{k}_true"] = truth[k]; row[f"{k}_err"] = h[k] - truth[k]
                        if scen == "S4":
                            row["premature_found"], row["prematurity_kept"] = premature_evidence(bt, true_b)
                        rows.append(row)
                        if keep_ex:
                            examples["variants"][f"{v}|{fid}"] = dict(signal=np.round(xv, 3).tolist() if fid == "peak" else None,
                                                                    beats=np.round(bt, 4).tolist())
    d = pd.DataFrame(rows); d.to_csv(C.RES / "e0_synthetic.csv", index=False)
    import json
    (C.RES / "e0_examples.json").write_text(json.dumps(examples))
    pd.set_option("display.width", 250)
    print("\nSYNTHETIC: median RMSSD error (ms) vs truth; true RMSSD ~", d.groupby("scenario").rmssd_true.median().round(1).to_dict())
    print(d.pivot_table(index=["scenario", "jitter_ms"], columns=["fiducial", "variant"], values="rmssd_err", aggfunc="median").round(1).to_string())
    print("\nSYNTHETIC: missed / extra beats (% mean, all scenarios)")
    print(d.pivot_table(index="jitter_ms", columns=["fiducial", "variant"], values=["missed_pct", "extra_pct"], aggfunc="mean").round(2).to_string())
    print("\nSYNTHETIC S4: share of runs with a beat found at the premature beat, and median share of its 180 ms prematurity kept")
    s4 = d[d.scenario == "S4"]
    print(s4.pivot_table(index="jitter_ms", columns=["fiducial", "variant"], values="premature_found", aggfunc="mean").round(2).to_string())
    print(s4.pivot_table(index="jitter_ms", columns=["fiducial", "variant"], values="prematurity_kept", aggfunc="median").round(2).to_string())


if __name__ == "__main__":
    parts = sys.argv[1:] or ["real", "synthetic"]
    if "synthetic" in parts:
        synthetic()
    if "real" in parts:
        real()
