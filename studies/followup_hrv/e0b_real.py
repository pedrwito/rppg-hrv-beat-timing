"""E0b-real: do the E0b-synth conclusions hold on real arrhythmias? (D38, docs/followup_paper/E0_PLAN.md)

  python e0b_real.py [calibrate] [vitaldb] [mimic] [ubfc]     -> results/e0b_real/*.csv, examples.json, e0b_real.log

HOW THIS WAS MADE
  VITALDB (ectopic beats; VitalDB Arrhythmia Database, beat labels N / S / V from the ECG, validated by anesthesiologists)
    cases: the 25 with the most isolated atrial ectopics (S) and the 25 with the most isolated ventricular ectopics (V)
           (isolated = the two beats before and the one after are N, good signal quality)
    [ECG R-peak labels]  [finger PLETH, 500 Hz, monitor signal]
      -> reference filter 0.5-8 Hz (order 2, zero phase), as for the UBFC finger
      -> monitor spikes clipped (median +- 15 MAD) before filtering
      -> ECG-TO-PPG DELAY D per record: the delay at which the most R + D land within 40 ms of a PPG peak (VitalDB:
         0.75-0.87 s, longer than a beat at high HR because the monitor PLETH lags the ECG; ecg_to_ppg_delay)
      -> ECG-ANCHORED PULSES (truth): for each labelled beat, the PPG systolic peak = maximum of the filtered PLETH in
         [R + D - 0.25 s, min(R + D + 0.30 s, next R + D - 0.25 s)], kept only if it is a local maximum (not at the
         window edge); foot = minimum in the 0.4 s before the peak; amplitude = peak - foot; relative amplitude =
         amplitude / median amplitude of the N beats within +-15 beats; mid-upslope = (foot + peak) / 2 crossing.
         A pulse is PRESENT if its relative amplitude is >= 0.3 (Design choice).
      -> PART 1, pulse visibility: relative amplitude and pulse arrival time (peak - R) per beat type, on the clean signal;
         and whether MSPTDfast / the tracked detector on the clean 500 Hz PLETH finds each present pulse (+-0.1 s).
      -> PART 2, camera conditions: PLETH -> resampled to 30 Hz (polyphase, anti-aliased) -> z-score -> + white noise at
         three levels (clean; "ubfc_median"; "ubfc_worst") -> standard pulse filter 0.7-3.5 Hz, z-score, orient
         -> each timing method x fiducial (timing_methods.py: standard MSPTDfast, tracked, fixed +-0.3/0.5/0.75/1.0 Hz,
         hrprop, smooth_med3, smooth_ma5; peak and mid-upslope) -> constant offset removed (median matched offset)
         -> compared with the truth of the SAME fiducial (present pulses only): missed / extra beats (+-0.15 s), interval
         error RMS (extras also counted without those in the pause after an ectopic beat that has no clear pulse,
         where the detector may catch a small real pulse or the previous pulse's dicrotic wave), per ectopic beat found +
         prematurity kept (timing_methods.ectopic_evidence), full HRV set in 2-min
         windows (standard NN cleaning on truth and estimate, which removes ectopic-related intervals as HRV practice
         does) and RMSSD without cleaning (the irregularity the ectopics add).
         Exclusions (both sides): beats in rhythms other than N / patterned atrial or ventricular ectopy, beats flagged
         bad signal quality, U beats, ECG noise gaps > 2.5 s, and N beats without a present pulse (PPG artefact),
         each +-0.6 s around the beat's expected pulse time (R + D); an interval touching an exclusion is dropped.
  NOISE CALIBRATION (calibrate): the white-noise SD (relative to the clean pulse SD) at which the standard method's
    interval error RMS against the truth equals UBFC face POS: median 33.3 ms ("ubfc_median") and the median of the
    noisiest third 54.9 ms ("ubfc_worst") (results/e0c/per_video_quality.csv). Interval error, not SNR, is matched: on
    UBFC the de Haan SNR hardly predicts the interval error (r = 0.09). Calibrated on 8 V and 8 S cases, N beats only.
  MIMIC PERFORM AF (19 AF + 16 non-AF ICU patients, 20 min, PPG + ECG at 125 Hz; rhythm label per patient)
    ECG R-peaks (neurokit2 ecg_clean + ecg_peaks, method "neurokit") -> the same ECG-anchored pulse truth
      -> same camera conditions and methods -> 2-min windows: irregularity nRMSSD = RMSSD / mean NN on the raw series
         (range 0.3-2 s only, no 20 % rule: it would remove AF itself), AF flag nRMSSD > 0.10 (as in E0b-synth);
         sensitivity (AF windows flagged) and specificity (non-AF windows not flagged); full HRV set errors.
  UBFC (HR changes): face POS, every method x fiducial; |HR error| per 10 s segment vs the finger, all 50 recordings;
    d1_after_exercise (HR falling after exercise) reported separately.
  DESIGN CHOICES: the case selection (top 25 + 25 by isolated ectopics), the anchoring windows (0.08-0.65 s), the
    0.3 presence threshold, the +-15-beat amplitude reference, the noise model (white, calibrated on interval error),
    2-min windows, the exclusion rules, the AF flag threshold, the ECG detector for MIMIC, seeds (crc32 of case+level).
  REPRODUCE: python studies/followup_hrv/e0b_real.py calibrate vitaldb mimic ubfc
    (VitalDB waveforms are downloaded once per case with the vitaldb package and cached as the annotated window in
    data/external/vitaldb_arrhythmia/cache/; MIMIC from data/external/mimic_perform_af/extracted/).
  LIMITS: anaesthetised surgical (VitalDB) and ICU (MIMIC) patients, monitor-processed finger PPG resampled to 30 Hz with
    white noise: not a face video. The truth is the clean PPG pulse anchored on the ECG (pulse transit time variability
    is part of it). MIMIC AF labels are per patient, not per beat.
"""
from __future__ import annotations
import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

import common as C
import timing_methods as TM
from rppg import beats, match, hrv as H
from rppg.signal import bandpass, zs, orient, snr_db, dominant_hz

from rppg.paths import DATA
VDB = DATA / "data/external/vitaldb_arrhythmia"
VDB_ANN = next((VDB / "extracted").glob("vitaldb-arrhythmia-*")) if (VDB / "extracted").exists() else None
VDB_CACHE = VDB / "cache"
MIMIC = DATA / "data/external/mimic_perform_af/extracted"
OUT = C.RES / "e0b_real"
FS_SRC, FS_CAM = 500.0, 30.0
N_CASES = 25
LEVELS = ["clean", "ubfc_median", "ubfc_worst"]   # "ubfc_face" (real UBFC face noise, face_noise.py) exists but is NOT a default
                                                   # level: D50 showed no additive noise reproduces face video
TARGET_MS = {"ubfc_median": 33.3, "ubfc_worst": 54.9}
PRESENT = 0.3
PULSE_CHECKS = False        # D65 (set by e0i_paper_tables). A pulse is "present" only if it also is (a) at least
MIN_REC_HEIGHT = 0.2        # MIN_REC_HEIGHT x the median height of the normal pulses of the whole recording, and
ARRIVAL_TOL = 0.08          # (b) within ARRIVAL_TOL s of the expected arrival = running median, over ARRIVAL_BEATS
ARRIVAL_BEATS = 31          # normal pulses, of (pulse peak - R-peak - delay). Why: the PRESENT test compares a pulse
                            # with its neighbours only, so where the PPG is lost (VitalDB 6326 after minute 9: a flat
                            # line) or disordered, noise passed as pulses (audit of 16-17 Nov 2026).
MIN_PULSES = 200            # a record with fewer present pulses in usable rhythm is excluded (reported)
MIN_ALIGN = 0.5             # D47: a record where fewer than half the ECG beats land on a PPG peak at the record's
                            # delay is excluded (the ECG-anchored pulse truth is not reliable there). Chosen after
                            # MIMIC non-AF 012 (0.13) and 014 (0.44) were found misaligned; it also drops VitalDB 3009 (0.47)
AF_ALL_BEATS = True         # recordings in AF: True = every reference pulse is scored and an ECG beat without a clear
                            # pulse is simply absent from the reference (E0b-real to E0h). False = such a beat is left
                            # out with 0.6 s each side, as outside AF (D64, set by e0i_paper_tables: E0k showed that the
                            # intervals across missing pulses inflated the reference irregularity by about a third)
OK_RHYTHMS = {"N", "Patterned Atrial Ectopy", "Patterned Ventricular Ectopy"}
KIND = {"N": 0, "S": 1, "V": 2, "U": 3}
WIN_S = 120.0
WORKERS = min(6, C.WORKERS)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def seed_of(*k):
    return zlib.crc32(repr(k).encode())


# ================================================================== data
def vdb_cases():
    rows = []
    for f in sorted((VDB_ANN / "Annotation_Files").glob("*.csv")):
        a = pd.read_csv(f); a = a[a.beat_type.notna()].reset_index(drop=True)
        bt = a.beat_type.values; bad = a.bad_signal_quality.astype(bool).values
        iso = {"S": 0, "V": 0}
        for i in range(2, len(a) - 1):
            if bt[i] in iso and bt[i - 1] == "N" and bt[i - 2] == "N" and bt[i + 1] == "N" and not bad[i]:
                iso[bt[i]] += 1
        rows.append(dict(case=int(f.stem.split("_")[-1]), isoS=iso["S"], isoV=iso["V"]))
    d = pd.DataFrame(rows)
    v = d.sort_values("isoV", ascending=False).head(N_CASES).case.tolist()
    s = [c for c in d.sort_values("isoS", ascending=False).case if c not in v][:N_CASES]
    return d, s, v


def vdb_load(case):
    """Annotated window (+-5 s) of ECG II and PLETH at 500 Hz, cached; annotations with times relative to the window."""
    VDB_CACHE.mkdir(parents=True, exist_ok=True)
    f = VDB_CACHE / f"{case}.npz"
    a = pd.read_csv(VDB_ANN / "Annotation_Files" / f"Annotation_file_{case}.csv")
    a = a[a.beat_type.notna()].reset_index(drop=True)
    t0 = max(0.0, a.time_second.min() - 5); t1 = a.time_second.max() + 5
    if not f.exists():
        import vitaldb
        v = vitaldb.load_case(case, ["SNUADC/ECG_II", "SNUADC/PLETH"], 1 / FS_SRC)
        i0, i1 = int(t0 * FS_SRC), min(len(v), int(t1 * FS_SRC))
        np.savez_compressed(f, ecg=v[i0:i1, 0].astype(np.float32), pleth=v[i0:i1, 1].astype(np.float32), t0=t0)
    z = np.load(f)
    a = a.assign(t=a.time_second - float(z["t0"]))
    return z["ecg"].astype(float), z["pleth"].astype(float), a


def mimic_records():
    out = []
    for grp, af in (("mimic_perform_af_wfdb", True), ("mimic_perform_non_af_wfdb", False)):
        for h in sorted((MIMIC / grp).glob("*.hea")):
            out.append((str(h.with_suffix("")), af))
    return out


def mimic_load(path):
    import wfdb
    r = wfdb.rdrecord(path)
    names = [n.split(",")[0].strip().lower() for n in r.sig_name]      # e.g. "PPG, Fingertip PPG recorded using ..."
    ppg = r.p_signal[:, names.index("ppg")]; ecg = r.p_signal[:, names.index("ecg")]
    return np.nan_to_num(ecg), pd.Series(ppg).interpolate(limit_direction="both").values, float(r.fs)


CLIPPED_R_CENTRE = False    # D65 (set by e0i_paper_tables): where the stored ECG is clipped at its upper limit, the R-peak
                            # is the centre of the clipped stretch. In 6 MIMIC PERform recordings every R wave is
                            # clipped for 16-32 ms and the detector lands at a varying point of that flat top
                            # (non_af_004: RMSSD 9.5 ms as detected, 5.8 ms at the centre; audit of 17 Nov 2026).


def ecg_r_peaks(ecg, fs):
    import neurokit2 as nk
    c = nk.ecg_clean(ecg, sampling_rate=int(round(fs)))
    pk = np.asarray(nk.ecg_peaks(c, sampling_rate=int(round(fs)))[1]["ECG_R_Peaks"], int)
    if not CLIPPED_R_CENTRE or len(pk) == 0:
        return pk / fs
    e = np.asarray(ecg, float); top = np.max(e); out = pk.astype(float); n = len(e)
    for k, i in enumerate(pk):
        near = [j for j in range(max(i - 3, 0), min(i + 4, n)) if e[j] >= top]
        if not near:
            continue
        a = b = min(near, key=lambda j: abs(j - i))
        while a > 0 and e[a - 1] >= top:
            a -= 1
        while b < n - 1 and e[b + 1] >= top:
            b += 1
        out[k] = (a + b) / 2
    return out / fs


# ================================================================== truth: ECG-anchored pulses
def clean_ppg(pleth, fs):
    """Reference filter (0.5-8 Hz, order 2, zero phase) after clipping monitor spikes to median +- 15 MAD."""
    pleth = np.asarray(pleth, float)
    ok = np.isfinite(pleth)
    if ok.sum() < 10 * fs or np.nanstd(pleth) == 0:              # no PPG in this window: all zeros, no pulses found
        return np.zeros(len(pleth))
    if not ok.all():
        pleth = np.interp(np.arange(len(pleth)), np.flatnonzero(ok), pleth[ok])
    med = np.median(pleth); mad = np.median(np.abs(pleth - med)) + 1e-9
    return zs(bandpass(np.clip(pleth, med - 15 * mad, med + 15 * mad), fs, 0.5, 8.0, order=2))


def ecg_to_ppg_delay(r_t, y, fs):
    """Per-record delay D from ECG R-peak to the PPG systolic peak of the same beat: the D (0-1.6 s, 5 ms steps) at
    which the most R + D land within 40 ms of a PPG peak (tracked detector on the clean PPG). Candidates one beat apart
    also match in a regular rhythm; the irregular beats make the true one win (VitalDB: 0.75-0.87 s, monitor latency
    included)."""
    pk = beats.tracked_peaks(y, fs) / fs if np.std(y) > 0 else np.zeros(0)
    if len(pk) < 10:
        return 0.0, 0.0
    best = (-1.0, 0.0)
    for D in np.arange(0.0, 1.6, 0.005):
        j = np.clip(np.searchsorted(pk, r_t + D), 1, len(pk) - 1)
        share = float((np.minimum(np.abs(pk[j] - r_t - D), np.abs(pk[j - 1] - r_t - D)) < 0.04).mean())
        if share > best[0]:
            best = (share, float(D))
    return best[1], best[0]


def anchored_pulses(r_t, kind, pleth, fs):
    """Per ECG beat: PPG peak and mid-upslope times, relative amplitude, presence (see module docstring)."""
    y = clean_ppg(pleth, fs)
    D, share = ecg_to_ppg_delay(r_t, y, fs)
    n = len(r_t); pk = np.full(n, np.nan); mid = np.full(n, np.nan); amp = np.zeros(n)
    for i, r in enumerate(r_t):
        hi = r + D + 0.30
        if i + 1 < n:
            hi = min(hi, r_t[i + 1] + D - 0.25)
        a = max(int((r + D - 0.25) * fs), 1); b = min(int(hi * fs), len(y) - 2)
        if b - a < 5:
            continue
        j = a + int(np.argmax(y[a:b]))
        if j <= a + 1 or j >= b - 2:                      # not a local maximum inside the window: no pulse
            continue
        f0 = max(0, j - int(0.4 * fs)); f = f0 + int(np.argmin(y[f0:j + 1]))
        if j - f < 2:
            continue
        amp[i] = y[j] - y[f]
        y0, y1, y2 = y[j - 1], y[j], y[j + 1]; den = y0 - 2 * y1 + y2
        pk[i] = (j + (0.5 * (y0 - y2) / den if den != 0 else 0.0)) / fs
        level = 0.5 * (y[f] + y[j]); k = j - 1
        while k > f and y[k] > level:
            k -= 1
        mid[i] = (k + (level - y[k]) / (y[k + 1] - y[k])) / fs
    rel = np.full(n, np.nan)
    nn = np.flatnonzero((np.asarray(kind) == 0) & (amp > 0))
    for i in range(n):
        near = nn[np.abs(nn - i) <= 15]
        if len(near) >= 3:
            rel[i] = amp[i] / np.median(amp[near])
    present = np.isfinite(pk) & (rel >= PRESENT)
    tall = np.ones(n, bool); on_time = np.ones(n, bool)
    if PULSE_CHECKS:
        kn = np.asarray(kind) == 0
        ref_amp = np.median(amp[kn & (amp > 0)]) if (kn & (amp > 0)).any() else np.nan
        tall = amp >= MIN_REC_HEIGHT * ref_amp
        dev = pk - np.asarray(r_t, float) - D
        base = np.flatnonzero(present & tall & kn)                    # normal pulses that define the expected arrival
        if len(base) >= 5:
            run = pd.Series(dev[base]).rolling(ARRIVAL_BEATS, center=True, min_periods=5).median().values
            run = np.where(np.isfinite(run), run, np.nanmedian(dev[base]))
            on_time = np.abs(dev - np.interp(np.arange(n), base, run)) <= ARRIVAL_TOL
        present = present & tall & on_time
    return dict(peak=pk, midup=mid, amp=amp, rel=rel, present=present, y=y, delay=D, delay_share=share, tall=tall, on_time=on_time)


def exclusions(a_t, kind, ok, gaps=2.5, pad=0.6):
    """Intervals to drop: not-ok beats +- pad, and gaps between annotated beats longer than `gaps` seconds."""
    ex = [(t - pad, t + pad) for t in a_t[~ok]]
    d = np.diff(a_t)
    ex += [(a_t[i], a_t[i + 1]) for i in np.flatnonzero(d > gaps)]
    ex.sort(); merged = []
    for g in ex:
        if merged and g[0] <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], g[1]))
        else:
            merged.append(g)
    return merged


def merge_intervals(ex):
    """Sorted union of (start, end) intervals."""
    out = []
    for g in sorted(ex):
        if out and g[0] <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], g[1]))
        else:
            out.append(tuple(g))
    return out


# ================================================================== camera conditions
def camera(pleth, fs_src, noise_sd, seed, beat_t=None):
    """Finger PLETH as a 30 fps rPPG-like pulse: resample, z-score, add noise, standard pulse filter, orient.
    noise_sd: white-noise SD (relative to the z-scored pulse), or "face": real UBFC face noise laid beat by beat on this
    record's beats beat_t (pulse time, s; face_noise.track_beats, D50), or "face_time": the same noise on the UBFC
    time axis (face_noise.track; validation only). Face noise is scaled by the pulse's SD in the standard band, so the
    record keeps the source video's noise-to-pulse ratio."""
    up, down = (3, 50) if fs_src == 500 else (6, 25)            # 500 -> 30 Hz, 125 -> 30 Hz
    x = zs(resample_poly(bandpass(pleth, fs_src, 0.3, 12.0, order=2), up, down))
    if isinstance(noise_sd, str):
        import face_noise
        n, _ = face_noise.track_beats(len(x), beat_t, seed) if noise_sd == "face" else face_noise.track(len(x), seed)
        x = x + n * np.std(bandpass(x, FS_CAM))
    elif noise_sd > 0:
        x = x + np.random.default_rng(seed).normal(0, noise_sd, len(x))
    return orient(zs(bandpass(x, FS_CAM)))


def run_method(x, truth_t, m, fid, excl):
    """Beats of one method, offset removed against the truth; returns (method output, detected beats)."""
    bt, det = TM.estimate(x, FS_CAM, m, fid, with_detected=True)
    keep = ~H.in_intervals(det, excl)
    o = 0.0
    mm = match.match(truth_t, det[keep], 0.35); off = match.offsets(mm)
    if np.isfinite(off).any():
        o = float(np.nanmedian(off))
    return bt - o, det - o


def beat_scores(truth_t, det, excl, t0, t1, ambiguous=()):
    """Missed / extra beats and interval error. `ambiguous`: zones after an ectopic beat without a clear pulse
    (expected pulse time -0.3 to +1.0 s); an extra beat there may be a small real ectopic pulse or the previous pulse's
    dicrotic wave, so extras are also reported without them (extra_clear_pct)."""
    tr = truth_t[~H.in_intervals(truth_t, excl)]; dv = det[~H.in_intervals(det, excl)]
    m = match.match(tr, dv, 0.15); c, v, pr = m
    cm = np.zeros(len(c), bool); vm = np.zeros(len(v), bool); cm[pr[:, 0]] = True; vm[pr[:, 1]] = True
    ci = (c >= t0) & (c <= t1); vi = (v >= t0) & (v <= t1)
    amb = H.in_intervals(v, ambiguous) if len(ambiguous) else np.zeros(len(v), bool)
    err, mid = match.interval_errors(m, excl)
    err = 1000 * err[(mid >= t0) & (mid <= t1)]
    n = max(1, ci.sum())
    return dict(missed_pct=100 * (ci & ~cm).sum() / n, extra_pct=100 * (vi & ~vm).sum() / n,
                extra_clear_pct=100 * (vi & ~vm & ~amb).sum() / n,
                ibi_rms_ms=float(np.sqrt(np.mean(err ** 2))) if len(err) > 2 else np.nan)


def windows(t0, t1, excl):
    out = []
    for w0 in np.arange(t0, t1 - WIN_S + 1e-9, WIN_S):
        w1 = w0 + WIN_S
        lost = sum(max(0.0, min(w1, g1) - max(w0, g0)) for g0, g1 in excl)
        if WIN_S - lost >= 90:
            out.append((w0, w1))
    return out


def hrv_rows(truth_t, bt, excl, clean=True):
    rows = []
    t0, t1 = truth_t.min() + 2, truth_t.max() - 2
    for w0, w1 in windows(t0, t1, excl):
        tw = truth_t[(truth_t >= w0) & (truth_t < w1)]; ew = bt[(bt >= w0) & (bt < w1)]
        ht = H.hrv(tw, excl, clean=clean); he = H.hrv(ew, excl, clean=clean)
        r = dict(w0=w0)
        for k in H.HRV_KEYS:
            r[f"{k}_true"] = ht[k]; r[f"{k}_err"] = he[k] - ht[k]
        rt = H.hrv(tw, excl, clean=False); re_ = H.hrv(ew, excl, clean=False)
        r["rmssd_raw_true"] = rt["rmssd"]; r["rmssd_raw_err"] = re_["rmssd"] - rt["rmssd"]
        r["nrmssd_true"] = rt["rmssd"] / (60000 / rt["hr"]) if np.isfinite(rt["hr"]) else np.nan
        r["nrmssd_est"] = re_["rmssd"] / (60000 / re_["hr"]) if np.isfinite(re_["hr"]) else np.nan
        rows.append(r)
    return rows


# ================================================================== calibration
def calib_work(args):
    case, sds = args
    ecg, pleth, a = vdb_load(case)
    kind = a.beat_type.map(KIND).values; r_t = a.t.values
    P = anchored_pulses(r_t, kind, pleth, FS_SRC)
    ok = (kind == 0) & P["present"] & a.rhythm_label.isin(OK_RHYTHMS).values & ~a.bad_signal_quality.astype(bool).values
    excl = exclusions(r_t + P["delay"], kind, ok)          # in PPG time: pulses arrive D after the R-peak
    truth = P["peak"][ok & np.isfinite(P["peak"])]
    if len(truth) < MIN_PULSES:
        return []
    out = []
    for sd in sds:
        x = camera(pleth, FS_SRC, sd, seed_of(case, "calib", sd))
        bt, det = run_method(x, truth, "standard", "peak", excl)
        out.append(dict(case=case, noise_sd=sd, **beat_scores(truth, det, excl, truth.min() + 2, truth.max() - 2)))
    return out


def calibrate():
    d, s, v = vdb_cases()
    sds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5]
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.map(calib_work, [(c, sds) for c in s[:8] + v[:8]]) for r in rs]
    c = pd.DataFrame(rows); c.to_csv(OUT / "calibration.csv", index=False)
    g = c.groupby("noise_sd")[["ibi_rms_ms", "missed_pct", "extra_pct"]].median()
    say("\nCALIBRATION: standard (MSPTDfast, peak) on 30 Hz PLETH + white noise, N beats of 16 cases (median)")
    say(g.round(2).to_string())
    lv = {}
    for name, target in TARGET_MS.items():
        lv[name] = float(np.interp(target, g.ibi_rms_ms.values, g.index.values))
    lv["clean"] = 0.0
    say("noise SD per level:", {k: round(x, 3) for k, x in lv.items()})
    (OUT / "noise_levels.json").write_text(json.dumps(lv))
    return lv


def add_face(lv):
    """The calibrated white-noise levels plus the real face-noise level (not calibrated: each record gets one UBFC
    video's own noise-to-pulse ratio)."""
    return {**lv, "ubfc_face": "face"}


def levels():
    return add_face(json.loads((OUT / "noise_levels.json").read_text()))


# ================================================================== VitalDB
def vdb_work(args):
    try:
        return _vdb_work(args)
    except Exception as e:                                    # one bad record must not stop the run: report it
        return [], [], [], [], dict(excluded=args[0], present=-1, error=f"{type(e).__name__}: {e}"[:160])


def _vdb_work(args):
    case, group, lv, want_ex = args
    ecg, pleth, a = vdb_load(case)
    kind = a.beat_type.map(KIND).values; r_t = a.t.values
    P = anchored_pulses(r_t, kind, pleth, FS_SRC)
    rhythm_ok = a.rhythm_label.isin(OK_RHYTHMS).values & ~a.bad_signal_quality.astype(bool).values & (kind != 3)
    ok = rhythm_ok & ((kind != 0) | P["present"])            # N beats without a pulse = PPG artefact -> excluded
    excl = exclusions(r_t + P["delay"], kind, ok)          # in PPG time: pulses arrive D after the R-peak
    # ---- part 1: pulse visibility per beat (clean 500 Hz)
    y = P["y"]
    det_m = beats.to_times(beats.msptdfast(y, FS_SRC)[0].astype(float), np.arange(len(y)) / FS_SRC)
    det_t = beats.to_times(beats.tracked_peaks(y, FS_SRC).astype(float), np.arange(len(y)) / FS_SRC)
    iso = np.zeros(len(a), bool)
    bt_ = a.beat_type.values
    for i in range(2, len(a) - 1):
        iso[i] = bt_[i - 1] == "N" and bt_[i - 2] == "N" and bt_[i + 1] == "N"
    pn = np.nanmedian((P["peak"] - r_t)[(kind == 0) & P["present"]])
    vis = []
    for i in np.flatnonzero(rhythm_ok & np.isin(kind, [0, 1, 2])):
        if kind[i] == 0 and not (iso[min(i + 1, len(a) - 1)] or i % 10 == 0):
            continue                                          # N beats: a 10 % sample plus those just before an ectopic
        pkt = P["peak"][i]
        row = dict(case=case, group=group, beat=i, kind="NSV"[kind[i]], isolated=bool(iso[i]), rel_amp=P["rel"][i],
                   present=bool(P["present"][i]), pat_ms=1000 * (pkt - r_t[i]) if np.isfinite(pkt) else np.nan,
                   pat_vs_normal_ms=1000 * (pkt - r_t[i] - pn) if np.isfinite(pkt) else np.nan,
                   prematurity_ms=1000 * ((r_t[i - 1] - r_t[i - 2]) - (r_t[i] - r_t[i - 1])) if i >= 2 else np.nan)
        if np.isfinite(pkt):
            row["msptdfast_found"] = bool(np.min(np.abs(det_m - pkt)) <= 0.1) if len(det_m) else False
            row["tracked_found"] = bool(np.min(np.abs(det_t - pkt)) <= 0.1) if len(det_t) else False
        row.update(delay_s=P["delay"], delay_share=P["delay_share"])
        vis.append(row)
    # ---- part 2: camera conditions
    pres = P["present"] & rhythm_ok
    amb = [(t - 0.3, t + 1.0) for t in (r_t + P["delay"])[(kind > 0) & (kind < 3) & ~P["present"] & rhythm_ok]]
    rows, hrows, erows = [], [], []
    ex = None
    if pres.sum() < MIN_PULSES or P["delay_share"] < MIN_ALIGN:   # PLETH missing/flat, or ECG-PPG alignment failed
        return vis, [], [], [], dict(excluded=case, present=int(pres.sum()), error=f"alignment share {P['delay_share']:.2f}")
    for level in LEVELS:
        x = camera(pleth, FS_SRC, lv[level], seed_of(case, level), r_t + P["delay"])
        for fid in TM.FIDUCIALS:
            use = pres & np.isfinite(P[fid])
            truth = P[fid][use]; tkind = kind[use]; tiso = iso[use]
            t0, t1 = truth.min() + 2, truth.max() - 2
            for m in TM.METHODS:
                bt, det = run_method(x, truth, m, fid, excl)
                rows.append(dict(case=case, group=group, level=level, method=m, fiducial=fid,
                                 **beat_scores(truth, det, excl, t0, t1, amb)))
                for K, name in ((1, "S"), (2, "V")):
                    sel = ((tkind == K) & tiso).astype(int)
                    for i, found, kept in TM.ectopic_evidence(truth, sel, det, bt_values=bt, with_index=True):
                        if H.in_intervals([truth[i]], excl)[0]:
                            continue
                        erows.append(dict(case=case, group=group, level=level, method=m, fiducial=fid, kind=name,
                                          rel_amp=P["rel"][use][i], found=found, kept=kept))
                for r in hrv_rows(truth, bt, excl):
                    hrows.append(dict(case=case, group=group, level=level, method=m, fiducial=fid, **r))
                if level == "ubfc_median" and want_ex:
                    ex = ex or vdb_example(case, group, a, r_t, kind, P, ecg, x)
                    ex["beats"][f"{m}|{fid}"] = np.round(bt, 3).tolist()
                    if fid == "peak" and m in TM.BANDS:
                        ex["filtered"][m] = np.round(TM.filtered(x, FS_CAM, m), 3).tolist()
    if ex is not None:
        _crop_example(ex)
    return vis, rows, hrows, erows, ex


def vdb_example(case, group, a, r_t, kind, P, ecg, x):
    """A 24 s stretch around the first isolated ectopic of the case's group type after 60 s (cropped later)."""
    K = 1 if group == "S" else 2
    bt_ = a.beat_type.values
    cands = [i for i in range(3, len(a) - 3) if kind[i] == K and bt_[i - 1] == "N" and bt_[i - 2] == "N" and bt_[i + 1] == "N"
             and r_t[i] > 60]
    i = cands[0] if cands else len(a) // 2
    w0 = r_t[i] - 12
    return dict(source="VitalDB", case=case, group=group, w0=float(w0), w1=float(w0 + 24), fs_cam=FS_CAM,
                ecg=ecg, pleth=P["y"], x=x, r_t=r_t, kind=kind, peak=P["peak"], midup=P["midup"], rel=P["rel"],
                present=P["present"], focus=float(r_t[i]), beats={}, filtered={}, fs_src=FS_SRC)


def _crop_example(ex):
    w0, w1 = ex["w0"], ex["w1"]; fs = ex["fs_src"]
    i0, i1 = int(w0 * fs), int(w1 * fs)
    ex["ecg"] = np.round(zs(ex["ecg"])[i0:i1:4], 3).tolist(); ex["ecg_fs"] = fs / 4
    ex["pleth"] = np.round(ex["pleth"][i0:i1:5], 3).tolist(); ex["pleth_fs"] = fs / 5
    c0, c1 = int(w0 * FS_CAM), int(w1 * FS_CAM)
    ex["x"] = np.round(ex["x"][c0:c1], 3).tolist(); ex["x_t0"] = c0 / FS_CAM
    ex["filtered"] = {k: v[c0:c1] for k, v in ex["filtered"].items()}
    sel = (ex["r_t"] >= w0) & (ex["r_t"] <= w1)
    for k in ("r_t", "kind", "peak", "midup", "rel", "present"):
        v = np.asarray(ex[k])[sel]
        ex[k] = [None if (isinstance(z, float) and not np.isfinite(z)) else (round(float(z), 3) if k != "present" and k != "kind" else (int(z) if k == "kind" else bool(z))) for z in v]
    ex["beats"] = {k: [b for b in v if w0 <= b <= w1] for k, v in ex["beats"].items()}
    ex.pop("fs_src")


def vitaldb():
    d, s, v = vdb_cases()
    lv = levels()
    ex_cases = set(s[:2] + v[:2])
    jobs = [(c, "S", lv, c in ex_cases) for c in s] + [(c, "V", lv, c in ex_cases) for c in v]
    vis, rows, hrows, erows, exs = [], [], [], [], []
    with Pool(WORKERS) as pool:
        for a_, b_, c_, d_, e_ in pool.imap_unordered(vdb_work, jobs):
            vis += a_; rows += b_; hrows += c_; erows += d_
            if e_ is not None and "excluded" in e_:
                say("  EXCLUDED case", e_["excluded"], "- present pulses in usable rhythm:", e_["present"], e_.get("error", "")); continue
            if e_ is not None:
                exs.append(e_)
            say("  done case", a_[0]["case"] if a_ else "?")
    vis, rows, hrows, erows = map(pd.DataFrame, (vis, rows, hrows, erows))
    vis = vis[vis.case.isin(rows.case.unique())]              # records without usable PPG are excluded everywhere
    vis.to_csv(OUT / "vitaldb_pulse_visibility.csv", index=False); rows.to_csv(OUT / "vitaldb_beats.csv", index=False)
    hrows.to_csv(OUT / "vitaldb_hrv_windows.csv", index=False); erows.to_csv(OUT / "vitaldb_ectopics.csv", index=False)
    (OUT / "examples_vitaldb.json").write_text(json.dumps(exs, default=float))
    summarise_vitaldb(vis, rows, hrows, erows)


def summarise_vitaldb(vis, rows, hrows, erows):
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    say("\nVITALDB PART 1: pulse visibility on the clean finger PLETH (ECG-anchored), per beat type")
    iv = vis[(vis.kind == "N") | vis.isolated]
    g = iv.groupby("kind")
    say(pd.DataFrame(dict(n=g.size(), rel_amp_median=g.rel_amp.median(), rel_amp_p10=g.rel_amp.quantile(0.1),
                          present_pct=100 * g.present.mean(), prematurity_ms=g.prematurity_ms.median(),
                          pat_vs_normal_ms=g.pat_vs_normal_ms.median(),
                          msptdfast_found_pct=100 * g.msptdfast_found.mean(), tracked_found_pct=100 * g.tracked_found.mean())).round(2).to_string())
    say("relative amplitude bins (% of isolated ectopics):")
    bins = pd.cut(iv.rel_amp.fillna(0), [-1, 0.3, 0.6, 0.9, 99], labels=["<0.3 (absent)", "0.3-0.6", "0.6-0.9", ">=0.9"])
    say((100 * pd.crosstab(iv.kind, bins, normalize="index")).round(1).to_string())
    say("\nVITALDB PART 2: missed / extra / interval error (median over cases), by level")
    rows = rows.assign(col=rows.method + "|" + rows.fiducial)
    for k in ("missed_pct", "extra_pct", "ibi_rms_ms"):
        say(f"\n{k}"); say(rows.pivot_table(index="col", columns="level", values=k, aggfunc="median")[LEVELS].round(2).to_string())
    e = erows.assign(col=erows.method + "|" + erows.fiducial)
    say("\nECTOPICS: share found (+-0.15 s) and median prematurity kept, by kind and level")
    say(e.pivot_table(index="col", columns=["kind", "level"], values="found", aggfunc="mean").round(2).to_string())
    say(e.pivot_table(index="col", columns=["kind", "level"], values="kept", aggfunc="median").round(2).to_string())
    say("\nECTOPICS at ubfc_median by pulse strength (share found)")
    em = e[e.level == "ubfc_median"].assign(b=pd.cut(e.rel_amp, [0.3, 0.6, 0.9, 99], labels=["0.3-0.6", "0.6-0.9", ">=0.9"]))
    say(em.pivot_table(index="col", columns=["kind", "b"], values="found", aggfunc="mean", observed=True).round(2).to_string())
    h = hrows.assign(col=hrows.method + "|" + hrows.fiducial)
    say("\nHRV error per 2-min window (median), level ubfc_median; NN cleaned (ectopic intervals removed) + raw RMSSD")
    cols = [f"{k}_err" for k in H.HRV_KEYS] + ["rmssd_raw_err"]
    say(h[h.level == "ubfc_median"].groupby("col")[cols].median().round(2).to_string())
    say("true values (median of windows):", h[(h.level == "clean") & (h.col == "standard|peak")][[f"{k}_true" for k in H.HRV_KEYS] + ["rmssd_raw_true"]].median().round(2).to_dict())


# ================================================================== MIMIC PERform AF
def mimic_work(args):
    try:
        return _mimic_work(args)
    except Exception as e:
        return [], [], None, dict(record=Path(args[0]).name, af=args[1], excluded=True, error=f"{type(e).__name__}: {e}"[:160])


def _mimic_work(args):
    path, af, lv, want_ex = args
    ecg, ppg, fs = mimic_load(path)
    r_t = ecg_r_peaks(ecg, fs); kind = np.zeros(len(r_t), int)
    P = anchored_pulses(r_t, kind, ppg, fs)
    # no rhythm labels per beat: exclude only N "beats" without a pulse and gaps
    keep_all = af and AF_ALL_BEATS
    ok = P["present"] if not keep_all else np.ones(len(r_t), bool)
    excl = exclusions(r_t + P["delay"], kind, ok, gaps=2.5 if not keep_all else 3.0)   # in PPG time
    name = Path(path).name
    rows, hrows = [], []
    ex = None
    if P["present"].sum() < MIN_PULSES or P["delay_share"] < MIN_ALIGN:    # D47: alignment check
        return [], [], None, dict(record=name, af=af, n_beats=len(r_t), present_pct=100 * float(np.mean(P["present"])),
                                  delay_share=P["delay_share"], excluded=True)
    for level in LEVELS:
        x = camera(ppg, fs, lv[level], seed_of(name, level), r_t + P["delay"])
        for fid in TM.FIDUCIALS:
            truth = P[fid][P["present"] & np.isfinite(P[fid])]
            t0, t1 = truth.min() + 2, truth.max() - 2
            for m in TM.METHODS:
                bt, det = run_method(x, truth, m, fid, excl)
                rows.append(dict(record=name, af=af, level=level, method=m, fiducial=fid, **beat_scores(truth, det, excl, t0, t1)))
                for r in hrv_rows(truth, bt, excl, clean=not af):
                    hrows.append(dict(record=name, af=af, level=level, method=m, fiducial=fid, **r))
                if level == "ubfc_median" and want_ex:
                    if ex is None:
                        w0 = float(r_t[len(r_t) // 2])
                        ex = dict(source="MIMIC PERform", case=name, group="AF" if af else "non-AF", w0=w0, w1=w0 + 24,
                                  fs_cam=FS_CAM, ecg=ecg, pleth=P["y"], x=x, r_t=r_t, kind=kind, peak=P["peak"],
                                  midup=P["midup"], rel=P["rel"], present=P["present"], focus=w0 + 12, beats={},
                                  filtered={}, fs_src=fs)
                    ex["beats"][f"{m}|{fid}"] = np.round(bt, 3).tolist()
                    if fid == "peak" and m in TM.BANDS:
                        ex["filtered"][m] = np.round(TM.filtered(x, FS_CAM, m), 3).tolist()
    if ex is not None:
        fs_ = ex["fs_src"]; w0, w1 = ex["w0"], ex["w1"]; i0, i1 = int(w0 * fs_), int(w1 * fs_)
        ex["ecg"] = np.round(zs(ex["ecg"])[i0:i1], 3).tolist(); ex["ecg_fs"] = fs_
        ex["pleth"] = np.round(ex["pleth"][i0:i1], 3).tolist(); ex["pleth_fs"] = fs_
        c0, c1 = int(w0 * FS_CAM), int(w1 * FS_CAM)
        ex["x"] = np.round(ex["x"][c0:c1], 3).tolist(); ex["x_t0"] = c0 / FS_CAM
        ex["filtered"] = {k: v[c0:c1] for k, v in ex["filtered"].items()}
        sel = (ex["r_t"] >= w0) & (ex["r_t"] <= w1)
        for k in ("r_t", "peak", "midup", "rel"):
            ex[k] = [None if not np.isfinite(z) else round(float(z), 3) for z in np.asarray(ex[k])[sel]]
        ex["kind"] = [0] * int(sel.sum()); ex["present"] = [bool(z) for z in np.asarray(ex["present"])[sel]]
        ex["beats"] = {k: [b for b in v if w0 <= b <= w1] for k, v in ex["beats"].items()}
        ex.pop("fs_src")
    pres = float(np.mean(P["present"]))
    return rows, hrows, ex, dict(record=name, af=af, n_beats=len(r_t), present_pct=100 * pres,
                                 hr=60 / np.median(np.diff(r_t)), delay_s=P["delay"], delay_share=P["delay_share"])


def mimic():
    lv = levels(); recs = mimic_records()
    ex_recs = {[p for p, af in recs if af][0], [p for p, af in recs if not af][0]}
    rows, hrows, exs, meta = [], [], [], []
    with Pool(WORKERS) as pool:
        for r_, h_, e_, m_ in pool.imap_unordered(mimic_work, [(p, af, lv, p in ex_recs) for p, af in recs]):
            rows += r_; hrows += h_; meta.append(m_)
            if e_ is not None:
                exs.append(e_)
    rows, hrows, meta = map(pd.DataFrame, (rows, hrows, meta))
    if "excluded" in meta:
        for _, m in meta[meta.excluded.fillna(False).astype(bool)].iterrows():
            say("  EXCLUDED record", m.record, m.get("error", ""))
    rows.to_csv(OUT / "mimic_beats.csv", index=False); hrows.to_csv(OUT / "mimic_hrv_windows.csv", index=False)
    meta.to_csv(OUT / "mimic_records.csv", index=False)
    (OUT / "examples_mimic.json").write_text(json.dumps(exs, default=float))
    say("\nMIMIC PERform AF: records", meta.groupby("af").agg(n=("record", "size"), present_pct=("present_pct", "median"),
                                                             hr=("hr", "median")).round(1).to_dict())
    h = hrows.assign(col=hrows.method + "|" + hrows.fiducial, flag=lambda z: z.nrmssd_est > 0.10, tflag=lambda z: z.nrmssd_true > 0.10)
    say("\nAF flag (nRMSSD > 0.10, 2-min windows): truth flags AF windows", round(h[h.af & (h.col == "standard|peak") & (h.level == "clean")].tflag.mean(), 3),
        "and non-AF windows", round(h[~h.af & (h.col == "standard|peak") & (h.level == "clean")].tflag.mean(), 3))
    sens = h[h.af].pivot_table(index="col", columns="level", values="flag", aggfunc="mean")[LEVELS]
    spec = 1 - h[~h.af].pivot_table(index="col", columns="level", values="flag", aggfunc="mean")[LEVELS]
    say("sensitivity (AF windows flagged)\n" + sens.round(3).to_string())
    say("specificity (non-AF windows not flagged)\n" + spec.round(3).to_string())
    say("\nAF windows: nRMSSD estimated (median; true median %.3f)" % h[h.af & (h.level == "clean") & (h.col == "standard|peak")].nrmssd_true.median())
    say(h[h.af].pivot_table(index="col", columns="level", values="nrmssd_est", aggfunc="median")[LEVELS].round(3).to_string())
    b = rows.assign(col=rows.method + "|" + rows.fiducial)
    say("\nmissed / extra (median), AF and non-AF, level ubfc_median")
    say(b[b.level == "ubfc_median"].pivot_table(index="col", columns="af", values=["missed_pct", "extra_pct", "ibi_rms_ms"], aggfunc="median").round(2).to_string())
    say("\nnon-AF HRV error per 2-min window (median), level ubfc_median")
    say(h[~h.af & (h.level == "ubfc_median")].groupby("col")[[f"{k}_err" for k in H.HRV_KEYS]].median().round(2).to_string())
    say("\nAF HRV error per 2-min window (median, raw series), level ubfc_median")
    say(h[h.af & (h.level == "ubfc_median")].groupby("col")[[f"{k}_err" for k in H.HRV_KEYS]].median().round(2).to_string())


# ================================================================== UBFC HR changes
def ubfc_work(s):
    R = C.ref(s); fs = C.fs(s); tr = C.traces(s)["face"]; t = C.times(s, len(tr)); x = C.pulse_of(s, tr)
    fb = R["beats"]
    rows = []
    for m in TM.METHODS:
        for fid in TM.FIDUCIALS:
            bt = TM.estimate(x, fs, m, fid, times=t) - R["delay"]
            for s0 in np.arange(R["t0"], R["t1"] - 10 + 1e-9, 10):
                tb = fb[(fb >= s0) & (fb < s0 + 10)]; eb = bt[(bt >= s0) & (bt < s0 + 10)]
                if len(tb) > 3 and len(eb) > 3 and not H.in_intervals([s0 + 5], R["exclude"])[0]:
                    rows.append(dict(subject=s, method=m, fiducial=fid, s0=s0, hr_true=60 / np.median(np.diff(tb)),
                                     hr_err=60 / np.median(np.diff(eb)) - 60 / np.median(np.diff(tb))))
    return rows


def ubfc():
    with Pool(WORKERS) as pool:
        d = pd.DataFrame([r for rs in pool.map(ubfc_work, C.subjects()) for r in rs])
    d.to_csv(OUT / "ubfc_hr_segments.csv", index=False)
    d = d.assign(col=d.method + "|" + d.fiducial, a=d.hr_err.abs())
    rng = d[(d.col == "standard|peak")].groupby("subject").hr_true.agg(lambda v: v.max() - v.min())
    top = rng.sort_values(ascending=False).head(5)
    say("\nUBFC HR change: largest HR range across 10 s segments (bpm):", top.round(1).to_dict())
    say("mean |HR error| per 10 s segment (bpm): all recordings / the 5 with the largest HR change / d1_after_exercise")
    out = pd.DataFrame(dict(all=d.groupby("col").a.mean(), top5=d[d.subject.isin(top.index)].groupby("col").a.mean(),
                            after_exercise=d[d.subject == "d1_after_exercise"].groupby("col").a.mean()))
    say(out.round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["calibrate", "vitaldb", "mimic", "ubfc"]
    if "calibrate" in parts:
        calibrate()
    if "vitaldb" in parts:
        vitaldb()
    if "mimic" in parts:
        mimic()
    if "ubfc" in parts:
        ubfc()
    (OUT / ("e0b_real_" + "_".join(parts) + ".log")).write_text("\n".join(LOG), encoding="utf-8")
