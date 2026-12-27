"""Unit checks for the shared pipeline (rppg/). Run: python -m pytest tests/test_rppg.py -q"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rppg import beats, hrv, match, methods, score, signal, ubfc, paths  # noqa: E402

HAVE_UBFC = (paths.UBFC / "DATASET_2" / "subject15" / "ground_truth.txt").exists()


def pulse_train(beat_times, t, rise=0.12, fall=0.25):
    """Asymmetric pulse (fast rise, slow fall, finger-PPG-like widths) peaking exactly at each beat time."""
    x = np.zeros_like(t)
    for b in beat_times:
        d = t - b
        x += np.where(d < 0, np.exp(-(d / rise) ** 2), np.exp(-(d / fall) ** 2))
    return x


# ------------------------------------------------------------------ methods match rPPG-Toolbox
def _toolbox():
    sys.path.insert(0, str(paths.TOOLBOX))
    if not hasattr(np, "mat"):
        np.mat = np.asmatrix
    from unsupervised_methods.methods.POS_WANG import POS_WANG
    from unsupervised_methods.methods.CHROME_DEHAAN import CHROME_DEHAAN
    return POS_WANG, CHROME_DEHAAN


def _rgb(n=600, fs=30.0, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(n) / fs
    return 120 + np.c_[np.sin(2 * np.pi * 1.2 * t), 1.5 * np.sin(2 * np.pi * 1.2 * t + 0.3), np.sin(2 * np.pi * 1.2 * t - 0.2)] \
        + rng.normal(0, 0.5, (n, 3)) + np.linspace(0, 5, n)[:, None]


@pytest.mark.skipif(not paths.TOOLBOX.exists(), reason="rPPG-Toolbox not present")
def test_pos_and_chrom_equal_toolbox():
    POS_WANG, CHROME_DEHAAN = _toolbox()
    rgb = _rgb()
    ref = np.asarray(POS_WANG(rgb[:, None, None, :], 30.0), float).reshape(-1)
    assert np.max(np.abs(ref - methods.pos(rgb, 30.0))) / np.max(np.abs(ref)) < 1e-3
    ref = np.asarray(CHROME_DEHAAN(rgb[:, None, None, :], 30.0), float).reshape(-1)
    ours = methods.chrom(rgb, 30.0)[:len(ref)]
    assert np.max(np.abs(ref - ours)) / np.max(np.abs(ref)) < 1e-6


# ------------------------------------------------------------------ signal helpers
def test_shift_is_exact_and_reversible():
    fs = 30.0; t = np.arange(900) / fs; x = np.sin(2 * np.pi * 1.3 * t)
    y = signal.shift(x, 0.0167, fs)
    core = slice(100, 800)
    assert np.max(np.abs(y[core] - np.sin(2 * np.pi * 1.3 * (t[core] + 0.0167)))) < 2e-4
    assert np.max(np.abs(signal.shift(y, -0.0167, fs)[core] - x[core])) < 3e-3      # edges compound on a round trip; the pipeline shifts once


def test_orient_flips_inverted_pulse():
    t = np.arange(0, 20, 1 / 30); x = pulse_train(np.arange(0.5, 20, 0.8), t)
    assert np.allclose(signal.orient(-x), x) and np.allclose(signal.orient(x), x)


# ------------------------------------------------------------------ beats
def test_detect_finds_every_beat():
    """Parabolic refinement on an asymmetric pulse sampled at 30 Hz: a constant bias toward the slow side (absorbed by
    the per-recording delay) and ~2 ms of per-beat jitter, documented in the standard."""
    fs = 30.0; t = np.arange(0, 60, 1 / fs)
    true = np.cumsum(0.8 + 0.05 * np.sin(np.arange(80) / 3))[:70] + 0.5
    det = beats.detect(signal.zs(pulse_train(true, t)), fs)
    m = match.match(true[(true > 1) & (true < 59)], det, 0.05)
    off = match.offsets(m)
    assert len(m[2]) == len(m[0])
    assert abs(np.mean(off)) < 0.012 and np.std(off) < 0.0025


def test_detect_on_jittered_clock():
    """Samples taken at irregular times (like the UBFC PPG): resample on the true times, then detect."""
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(1)
    ts = np.cumsum(np.r_[0, rng.choice([0.026, 0.033, 0.041], 1799)])
    true = np.arange(0.6, ts[-1] - 0.5, 0.83)
    y = pulse_train(true, ts)
    g = np.arange(0, ts[-1], 1 / 60); x = CubicSpline(ts, y)(g)
    det = beats.detect(signal.zs(x), 60.0, g)
    off = match.offsets(match.match(true[1:-1], det, 0.05))
    assert np.isfinite(off).all() and abs(np.mean(off)) < 0.007 and np.std(off) < 0.0015


def test_detect_ignores_harmonic_lock():
    """A stretch where the second harmonic dominates the spectrum must not halve the beat spacing."""
    fs = 60.0; t = np.arange(0, 60, 1 / fs); true = np.arange(0.5, 59.5, 0.625)        # 96 bpm
    x = pulse_train(true, t)
    seg = (t > 14) & (t < 30)
    x[seg] += 1.2 * np.sin(2 * np.pi * 3.2 * t[seg])                                    # strong 2nd harmonic
    det = beats.detect(signal.zs(signal.bandpass(x, fs, 0.5, 8.0, order=2)), fs, detector="tracked")
    assert np.sum(np.diff(det) < 0.4) == 0


@pytest.mark.xfail(strict=True, reason="Known MSPTDfast limitation: where the 2nd harmonic dominates a stretch, "
                   "both humps count as beats. Not seen on UBFC (d1_7 finger: no extra beats); watch extra_pct.")
def test_msptdfast_harmonic_lock():
    fs = 60.0; t = np.arange(0, 60, 1 / fs); true = np.arange(0.5, 59.5, 0.625)
    x = pulse_train(true, t)
    seg = (t > 14) & (t < 30)
    x[seg] += 1.2 * np.sin(2 * np.pi * 3.2 * t[seg])
    det = beats.detect(signal.zs(signal.bandpass(x, fs, 0.5, 8.0, order=2)), fs, detector="msptdfast")
    assert np.sum(np.diff(det) < 0.4) == 0


def test_msptdfast_port_equals_neurokit2():
    """Our MSPTDfast port gives neurokit2's peaks (integer rate); on UBFC this held for all 10,835 peaks."""
    nk = pytest.importorskip("neurokit2")
    rng = np.random.default_rng(3); fs = 30
    t = np.arange(0, 60, 1 / fs); true = np.cumsum(0.75 + rng.normal(0, 0.04, 90))[:75] + 0.4
    x = signal.zs(signal.bandpass(pulse_train(true, t) + rng.normal(0, 0.15, len(t)), fs, 0.7, 3.5))
    ref = np.asarray(nk.ppg_findpeaks(x, sampling_rate=fs, method="msptdfast")["PPG_Peaks"], int)
    assert np.array_equal(beats.msptdfast(x, fs)[0], ref)


def test_msptdfast_non_integer_rate():
    """Any sampling rate works (UBFC video is ~29.5 fps)."""
    fs = 29.47; t = np.arange(0, 60, 1 / fs); true = np.arange(0.6, 59.4, 0.81)
    det = beats.detect(signal.zs(pulse_train(true, t)), fs)
    assert len(match.match(true[1:-1], det, 0.05)[2]) == len(true) - 2


def test_mid_upslope_is_halfway_up():
    """The mid-upslope point lies where the pulse is halfway between its foot and its peak, before the peak."""
    fs = 30.0; t = np.arange(0, 40, 1 / fs); true = np.arange(1.0, 39.0, 0.8)
    x = pulse_train(true, t)
    p = beats.peak_positions(x, fs); m = beats.mid_upslope(x, p)
    ok = np.isfinite(m)
    assert ok.sum() >= len(p) - 1
    lead = (p[ok] - m[ok]) / fs
    assert np.all((lead > 0.05) & (lead < 0.2)) and np.std(lead) < 0.003
    lvl = np.interp(m[ok], np.arange(len(x)), x)
    foot = np.array([x[int(a - 0.6 * 24):int(a)].min() for a in p[ok]])
    pk = np.interp(p[ok], np.arange(len(x)), x)
    assert np.allclose(lvl, (foot + x[np.round(p[ok]).astype(int)]) / 2, atol=1e-6) and np.all(lvl < pk)
    assert len(beats.detect(x, fs, fiducial="midup")) == ok.sum()


# ------------------------------------------------------------------ matching
def test_matcher_tries_the_next_beat():
    """Greedy nearest-unused matching drops the second reference beat here (its nearest rPPG beat, 1.10, is taken);
    the optimal matcher pairs 1.00-1.10 and 1.20-1.32."""
    c, v, pairs = match.match([1.00, 1.20], [1.10, 1.32], 0.15)
    assert len(pairs) == 2


def test_interval_errors_skip_missed_and_extra_beats():
    ref = np.arange(1.0, 11.0, 1.0)
    rb = np.r_[ref[:4], ref[5:], 7.5] + 0.01            # beat 5 missed, one extra at 7.51
    err, mid = match.interval_errors(match.match(ref, rb, 0.15))
    assert len(err) == 6 and np.allclose(err, 0)        # 9 intervals: 2 touch the missed beat, 1 spans the extra one


def test_score_counts_extras_only_inside_the_window():
    ref = np.arange(0.0, 30.0, 1.0)
    R = dict(beats=ref, delay=0.2, t0=5.0, t1=25.0, exclude=[])
    rb = np.r_[ref + 0.2, 25.1 + 0.2]                  # extra beat 0.1 s after t1
    s = score.score(rb, R)
    assert s["missed_pct"] == 0 and s["extra_pct"] == 0 and s["ibi_mae_ms"] == pytest.approx(0, abs=1e-9)
    s = score.score(np.r_[ref + 0.2, 12.5 + 0.2], R)    # an extra beat inside the window
    assert s["extra_pct"] == pytest.approx(100 / 21)


def test_score_respects_exclusions():
    ref = np.arange(0.0, 40.0, 1.0)
    R = dict(beats=ref, delay=0.0, t0=2.0, t1=38.0, exclude=[(10.0, 15.0)])
    s = score.score(ref[(ref < 10) | (ref > 15)], R)    # rPPG has nothing inside the excluded interval
    assert s["missed_pct"] == 0


# ------------------------------------------------------------------ HRV
def test_hrv_values():
    b = np.cumsum(np.r_[0, np.tile([0.80, 0.86], 40)])
    h = hrv.hrv(b, clean=False)
    assert h["rmssd"] == pytest.approx(60.0) and h["pnn50"] == 100 and h["pnn20"] == 100
    assert h["sd1"] == pytest.approx(60 / np.sqrt(2), rel=0.02)
    assert h["hr"] == pytest.approx(60 / 0.83, rel=1e-3)


def test_hrv_drops_intervals_touching_exclusions():
    b = np.arange(0, 60, 0.8)
    n_all = hrv.hrv(b)["n_nn"]; n_ex = hrv.hrv(b, exclude=[(20.0, 22.0)])["n_nn"]
    assert n_all - n_ex == 4


def test_agreement_perfect():
    a = score.agreement([1, 2, 3, 4], [1, 2, 3, 4])
    assert a["ccc"] == pytest.approx(1) and a["mae"] == 0 and a["bias"] == 0


# ------------------------------------------------------------------ UBFC clocks (need the dataset)
@pytest.mark.skipif(not HAVE_UBFC, reason="UBFC data not present")
def test_camera_clock_keeps_stall_and_drops_wobble():
    _, ts = ubfc._d2_raw("subject15")
    v = ubfc.video_times("subject15")
    i = int(np.argmax(np.diff(ts)))                       # the 878 ms stall
    assert np.diff(ts)[i] > 0.8 and np.diff(v)[i] > 0.75  # the step survives on the camera clock
    T0 = ubfc.frame_interval("subject15")
    stretch = np.diff(v)[100:600]
    assert np.std(stretch) < 0.004 and abs(np.mean(stretch) - T0) < 0.002
    assert np.std(np.diff(ts)[100:600]) > 0.005           # while the raw timestamps wobble


@pytest.mark.skipif(not HAVE_UBFC, reason="UBFC data not present")
def test_reference_on_timestamps():
    r = ubfc.reference("subject15")
    assert r["clock"] == "video" and r["fs"] == ubfc.REF_FS
    assert np.allclose(np.diff(r["t"]), 1 / ubfc.REF_FS)
    assert any(b - a > 0.8 for a, b in r["stalls"])


def test_match_polarity():
    t = np.arange(0, 20, 1 / 30); x = pulse_train(np.arange(0.5, 20, 0.8), t)
    assert np.allclose(signal.match_polarity(-x, x), x) and np.allclose(signal.match_polarity(x, x), x)


def test_match_polarity_at_model_lag():
    """A model a quarter beat behind the reference: zero-lag correlation cannot decide the sign, the cohort lag can."""
    fs = 30.0; t = np.arange(0, 40, 1 / fs); beats_t = np.arange(0.5, 39.5, 0.8)
    ref = signal.zs(signal.bandpass(pulse_train(beats_t, t), fs))
    late = signal.zs(signal.bandpass(pulse_train(beats_t + 0.2, t), fs))           # 0.2 s = a quarter of 0.8 s
    rng = np.random.default_rng(0)
    pairs = [(late + 0.3 * rng.standard_normal(len(t)), ref, fs) for _ in range(4)]
    L = signal.model_lag(pairs)
    assert abs(L - 0.2) <= 0.03
    assert np.allclose(signal.match_polarity(-late, ref, fs, L), late)
    assert np.allclose(signal.match_polarity(late, ref, fs, L), late)


def test_segmented_matching_equals_full_programme():
    """match() solves the matching piecewise: identical pairs to one dynamic programme over all beats."""
    rng = np.random.default_rng(7)
    for trial in range(60):
        n = int(rng.integers(5, 120)); c = np.cumsum(rng.uniform(0.25, 1.2, n)); keep = rng.random(n) > 0.1
        v = np.sort(np.r_[c[keep] + rng.normal(0, 0.08, keep.sum()), rng.uniform(0, c[-1], int(rng.integers(0, 10)))])
        tol = [0.15, 0.35, 0.05][trial % 3]
        assert np.array_equal(match._ordered_pairs(c, v, tol), match._pairs_by_segment(c, v, tol))
