"""Sanity check: three E5 reimplementations do what their papers say (D49, after the D47 reimplementation review).

  python check_e5_methods.py [subject]       (default subject1; uses results/tiles_e5 and results/regions)

HOW THIS WAS MADE
  [one UBFC recording's cached tiles / ROI traces]  +  [synthetic sinusoids]
     -> 1. Bobbia band:   CHROM with Bobbia's 40-240 bpm band vs the rPPG-Toolbox CHROM (0.7-2.5 Hz), gain of a
                          sinusoid at 0.8 / 2.0 / 3.0 / 3.8 Hz on all three channels (pulse-like colour ratios);
                          Bobbia tiles must not pass through the toolbox's 2.5 Hz cut (its SNR counts power at 2 f0).
     -> 2. DistancePPG:   the tile signals equal a band-pass of each 10 s epoch on its own (Kumar 2015 §4.2: "within
                          each epoch, we filter ... zero-phase ... [0.5 Hz, 5 Hz]"), not one pass over the recording.
     -> 3. Kossack:       each window's choice is applied to the NEWEST 3 s of that window (Kossack 2021: "assigned to
                          each frame within the three seconds time shift"), and the first window to all of its 10 s.
  Pass = every assertion holds; prints the measured values.
  DESIGN CHOICES: the test frequencies and tolerances (gain >= 0.7 at 3 Hz for Bobbia, <= 0.5 for the toolbox;
    1e-9 for the per-epoch equality).
  LIMITS: checks the rules, not the papers' numbers (no author code; Bobbia PRL not read in full text).
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.signal import filtfilt, butter

import common as C
import e5_methods as M
from rppg.methods import chrom


def _amp(f_hz, band, fs, n):
    """Amplitude at f_hz of CHROM's output for a sinusoid that only X carries (R and B move together, so Y = 1.5 R +
    G - 1.5 B holds only an independent noise term and alpha = std(X)/std(Y) does not cancel the sinusoid)."""
    t = np.arange(n) / fs; s = np.sin(2 * np.pi * f_hz * t); e = np.random.default_rng(0).normal(0, 0.002, n)
    rgb = 120 * np.c_[1 + 0.003 * s, np.ones(n), 1 + 0.003 * s + e]
    y = chrom(rgb, fs, band=band)[100:-100]; tt = t[100:-100]
    return float(np.hypot(np.mean(y * np.sin(2 * np.pi * f_hz * tt)), np.mean(y * np.cos(2 * np.pi * f_hz * tt))))


def gain(f_hz, band, fs=30.0, n=1800):
    return _amp(f_hz, band, fs, n) / _amp(1.2, band, fs, n)


def main(subject="subject1"):
    ok = True
    # 1. Bobbia band
    print("1. CHROM gain relative to 1.2 Hz")
    for f in [0.8, 2.0, 3.0, 3.8]:
        gb, gt = gain(f, M.BOBBIA_BAND), gain(f, (0.7, 2.5))
        print(f"   {f:.1f} Hz   Bobbia band {gb:.2f}   toolbox band {gt:.2f}")
    ok &= gain(3.0, M.BOBBIA_BAND) >= 0.7 and gain(3.0, (0.7, 2.5)) <= 0.5
    # 2. DistancePPG per-epoch filtering
    T = dict(np.load(C.RES / "tiles_e5" / f"{subject}.npz")); Rg = dict(C.traces(subject)); fs = C.fs(subject)
    out = M.distanceppg(T, fs)
    _, rgb, _ = M.tile_set(T, "g16")
    b, a = butter(2, [0.5 / (fs / 2), 5.0 / (fs / 2)], "band")
    err = 0.0
    for s0, s1 in M.segments(len(rgb), fs, 10.0):
        x = -M.fill_nan(rgb[s0:s1, 0, 1])
        ref = filtfilt(b, a, x, padlen=min(3 * len(b), len(x) - 1))
        err = max(err, float(np.max(np.abs(out["S"][s0:s1, 0] - ref))))
    whole = M.bandpass(-M.fill_nan(rgb[:, 0, 1]), fs, 0.5, 5.0, order=2)
    print(f"2. DistancePPG: max |S - per-epoch filter| = {err:.2e};  max |S - whole-recording filter| = "
          f"{np.max(np.abs(out['S'][:, 0] - whole)):.3f}")
    ok &= err < 1e-9
    # 3. Kossack: newest 3 s
    k = M.kossack(Rg, T, fs)
    L, H = int(10 * fs), int(3 * fs)
    starts = list(range(0, max(1, len(k["S"]) - L + 1), H))
    expect = np.array([s0 + L - H for s0 in starts[1:]]) / fs
    d = np.max(np.abs(k["updates"] - expect)) if len(expect) else 0.0
    print(f"3. Kossack: {len(expect)} updates, max |update - (window end - 3 s)| = {d:.3f} s; "
          f"first window covers 0-{L / fs:.1f} s")
    ok &= d < 1e-9 and np.all(k["Wf"][:L].std(0) == 0)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:2]) else 1)
