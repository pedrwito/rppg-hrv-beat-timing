"""Sanity check of the reimplemented published filters: does each one pass the band its paper says it passes?

  python check_published_methods.py   -> prints a table, exits 1 if any method is off

Added after the HRVCam error: the first reimplementation passed +-0.18 Hz where the paper's default is
+-0.7 Hz, and nothing compared the code with the paper. Here every method gets a 1.2 Hz pulse plus white noise (no
motion), and the edges where its single-pass gain crosses the value that defines its cut-off (0.5 for an FFT mask,
a windowed FIR or the CWT; 0.1 = -20 dB for the Chebyshev II, whose design frequencies are stop-band edges) must match
the cut-offs the paper states, within the tolerance listed. Zero-phase filters (applied twice) are compared through the
square root of their measured gain.

  method     paper's band at f0 = 1.2 Hz, no motion                                  source
  gudi       f0 -+ 0.235 Hz (0.47 Hz wide brick wall)                                 Gudi 2020, Sec. 2
  hrvcam     f0 -+ 0.7 Hz (Carson's rule, BW = 1.4 Hz)                                 Pai 2021, Eq. 21, Eqs. 18-19
  he_19      Fmax (1 -+ 0.19): 0.97-1.43 Hz (CWT scales; edges soft, wider tolerance)  He 2021, worked example
  naito_hr   0.5 f0 .. 3 f0 + 0.5: 0.6-4.1 Hz (Chebyshev II edges)                    Naito 2026, HR-guided baseline
Effective pass bands (what actually reaches the beat detector) are drawn by e0f_figures.py; for naito_hr it is much
narrower than its design edges.
DESIGN CHOICES: the edge definitions above, the tolerances (0.05 Hz; 0.12 Hz for the CWT and for Gudi, whose
256-point FFT puts the band on 0.117 Hz bins, so its centre can sit half a bin off the pulse), white noise as input.
REPRODUCE: python studies/followup_hrv/check_published_methods.py
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.ndimage import uniform_filter1d

import common  # noqa: F401  (sets sys.path for rppg)
import published_methods as PM

F0, FS = 1.2, 30.0
# (low, high, tolerance Hz, single-pass gain that defines the edge, zero-phase filter applied twice?)
EXPECT = {"gudi": (F0 - 0.235, F0 + 0.235, 0.12, 0.5, False),       # 256-point FFT mask: edges snap to 0.117 Hz bins
          "hrvcam": (F0 - 0.7, F0 + 0.7, 0.05, 0.5, True),          # firwin: gain 0.5 at the cut-off
          "he_19": (F0 * 0.81, F0 * 1.19, 0.12, 0.5, False),        # CWT scales: soft edges
          "naito_hr": (0.5 * F0, 3 * F0 + 0.5, 0.05, 0.1, True)}    # Chebyshev II: -20 dB (rs) at the given edges
                                                                     # (checked on the analytic design response)


def band(m, thr, zero_phase, n=int(30 * 600)):
    if m == "naito_hr":                               # stop-band ripple sits exactly at rs: use the design
        from scipy.signal import freqz
        lo, hi, (b, a) = PM.naito_design(F0, FS)
        f, h = freqz(b, a, worN=8192, fs=FS); g = np.abs(h) / np.abs(h[np.argmin(np.abs(f - F0))])
        k0 = int(np.argmin(np.abs(f - F0))); stop = g <= thr * 1.02            # the stop band ripples at -rs dB
        lo_i = k0 - int(np.argmax(stop[k0::-1])); hi_i = k0 + int(np.argmax(stop[k0:]))   # first crossing outward
        return f[lo_i], f[hi_i]
    rng = np.random.default_rng(1); t = np.arange(n) / FS
    x = np.sin(2 * np.pi * F0 * t) + rng.normal(size=n)
    y = PM.PUBLISHED[m](x, FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    g = uniform_filter1d(np.abs(np.fft.rfft(y)) / np.abs(np.fft.rfft(x)), 201)
    g = g / g[np.argmin(np.abs(f - F0))]
    if zero_phase:                                    # filtfilt squares the response: compare single-pass gains
        g = np.sqrt(g)
    sel = (f > 0.2) & (f < 0.95 * FS / 2) & (g >= thr)
    return f[sel].min(), f[sel].max()


def main():
    bad = 0
    print(f"{'method':10s} {'paper':>14s} {'measured':>14s}  verdict")
    for m, (lo, hi, tol, thr, zp) in EXPECT.items():
        a, b = band(m, thr, zp)
        ok = abs(a - lo) <= tol and abs(b - hi) <= tol
        bad += not ok
        print(f"{m:10s} {lo:6.2f}-{hi:5.2f} Hz {a:6.2f}-{b:5.2f} Hz  {'OK' if ok else 'OFF'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
