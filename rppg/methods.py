"""rPPG methods: RGB trace (N, 3) -> pulse signal. One implementation each (standard section 3).

POS and CHROM compute exactly what rPPG-Toolbox's POS_WANG and CHROME_DEHAAN compute (verified in tests); GREEN is the
inverted green channel; ICA is our FastICA re-implementation in the style of Poh 2010. `pulse()` adds the common
post-processing: NaN filling, the 0.7-3.5 Hz band-pass, z-scoring and (optionally) notches. Polarity is left to the
caller (signal.orient, or matching a reference signal)."""
from __future__ import annotations
import math
import numpy as np
from .signal import fill_nan, bandpass, zs, notch

METHOD_NAMES = ("pos", "chrom", "green", "ica")


def pos(rgb, fs):
    """POS (Wang 2017) as in rPPG-Toolbox POS_WANG: 1.6 s windows, overlap-add, Tarvainen detrend (lambda = 100),
    1st-order 0.75-3 Hz Butterworth. Vectorised, with a sparse solve for the detrend."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from scipy.signal import butter, filtfilt
    RGB = np.asarray(rgb, float)
    N = len(RGB); l = math.ceil(1.6 * fs)
    H = np.zeros(N)
    if N > l:
        win = sliding_window_view(RGB, l, axis=0)[: N - l]
        Cn = win / win.mean(axis=2, keepdims=True)
        S0 = Cn[:, 1] - Cn[:, 2]
        S1 = -2 * Cn[:, 0] + Cn[:, 1] + Cn[:, 2]
        s1 = S1.std(axis=1, keepdims=True)
        ratio = np.divide(S0.std(axis=1, keepdims=True), s1, out=np.zeros_like(s1), where=s1 > 0)
        h = S0 + ratio * S1
        h = h - h.mean(axis=1, keepdims=True)
        h[~np.isfinite(h)] = 0.0
        for j in range(l):
            H[j:j + N - l] += h[:, j]
    lam = 100.0
    D = sparse.diags([np.ones(N - 2), -2 * np.ones(N - 2), np.ones(N - 2)], [0, 1, 2], shape=(N - 2, N))
    A = (sparse.identity(N) + lam ** 2 * (D.T @ D)).tocsc()
    H = H - spsolve(A, H)
    b, a = butter(1, [0.75 / fs * 2, 3 / fs * 2], btype="bandpass")
    return filtfilt(b, a, H)


def chrom(rgb, fs, band=(0.7, 2.5)):
    """CHROM (de Haan 2013) as in rPPG-Toolbox CHROME_DEHAAN: 1.6 s Hann windows with 50 % overlap-add, 0.7-2.5 Hz.
    The toolbox stops up to half a window before the end; the tail is zero-padded to length N.
    band: the order-3 band-pass of X and Y. The default is the toolbox's; a method with its own band (Bobbia 2019:
    40-240 bpm) passes it here (the filter is linear, so this equals band-passing R, G, B before the projection)."""
    from scipy import signal as sg
    rgb = np.asarray(rgb, float); n = len(rgb)
    B, A = sg.butter(3, [band[0] / (fs / 2), min(band[1] / (fs / 2), 0.95)], "bandpass")
    WinL = int(np.ceil(1.6 * fs)); WinL += WinL % 2; h = WinL // 2
    S = np.zeros(n); hann = sg.windows.hann(WinL)
    for i in range((n - h) // h):
        s0 = i * h; seg = rgb[s0:s0 + WinL]
        base = seg.mean(0); base[base == 0] = 1e-9
        nrm = seg / base
        Xf = sg.filtfilt(B, A, 3 * nrm[:, 0] - 2 * nrm[:, 1])
        Yf = sg.filtfilt(B, A, 1.5 * nrm[:, 0] + nrm[:, 1] - 1.5 * nrm[:, 2])
        sy = np.std(Yf)
        w = (Xf - (np.std(Xf) / sy if sy > 0 else 0.0) * Yf) * hann
        S[s0:s0 + h] += w[:h]; S[s0 + h:s0 + WinL] = w[h:]
    return S


def green(rgb, fs):
    """Green channel, inverted (blood absorbs green, so pulses point up)."""
    return -np.asarray(rgb, float)[:, 1]


def ica(rgb, fs, seed=0):
    """ICA (Poh 2010 decomposition, Poh 2011 selection rule): channels band-passed and standardised, FastICA into 3
    sources, keep the source with the strongest normalised spectral peak in 0.7-3.5 Hz (Poh 2010 always took the second
    component; the max-peak rule is Poh 2011, IEEE TBME). Sign is arbitrary."""
    from sklearn.decomposition import FastICA
    x = np.column_stack([zs(bandpass(fill_nan(np.asarray(rgb, float)[:, c]), fs)) for c in range(3)])
    S = FastICA(n_components=3, whiten="unit-variance", random_state=seed, max_iter=2000, tol=1e-5).fit_transform(x)
    f = np.fft.rfftfreq(len(S), 1 / fs); band = (f >= 0.7) & (f <= 3.5)
    best = max(range(3), key=lambda k: (lambda p: p[band].max() / p.sum())(np.abs(np.fft.rfft(S[:, k])) ** 2))
    return S[:, best]


RAW = {"pos": pos, "chrom": chrom, "green": green, "ica": ica}


def pulse(rgb, fs, method="pos", notch_hz=()):
    """Standard pulse signal: method on the NaN-filled trace, NaN-filled again, 0.7-3.5 Hz band-pass, optional
    notches, z-score."""
    x = bandpass(fill_nan(RAW[method](fill_nan(rgb), fs)), fs)
    return zs(notch(x, fs, notch_hz) if notch_hz else x)
