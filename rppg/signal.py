"""Generic signal helpers: filtering, normalisation, polarity, spectra, lags and exact fractional shifts.
All filters are zero-phase (filtfilt), so they do not move beat times."""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt

PULSE_BAND = (0.7, 3.5)   # Hz, 42-210 bpm: the pulse band used after every rPPG method (standard section 3)


def fill_nan(x):
    """Linear interpolation over NaN samples (frames where a mask was empty), per column for (N, C) arrays."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x).all(1) if x.ndim == 2 else ~np.isfinite(x)
    if bad.all() or not bad.any():
        return x
    idx = np.arange(len(x))
    if x.ndim == 2:
        for c in range(x.shape[1]):
            x[bad, c] = np.interp(idx[bad], idx[~bad], x[~bad, c])
    else:
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def bandpass(x, fs, lo=PULSE_BAND[0], hi=PULSE_BAND[1], order=3):
    """Zero-phase Butterworth band-pass; the upper edge is capped at 0.95 x Nyquist."""
    b, a = butter(order, [lo / (fs / 2), min(hi / (fs / 2), 0.95)], "band")
    return filtfilt(b, a, x, axis=0)


def zs(x):
    x = np.asarray(x, float); s = np.std(x)
    return (x - np.mean(x)) / (s if s > 0 else 1.0)


def notch(x, fs, freqs, q=25.0):
    """Remove narrow spectral lines (e.g. a codec keyframe cycle)."""
    from scipy.signal import iirnotch
    for f in freqs:
        if 0 < f < 0.95 * fs / 2:
            b, a = iirnotch(f, q, fs)
            x = filtfilt(b, a, x)
    return x


def orient(x):
    """Pulses rise fast and fall slowly: flip x so its first derivative is positively skewed."""
    d = np.diff(x); d = (d - d.mean()) / (d.std() + 1e-12)
    return x if np.mean(d ** 3) >= 0 else -x


def _corr_at(x, ref, fs, lag_s, edge=50):
    """corr(x(t + lag_s), ref(t)) on the same samples, ignoring `edge` samples at each end."""
    n = min(len(x), len(ref)); x = np.asarray(x, float)[:n]; ref = np.asarray(ref, float)[:n]
    y = shift(x, lag_s, fs) if lag_s else x
    e = min(edge, n // 4)
    return np.corrcoef(y[e:n - e], ref[e:n - e])[0, 1]


def model_lag(pairs, max_lag_s=0.5, step_s=0.01):
    """A learned model's cohort lag against face-skin POS: the L maximising the mean over recordings of
    corr(model(t + L), POS(t)). pairs: [(model pulse, POS pulse on the same samples, fs), ...]. Estimate it once per
    model on the original recordings (PhysFormer +0.15 s; TS-CAN, DeepPhys, EfficientPhys about 0 on UBFC)."""
    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, step_s)
    mean_r = [np.mean([_corr_at(x, r, fs, L) for x, r, fs in pairs]) for L in lags]
    return float(lags[int(np.argmax(mean_r))])


def match_polarity(x, ref, fs=None, lag_s=0.0):
    """Flip x so x(t + lag_s) correlates positively with a reference pulse of the same recording (same samples).
    The polarity rule for learned models (standard section 4), with lag_s = the model's cohort lag (model_lag): the
    skew rule of `orient` picks the wrong sign on their outputs, and at zero lag PhysFormer (about a quarter beat behind
    POS) correlates too weakly with POS to decide."""
    return x if _corr_at(x, ref, fs or 1.0, lag_s if fs else 0.0) >= 0 else -np.asarray(x, float)


def dominant_hz(x, fs, lo=PULSE_BAND[0], hi=PULSE_BAND[1]):
    """Frequency (Hz) of the largest Hann-windowed FFT peak in [lo, hi]."""
    f = np.fft.rfftfreq(len(x), 1 / fs); p = np.abs(np.fft.rfft(zs(x) * np.hanning(len(x)))) ** 2
    band = (f >= lo) & (f <= hi)
    return float(f[band][np.argmax(p[band])])


def snr_db(x, fs, f0):
    """de Haan SNR: power within 0.1 Hz of f0 and 0.2 Hz of 2*f0, against the rest of 0.7-4 Hz."""
    f = np.fft.rfftfreq(len(x), 1 / fs); p = np.abs(np.fft.rfft(zs(x) * np.hanning(len(x)))) ** 2
    band = (f >= 0.7) & (f <= 4.0)
    sig = band & ((np.abs(f - f0) <= 0.1) | (np.abs(f - 2 * f0) <= 0.2))
    return float(10 * np.log10(p[sig].sum() / max(p[band & ~sig].sum(), 1e-12)))


def narrow(x, fs, f0, half=0.5):
    """Narrow band-pass around a heart rate (for lag estimation only, never for HRV: it biases RMSSD)."""
    return bandpass(x, fs, max(0.5, f0 - half), f0 + half, order=2)


def xcorr_lag(a, b, fs, max_lag_s=0.12):
    """Fractional lag (s) maximising corr(a[t+k], b[t]) with parabolic refinement; positive = a lags b.
    Returns (lag_s, peak correlation)."""
    a, b = zs(a), zs(b)
    m = max(2, int(round(max_lag_s * fs)))
    ks = np.arange(-m, m + 1)
    c = np.array([np.mean(a[max(0, k):len(a) + min(0, k)] * b[max(0, -k):len(b) - max(0, k)]) for k in ks])
    i = int(np.argmax(c)); off = 0.0
    if 0 < i < len(ks) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (ks[i] + off) / fs, float(c[i])


def shift(x, sec, fs, pad_s=10.0):
    """y(t) = x(t + sec): exact band-limited fractional delay (FFT phase ramp on a reflect-padded copy). Unlike linear
    interpolation it does not low-pass the pulse. Works on (N,) or (N, C)."""
    x = np.asarray(x, float)
    if x.ndim == 2:
        return np.column_stack([shift(x[:, c], sec, fs, pad_s) for c in range(x.shape[1])])
    n = len(x)
    if sec == 0 or n < 4:
        return x.copy()
    p = min(n - 1, int(pad_s * fs) + int(np.ceil(abs(sec) * fs)) + 1)
    xp = np.pad(x, p, mode="reflect"); N = len(xp)
    X = np.fft.rfft(xp) * np.exp(2j * np.pi * np.fft.rfftfreq(N, 1 / fs) * sec)
    if N % 2 == 0:
        X[-1] = 0.0
    return np.fft.irfft(X, N)[p:p + n]
