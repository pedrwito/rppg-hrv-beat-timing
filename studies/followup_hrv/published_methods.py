"""Published HR-centred / adaptive band-pass methods for rPPG HRV, reimplemented for the E0f bench.

Each function takes a pulse already band-passed with the standard 0.7-3.5 Hz filter and oriented (as every method in
timing_methods.py) and returns the signal the method takes its beat times from (z-scored, same polarity as the input).
Beat detection and the fiducial point (peak or mid-upslope) stay those of the standard pipeline (rppg.beats), so only
the filtering differs between methods.

  gudi      Gudi et al. 2020 (Appl Sci 10:8630): running 8.53 s window (256 samples at 30 Hz); the strongest spectral
            peak in 0.7-4 Hz sets a 0.47 Hz wide brick-wall pass band (FFT mask, 256-point FFT without zero padding
            since D47; it was 4096-point before); overlap-add of the filtered windows (0.5 s hop, Hann weights: ours).
            Their head-motion subtraction is not reproduced.
            Their 1-SD interval rule for RMSSD is not used (the bench applies the standard cleaning to every method).
  hrvcam    Pai et al. 2021 HRVCam (J Biomed Opt 26:022707), Sec. 2.3: 10 s epochs (sliding 5 s, centres 2.5-7.5 s
            concatenated); centre fc by Eq. 17 (tau_hr = 0.4 Hz against the previous epoch and the whole-record peak);
            default band fc -+ 0.7 Hz (Carson's rule, Eq. 21: BW = 2(0.2 + 0.5) = 1.4 Hz); a cut-off moves inward only
            where a sideband (between fc -+ 0.7 and fc -+ 0.3 Hz) holds power above 0.2 x the power at fc (Eqs. 18-19);
            cut-offs averaged with the previous epoch's (Eq. 20); FIR band-pass of order 200, zero phase (ASSUMED).
            Their DESA instantaneous-frequency step is NOT part of this function: beats are detected on the
            adaptively filtered pulse, like every other method. It is in hrvcam_desa (below, added 28 Nov 2026, D75). CORRECTED 1 Nov 2026: the first version (27 Oct) used the spectral
            main lobe (PSD > 0.2 x peak around the peak) as the pass band, which is not the paper's rule and made the
            band about +-0.18 Hz instead of +-0.7 Hz; every E0f HRVCam number before D47 is void.
  he_snr    (secondary; he_19 is the main He row, D47) He et al. 2021 (ICDH): CWT (generalized Morse 3/20, 10 voices per octave, as MATLAB's cwt default);
            CWT-MAX Fmax = scale with the largest summed magnitude in 0.75-4 Hz; CWT-SNR keeps the scales within
            Fmax (1 +- p), p in 5-80 % chosen to maximise the SNR of the reconstruction (MATLAB-style snr: Kaiser
            beta 38 periodogram, fundamental vs everything but DC and harmonics 2-6). One band per 60 s segment (He:
            one per ~1 min UBFC video). On UBFC faces this rule picks p = 5-7 % in our hands (the narrowest scales),
            not the 19 % of the paper's worked example, so:
  he_19     the same CWT band with p fixed at the paper's 19 %.
  naito_hr  Naito et al. 2026 (Proc ACM IMWUT 10(3)): their HR-guided baseline, low = clip(0.5 f, 0.4, 1.7),
            high = clip(3 f + 0.5, 1.2, 5.0) Hz, 4th-order Chebyshev-II, zero phase (filtfilt), f = mean pulse rate of
            the detected beats. Stop-band attenuation 20 dB, as in HeartView's filter_signal (the authors' toolbox; the
            paper gives none): until D47 it was an assumed 40 dB with f = the FFT peak, which made the effective band
            much narrower. HeartView's filter_signal also applies a 0.5 s moving average afterwards; whether the
            paper's baseline used it is unclear, so it is NOT applied (open question). Chebyshev II edges are where the
            stop band is reached, so the effective pass band is narrower than [low, high].
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.signal import butter, cheby2, filtfilt, firwin, get_window

from rppg.signal import zs, dominant_hz

SEG_S = 60.0                     # he_snr segment


def _same_sign(y, x):
    y = zs(y)
    return y if np.corrcoef(y, x)[0, 1] >= 0 else -y


def _ola(x, n, hop, fn, pad=0):
    """Weighted overlap-add of fn(window of x) over windows of n samples every hop samples (Hann weights).
    fn receives (segment with `pad` extra samples each side when available, index of the window start inside it)."""
    N = len(x); acc = np.zeros(N); wsum = np.zeros(N); w = np.hanning(n + 2)[1:-1]
    starts = list(range(0, max(1, N - n + 1), hop))
    if starts[-1] + n < N:
        starts.append(max(0, N - n))
    state = {}
    for s in starts:
        a = max(0, s - pad); b = min(N, s + n + pad)
        y = fn(x[a:b], s - a, state)
        e = min(n, N - s)
        acc[s:s + e] += w[:e] * y[:e]; wsum[s:s + e] += w[:e]
    ok = wsum > 1e-9
    out = np.zeros(N); out[ok] = acc[ok] / wsum[ok]
    return out


def gudi(x, fs):
    n = int(round(8.53 * fs)); nfft = n                          # D47: no zero padding (the paper names none)
    f = np.fft.rfftfreq(nfft, 1 / fs); band = (f >= 0.7) & (f <= 4.0)

    def fn(seg, i0, st):
        s = seg[i0:i0 + n]
        X = np.fft.rfft(s - s.mean(), nfft)
        pk = f[band][np.argmax(np.abs(X[band]))]
        return np.fft.irfft(X * (np.abs(f - pk) <= 0.235), nfft)[:len(s)]
    return _same_sign(_ola(x, n, max(1, int(round(0.5 * fs))), fn), x)


HRV_BW, HRV_TAU_P, HRV_TAU_HR, HRV_GUARD = 1.4, 0.2, 0.4, 0.3    # Pai 2021 Eq. 21 (Carson), tau_p, tau_hr, Eqs. 18-19


def hrvcam_cutoffs(p, f, fc, bw=HRV_BW, tau=HRV_TAU_P, guard=HRV_GUARD):
    """Pai 2021 Eqs. 18-19 for one epoch: default fc -+ BW/2 (= fc -+ 0.7 Hz); if a sideband (fc - BW/2 .. fc - 0.3,
    resp. fc + 0.3 .. fc + BW/2) holds power above tau x the power at fc (motion), the cut-off moves to the frequency
    of that sideband closest to fc that exceeds the threshold. Never inside fc -+ 0.3 Hz."""
    pc = p[np.argmin(np.abs(f - fc))]
    lo_band = (f >= fc - bw / 2) & (f <= fc - guard)
    hi_band = (f >= fc + guard) & (f <= fc + bw / 2)
    lo_hit = f[lo_band & (p > tau * pc)]; hi_hit = f[hi_band & (p > tau * pc)]
    fl = lo_hit.max() if len(lo_hit) else fc - bw / 2
    fh = hi_hit.min() if len(hi_hit) else fc + bw / 2
    return fl, fh


def hrvcam(x, fs, return_bands=False):
    """Pai 2021 HRVCam adaptive band-pass (Sec. 2.3), without the DESA step: 10 s epochs every 5 s (their sliding
    interval is 1-5 s; 5 s makes the 2.5-7.5 s centres of consecutive epochs tile the record, as in their Sec. 2.3.4),
    fc tracked by Eq. 17, cut-offs by Eqs. 18-19 smoothed with the previous epoch's (Eq. 20), FIR order 200."""
    n = int(round(10 * fs)); hop = int(round(5 * fs)); taps = 201; nfft = 2048
    f = np.fft.rfftfreq(nfft, 1 / fs); band = (f >= 0.7) & (f <= 4.0)
    psd = lambda s: np.abs(np.fft.rfft((s - s.mean()) * get_window("hann", len(s)), nfft)) ** 2
    pa = psd(x); f_avg = f[band][np.argmax(pa[band])]               # fhr_avg: peak of the whole-record spectrum
    N = len(x); out = np.zeros(N); bands = []
    starts = list(range(0, max(1, N - n + 1), hop))
    if starts[-1] + n < N:
        starts.append(max(0, N - n))
    prev = None
    for j, s in enumerate(starts):
        seg = x[s:s + n]; p = psd(seg)
        f_hr = f[band][np.argmax(p[band])]
        if prev is None:                                             # Eq. 17, first epoch: fhr_avg if the test fails
            fc = f_hr if abs(f_hr - f_avg) < HRV_TAU_HR else f_avg
        else:
            ok = abs(f_hr - prev["fhr"]) < HRV_TAU_HR and abs(f_hr - f_avg) < HRV_TAU_HR
            fc = f_hr if ok else prev["fc"]                          # ASSUMED: keep the previous centre (text ambiguous)
        fl, fh = hrvcam_cutoffs(p, f, fc)
        if prev is not None:                                         # Eq. 20
            fl, fh = (fl + prev["fl"]) / 2, (fh + prev["fh"]) / 2
        fl = max(fl, 0.05); fh = min(fh, 0.95 * fs / 2)
        prev = dict(fhr=f_hr, fc=fc, fl=fl, fh=fh); bands.append((s / fs, fc, fl, fh))
        b = firwin(taps, [fl, fh], pass_zero=False, fs=fs)
        a0, b0 = max(0, s - taps), min(N, s + n + taps)              # neighbouring samples as filter padding
        y = filtfilt(b, [1.0], x[a0:b0], padlen=min(3 * taps, b0 - a0 - 1))[s - a0:s - a0 + n]
        c0 = 0 if j == 0 else n // 4                                 # keep the 2.5-7.5 s centre (edges at the ends)
        c1 = len(y) if j == len(starts) - 1 else 3 * n // 4
        if j == len(starts) - 1 and j > 0:                           # the last epoch may overlap more: fill the rest
            c0 = max(c0, (starts[j - 1] + 3 * n // 4) - s)
        out[s + c0:s + c1] = y[c0:c1]
    y = _same_sign(out, x)
    return (y, bands) if return_bands else y


@lru_cache(maxsize=8)
def _kaiser(N, beta):
    return np.kaiser(N, beta)


def _matlab_snr(y, fs, nharm=6, beta=38.0):
    """SNR (dB) as MATLAB snr(x): Kaiser(38) modified periodogram; fundamental = largest non-DC peak; its main lobe
    and the main lobes of harmonics 2..nharm are excluded from the noise."""
    y = np.asarray(y, float) - np.mean(y); N = len(y)
    w = _kaiser(N, beta); P = np.abs(np.fft.rfft(y * w)) ** 2
    lobe = int(np.ceil(np.sqrt(1 + (beta / np.pi) ** 2)))     # main-lobe half-width in bins
    P[:lobe + 1] = 0.0                                          # DC
    k0 = int(np.argmax(P))
    sig = np.zeros(len(P), bool); sig[max(0, k0 - lobe):k0 + lobe + 1] = True
    harm = np.zeros(len(P), bool)
    for h in range(2, nharm + 1):
        kh = h * k0
        if kh - lobe < len(P):
            harm[max(0, kh - lobe):kh + lobe + 1] = True
    noise = P[~sig & ~harm][lobe + 1:].sum()
    return 10 * np.log10(P[sig].sum() / max(noise, 1e-20))


MORSE_G, MORSE_B, VOICES = 3.0, 20.0, 10                     # MATLAB cwt defaults: Morse (3, 60/3), 10 voices/octave


def _morse_bank(n, fs, fmin=0.4, fmax=8.0):
    """Analytic generalized Morse wavelets (L1-normalised, peak gain 2) at 10 voices per octave, as frequency
    responses on the rfft grid of n samples. Returns (centre frequencies, responses [scales x bins])."""
    f = np.fft.rfftfreq(n, 1 / fs)
    wp = (MORSE_B / MORSE_G) ** (1 / MORSE_G)                  # peak radian frequency of the mother wavelet
    fc = fmin * 2 ** (np.arange(int(np.ceil(np.log2(fmax / fmin) * VOICES)) + 1) / VOICES)
    norm = 2 * (np.e * MORSE_G / MORSE_B) ** (MORSE_B / MORSE_G)
    resp = []
    for c in fc:
        w = wp * f / c                                         # scale so the peak sits at c Hz
        resp.append(norm * w ** MORSE_B * np.exp(-w ** MORSE_G))
    return fc, np.array(resp)


def he_snr(x, fs, return_p=False, p_fixed=None):
    """CWT-MAX picks Fmax (largest summed scalogram magnitude in 0.75-4 Hz); CWT-SNR keeps the scales within
    Fmax (1 +- p) and reconstructs (sum of the kept analytic responses, real part); p maximises the SNR, or is fixed
    (p_fixed; he_19 uses the paper's worked example, p = 19 %)."""
    N = len(x); seg = int(round(SEG_S * fs)); pad = int(round(10 * fs))
    out = np.zeros(N); ps = []
    starts = list(range(0, N, seg))
    if len(starts) > 1 and N - starts[-1] < seg // 2:          # a short tail joins the previous segment
        starts = starts[:-1]
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else N
        a, b = max(0, s - pad), min(N, e + pad)
        xx = x[a:b] - np.mean(x[a:b]); n = len(xx)
        fc, bank = _morse_bank(n, fs)
        X = np.fft.rfft(xx)
        full = bank[(fc >= 0.7) & (fc <= 4.0)].sum(0)
        gain = np.median(full[(np.fft.rfftfreq(n, 1 / fs) >= 1.0) & (np.fft.rfftfreq(n, 1 / fs) <= 3.0)])
        mag = np.array([np.abs(np.fft.irfft(X * h * 2, n)[s - a:e - a]).sum() for h in bank])  # |W| summed (real-part proxy)
        inb = (fc >= 0.75) & (fc <= 4.0)
        fmax = fc[inb][np.argmax(mag[inb])]
        best = (-np.inf, None, None)
        for p in ([p_fixed] if p_fixed else np.arange(0.05, 0.801, 0.01)):
            keep = (fc >= fmax * (1 - p)) & (fc <= fmax * (1 + p))
            if not keep.any():
                keep = np.abs(fc - fmax) == np.min(np.abs(fc - fmax))
            y = np.fft.irfft(X * bank[keep].sum(0) / gain, n)
            snr = _matlab_snr(y[s - a:e - a], fs)
            if snr > best[0] + 1e-9:
                best = (snr, round(float(p), 2), y)
        out[s:e] = best[2][s - a:e - a]; ps.append(best[1])
    y = _same_sign(out, x)
    return (y, ps) if return_p else y


def naito_design(f0, fs):
    """Naito 2026 HR-guided band edges and the Chebyshev II design (edges = where 40 dB attenuation is reached)."""
    lo = float(np.clip(0.5 * f0, 0.4, 1.7)); hi = min(float(np.clip(3 * f0 + 0.5, 1.2, 5.0)), 0.95 * fs / 2)
    return lo, hi, cheby2(4, NAITO_RS, [lo / (fs / 2), hi / (fs / 2)], "band")


NAITO_RS = 20.0                  # stop-band attenuation of HeartView's filter_signal, the authors' toolbox


def naito_hr(x, fs):
    from rppg import beats                                       # f = mean pulse rate from the detected beats
    iv = np.diff(beats.detect(x, fs)); iv = iv[(iv > 0.3) & (iv < 2.0)]
    f0 = 1.0 / iv.mean() if len(iv) > 5 else dominant_hz(x, fs)
    lo, hi, (b, a) = naito_design(f0, fs)
    return _same_sign(filtfilt(b, a, x), x)


def _teager(s):
    """Teager-Kaiser energy, Pai 2021 Eq. 12: psi[x(m)] = x(m)^2 - x(m+1) x(m-1) (edges repeated)."""
    p = np.pad(np.asarray(s, float), 1, mode="edge")
    return p[1:-1] ** 2 - p[:-2] * p[2:]


def hrvcam_desa_frequency(y, fs, fc):
    """Instantaneous frequency (Hz) of the adaptively filtered pulse y by DESA-1, Pai 2021 Sec. 2.3.2, Eqs. 12-15.
    fc: centre frequency (Hz) of the epoch of each sample. Returns (f, share of samples that fell back to fc)."""
    N = len(y); dy = np.diff(y, prepend=y[0])                        # Eq. 12: y(m) = x(m) - x(m-1)
    num = _teager(dy); num = num + np.r_[num[1:], num[-1]]           # psi[y(m)] + psi[y(m+1)]
    lp = firwin(31, 2.5, fs=fs)                                      # ASSUMED: energy low-pass; Pai: "we filtered psi[x(m)]
    pad = min(3 * len(lp), N - 1)                                    # to remove higher order components", no settings given;
    den = filtfilt(lp, [1.0], _teager(y), padlen=pad)                # order 30 at 2.5 Hz as in Woelk 2026's implementation,
    num = filtfilt(lp, [1.0], num, padlen=pad)                       # via the pilot of 19-20 Nov (pilot_desa.py)
    with np.errstate(divide="ignore", invalid="ignore"):
        G = 1.0 - num / (4.0 * den)                                  # Eq. 13
    lo = np.cos(2 * np.pi * 1.5 * fc / fs); hi = np.cos(2 * np.pi * 0.5 * fc / fs)
    ok = (den > 0) & (G >= lo) & (G <= hi)                           # Eq. 14: between 0.5 and 1.5 fc (G, not |G|: a
    w = 2 * np.pi * np.asarray(fc, float) / fs                       # negative G means more than fs/4, not a pulse)
    w = w.copy(); w[ok] = np.arccos(G[ok])                           # otherwise 2 pi fc
    lp2 = firwin(201, 0.6, fs=fs)                                    # Pai: low-pass of omega, order 200, cut-off 0.6 Hz
    w = filtfilt(lp2, [1.0], w, padlen=min(3 * len(lp2), N - 1))
    return w * fs / (2 * np.pi), float(np.mean(~ok))                 # Eq. 15


def hrvcam_desa(x, fs, times=None, fiducial="peak", return_info=False, block=60.0):
    """Pai 2021 HRVCam with its frequency demodulation: adaptive band (hrvcam), DESA-1 instantaneous frequency
    (hrvcam_desa_frequency), FM signal r(t) = cos(2 pi int f dt) (Eq. 16), one beat per cycle of r(t). The beat times
    are the cycle crossings of the integrated phase, interpolated on the clock `times`. The phase origin is the
    circular mean of the phase at the beats the standard detector finds on the filtered pulse (fiducial: peak or midup),
    set again in each block of `block` s (60 s, the length of Pai's videos for HRV; D75, our choice: a last block
    under 30 s joins the previous one, and the origin is only changed when the new one differs by more than 0.15 s, the
    pairing tolerance, so a recording without slips keeps one origin and its intervals untouched). block=None: one
    origin per recording (first version), so that the beats sit at the same point of the pulse as for the other methods (a constant offset does not
    change the intervals). Pai's 500 Hz spline interpolation of r(t) is replaced by exact interpolation of the phase."""
    from scipy.integrate import cumulative_trapezoid
    from rppg import beats
    y, bands = hrvcam(x, fs, return_bands=True)
    N = len(y); clock = np.arange(N) / fs if times is None else np.asarray(times, float)
    n = int(round(10 * fs))
    starts = np.array([int(round(b[0] * fs)) for b in bands]); centres = np.array([b[1] for b in bands])
    edges = starts[1:] + n // 4                                      # each epoch's kept centre part begins here
    fc = centres[np.searchsorted(edges, np.arange(N), side="right")]
    f, fallback = hrvcam_desa_frequency(y, fs, fc)
    phase = cumulative_trapezoid(f, dx=1.0 / fs, initial=0.0)        # cycles
    ref = beats.detect(y, fs, clock, fiducial=fiducial)
    cyc = np.interp(ref, clock, phase) if len(ref) else np.zeros(0)
    mean_phase = lambda c: float(np.angle(np.exp(2j * np.pi * c).mean()) / (2 * np.pi)) if len(c) else 0.0
    T0, T1 = clock[0], clock[-1]
    nb = 1 if block is None else max(1, int((T1 - T0) // block) + (1 if (T1 - T0) % block >= 30 else 0))
    if nb == 1:
        origin = mean_phase(cyc)
        k = np.arange(np.ceil(phase[0] - origin), np.floor(phase[-1] - origin) + 1) + origin
        bt = np.interp(k, phase, clock); resets = 0
    else:
        ed = np.r_[T0 + block * np.arange(nb), T1 + 1.0]; out = []; prev = None; resets = 0
        for a, b in zip(ed[:-1], ed[1:]):
            c = cyc[(ref >= a) & (ref < b)]; o = mean_phase(c) if len(c) >= 10 else prev
            if o is None:
                o = mean_phase(cyc)
            if prev is not None:
                d = (o - prev + 0.5) % 1.0 - 0.5
                fb = float(np.median(f[(clock >= a) & (clock < b)]))
                if abs(d) / max(fb, 0.3) <= 0.15:
                    o = prev
                else:
                    o = prev + d; resets += 1
            k = np.arange(np.ceil(phase[0] - o), np.floor(phase[-1] - o) + 1) + o
            q = np.interp(k, phase, clock); q = q[(q >= a) & (q < b)]
            if out and len(q) and q[0] - out[-1] < 0.5 / max(fb, 0.3):      # two origins can place one beat twice
                q = q[1:]
            out.extend(q); prev = o
        bt = np.array(out)
    return (bt, dict(fallback=fallback, f=f, y=y, resets=resets)) if return_info else bt


PUBLISHED = {"gudi": gudi, "hrvcam": hrvcam, "he_19": lambda x, fs: he_snr(x, fs, p_fixed=0.19), "he_snr": he_snr,
             "naito_hr": naito_hr}
