"""E5: published region-selection / weighting rPPG methods, re-implemented from their papers, in one common form.

Every method is expressed as  y(t) = sum_k Wf[t, k] * S[t, k]
  S   per-tile (or per-ROI) signals in the method's own colour model and filtering
  Wf  per-frame weights produced by the method's own rule (piecewise constant for hard-switching methods; blended by
      Hann overlap-add for methods that work on overlapping windows)
This common form lets every method get the same controls (see e5_run.py): weights frozen, smoothed, or applied to
lag-aligned tiles. Choices not stated in the papers are marked OUR CHOICE. Everything AFTER the fused pulse y(t)
(band-pass, polarity, beats on the camera clock, scoring) follows docs/PIPELINE_STANDARD.md, in e5_run.py.

Schedules (epochs, windows, hops, update times) are in samples at fs = C.fs(subject) = 1 / camera frame interval, as
the methods would run on a live frame stream; e5_run.py maps update times to the camera clock wherever they are
compared with beat times.

Methods (literature notes: docs/followup_paper/lit_adaptive_roi.md, lit_extra_methods.md):
  distanceppg  Kumar 2015. Green channel, 0.5-5 Hz zero-phase band-pass per tile, applied WITHIN EACH EPOCH as the
               paper does (§4.2/§5; D49: before, the whole recording was filtered once, which removed the epoch-edge
               transients the method has); Butterworth order 2 (OUR CHOICE: the order is not stated);
               non-overlapping epochs T = 10 s
               (still subjects); tiles with peak-to-peak amplitude >= 8 (8-bit units) rejected; coarse pulse rate from
               the equal-weight sum (replaced by the median of the last 4 epochs if it jumps > 24 bpm); goodness
               G = power within PR +- b / power in 0.5-5 Hz outside it, b = 0.5 Hz (OUR CHOICE: b not stated);
               output sum G_i y_i, epochs concatenated without cross-fade. Tiles: g16 (~1/16 face, their 20x20 px blocks
               at their camera distance).
  kiddle       Kiddle 2023 "best-30 per 10 s segment": green channel; SNR-F = power at PR +- 0.15 Hz vs the rest of
               0.5-5 Hz; best 30 tiles (plain average) per non-overlapping 10 s segment, concatenated. Tiles: g16 tiles of
               the midface zone (their 62 tiles on cheeks, nose, top lip). Variant kiddle_face: same rule on all tiles.
               APPROXIMATION: we keep N = 30, but our midface zone has ~102 usable tiles (87-117), so 30 is ~29 % of
               them against the paper's ~48 % (30 of 62). OUR CHOICE (not in the notes): PR = spectral peak of the tile
               mean in 0.7-3.5 Hz; the green band-pass 0.5-5 Hz, order 2, over the whole recording.
  face2ppg     Alvarez Casado 2023 DMRS: g9 normalised-face grid; per 10 s window (1 s step): drop zero-variance tiles;
               keep tiles with Katz FD ratio (tile / whole face) >= 0.85; drop tiles with DFA alpha < 0.5 (the text's
               rule; its config section says 0.75-1.0); if > 32 remain keep the 32 with most in-band power; if 0-1 remain
               take the top-32 by power; selected tile signals SUMMED; windows Hann overlap-added. Tile signal: POS
               (OUR CHOICE: the paper evaluates several rPPG methods on its regions). OUR CHOICE: the DFA box sizes
               (12 log-spaced, 4 to N/4) and the 0.75-4 Hz energy band.
  kossack      Kossack 2021: five ROIs (forehead, left cheek, right cheek, nose, and their union); POS per ROI; 10 s
               window moved by 3 s; score = min-max(spectral peak magnitude) + min-max(row sum of the ROI correlation
               matrix); the winning ROI supplies the NEWEST 3 s of its window ("assigned to each frame within the three
               seconds time shift"), and the first window all of its 10 s (D49: before, the window's central 3 s, so
               every decision was applied 3.5 s early). OUR CHOICE: "magnitude" read as sqrt of the Hann-window PSD peak
               in 0.75-4 Hz (the paper is ambiguous between magnitude and PSD). The paper outputs HR only; we stitch the
               chosen ROI's waveform segment by segment, without cross-fade (OUR CHOICE: the minimal extension to a
               waveform).
  bobbia       Bobbia 2019 temporal superpixels, approximated by g16 tiles each averaged with its neighbours (their
               900-superpixel variant averages adjacent superpixels): CHROM per tile with Bobbia's 40-240 bpm band
               (BOBBIA_BAND, in place of the toolbox CHROM's 0.7-2.5 Hz; D49: before, the toolbox band plus the
               standard 0.7-3.5 Hz gave an effective 0.76-2.49 Hz, which cut the 2 f0 power the SNR counts), NaN-filled and
               z-scored, without the standard band (the fused output gets it in e5_run.post); SNR_i in dB at the
               tile's own f0 and 2 f0 (half-width 0.1 Hz, OUR CHOICE: not stated); w_i = 10^SNR_i / sum (near
               winner-take-all); 20 s windows, 50% overlap, Hann overlap-add (OUR CHOICE for the stride).
  tile_chrom_fusion  (called li_static before the port.) A FIXED per-tile CHROM pulse fusion: weight map w = 2^SNR, where
               SNR is each g16 tile's whole-recording CHROM SNR (dB, face coordinates) averaged over the OTHER videos
               (leave-one-video-out); constant over time: the no-switching control. It was described as Li 2019 VISAPP,
               but the audit (audit/REVIEW.md 5.7) found it is not that method: it fuses per-tile CHROM pulses with a
               self-estimated tile SNR map instead of the published map training, so the label now says what it is.
"""
from __future__ import annotations
import numpy as np

import common as C  # noqa: F401  (puts the repo root on sys.path)
from scipy.signal import butter, filtfilt

from rppg.signal import fill_nan, bandpass, snr_db, zs
from rppg.methods import pulse, chrom

MIN_PX = 30                                                             # tiles with fewer median pixels are not used
BOBBIA_BAND = (40 / 60, 240 / 60)                                       # Hz, Bobbia 2019: 40-240 bpm


# ------------------------------------------------------------------ helpers
def psd(x, fs, nfft=None):
    x = np.asarray(x, float) - np.mean(x)
    nfft = nfft or max(4096, 1 << int(np.ceil(np.log2(len(x)))))
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / fs), p


def peak_freq(x, fs, lo=0.7, hi=3.5):
    f, p = psd(x, fs); b = (f >= lo) & (f <= hi)
    return float(f[b][np.argmax(p[b])])


def band_ratio(p, f, f0, half, lo=0.5, hi=5.0):
    band = (f >= lo) & (f <= hi); sig = band & (np.abs(f - f0) <= half)
    return p[sig].sum() / max(p[band & ~sig].sum(), 1e-20)


def katz_fd(x):
    x = np.asarray(x, float); L = np.abs(np.diff(x)).sum(); d = np.max(np.abs(x - x[0])); n = len(x) - 1
    if L <= 0 or d <= 0:
        return np.nan
    return np.log10(n) / (np.log10(n) + np.log10(d / L))


_DETREND = {}


def _detrend_matrix(n):
    """Residual-maker of a least-squares straight-line fit on n points (I - X X^+), cached per n."""
    P = _DETREND.get(n)
    if P is None:
        X = np.column_stack([np.arange(n, dtype=float), np.ones(n)])
        P = _DETREND[n] = np.eye(n) - X @ np.linalg.pinv(X)
    return P


def dfa_alpha(x):
    """DFA scaling exponent (linear detrend per box). Vectorised: the same least-squares line fit per box as the
    pre-port np.polyfit loop (equal to ~1e-12), ~20x faster."""
    y = np.cumsum(np.asarray(x, float) - np.mean(x)); N = len(y)
    sizes = np.unique(np.floor(np.logspace(np.log10(4), np.log10(max(5, N // 4)), 12)).astype(int))
    Fs, ns = [], []
    for n in sizes:
        m = N // n
        if m < 2:
            continue
        res = y[:m * n].reshape(m, n) @ _detrend_matrix(n).T
        Fs.append(np.sqrt(np.mean(np.square(res)))); ns.append(n)
    if len(ns) < 3:
        return np.nan
    return float(np.polyfit(np.log(ns), np.log(np.maximum(Fs, 1e-12)), 1)[0])


def ola_weights(n, fs, win_s, hop_s, window_weights):
    """Per-frame weights from per-window weight vectors blended by Hann overlap-add. window_weights: list of
    (start_idx, W_k). Returns (n, K)."""
    K = len(window_weights[0][1]); Wf = np.zeros((n, K)); den = np.zeros(n); L = int(win_s * fs); h = np.hanning(L)
    for s0, w in window_weights:
        e = min(n, s0 + L); hh = h[:e - s0]
        Wf[s0:e] += hh[:, None] * w[None, :]; den[s0:e] += hh
    den[den == 0] = 1
    return Wf / den[:, None]


def segments(n, fs, seg_s):
    L = int(round(seg_s * fs)); return [(s, min(n, s + L)) for s in range(0, n, L)]


# ------------------------------------------------------------------ tile sets
def tile_set(T, grid, zone="all"):
    """Usable tiles of a grid: median pixel count >= MIN_PX and present in >= 95% of frames; optional zone filter."""
    rgb, cnt = T[f"{grid}_rgb"], T[f"{grid}_n"]
    ok = (np.median(cnt, 0) >= MIN_PX) & ((cnt > 0).mean(0) >= 0.95)
    z = zones(T, grid)
    if zone != "all":
        ok &= z == zone
    idx = np.flatnonzero(ok)
    return idx, fill_nan(rgb[:, idx].reshape(len(rgb), -1)).reshape(len(rgb), len(idx), 3), z[idx]


def zones(T, grid):
    v = T[f"{grid}_v"]; zv = T["zone_v"]
    return np.where(v < zv[0], "upper", np.where(v < zv[2], "middle", "lower"))


def green_tiles(rgb, fs, lo=0.5, hi=5.0):
    """Green channel per tile, inverted (pulses up), zero-phase band-pass (the method's own band, not the standard's)."""
    return np.column_stack([bandpass(-fill_nan(rgb[:, k, 1]), fs, lo, hi, order=2) for k in range(rgb.shape[1])])


def green_tiles_per_epoch(rgb, fs, seg_s, lo=0.5, hi=5.0):
    """As green_tiles, but each epoch filtered on its own (DistancePPG). A tail shorter than the default pad length is
    filtered with the longest pad it allows."""
    b, a = butter(2, [lo / (fs / 2), min(hi / (fs / 2), 0.95)], "band")
    g = np.column_stack([-fill_nan(rgb[:, k, 1]) for k in range(rgb.shape[1])]); out = np.zeros_like(g)
    for s0, s1 in segments(len(g), fs, seg_s):
        if s1 - s0 < 2:
            out[s0:s1] = 0.0; continue
        out[s0:s1] = filtfilt(b, a, g[s0:s1], axis=0, padlen=min(3 * len(b), s1 - s0 - 1))
    return out


def method_tiles(rgb, fs, m):
    """Per-tile standard pulse signal (rppg.methods.pulse: method, NaN fill, 0.7-3.5 Hz band-pass, z-score)."""
    return np.column_stack([pulse(rgb[:, k], fs, m) for k in range(rgb.shape[1])])


# ------------------------------------------------------------------ methods: each returns dict(S, Wf, zone, updates)
def distanceppg(T, fs, epoch_s=10.0, b=0.5, a_th=8.0):
    idx, rgb, z = tile_set(T, "g16")
    S = green_tiles_per_epoch(rgb, fs, epoch_s)
    n, K = S.shape; Wf = np.zeros((n, K)); hist = []; ups = []
    for s0, s1 in segments(n, fs, epoch_s):
        seg = S[s0:s1]
        if s1 - s0 < int(2 * fs):
            Wf[s0:s1] = Wf[s0 - 1] if s0 else 1.0 / K; continue
        amp_ok = (seg.max(0) - seg.min(0)) < a_th
        pr = peak_freq(seg[:, amp_ok].sum(1) if amp_ok.any() else seg.sum(1), fs, 0.5, 5.0)
        if len(hist) >= 4 and abs(pr - np.median(hist[-4:])) * 60 > 24:
            pr = float(np.median(hist[-4:]))
        hist.append(pr)
        G = np.zeros(K)
        for k in np.flatnonzero(amp_ok):
            f, p = psd(seg[:, k], fs); G[k] = band_ratio(p, f, pr, b)
        Wf[s0:s1] = G; ups.append(s0 / fs)
    return dict(S=S, Wf=Wf, zone=z, tiles=idx, updates=np.array(ups[1:]), kind="hard")


def kiddle(T, fs, zone="middle", seg_s=10.0, n_best=30):
    idx, rgb, z = tile_set(T, "g16", zone)
    S = green_tiles(rgb, fs)
    n, K = S.shape; Wf = np.zeros((n, K)); ups = []
    for s0, s1 in segments(n, fs, seg_s):
        seg = S[s0:s1]
        if s1 - s0 < int(2 * fs):
            Wf[s0:s1] = Wf[s0 - 1] if s0 else 1.0 / K; continue
        pr = peak_freq(seg.mean(1), fs, 0.7, 3.5)
        snr = np.zeros(K)
        for k in range(K):
            f, p = psd(seg[:, k], fs); snr[k] = band_ratio(p, f, pr, 0.15)
        best = np.argsort(-snr)[:min(n_best, K)]
        w = np.zeros(K); w[best] = 1.0 / len(best); Wf[s0:s1] = w; ups.append(s0 / fs)
    return dict(S=S, Wf=Wf, zone=z, tiles=idx, updates=np.array(ups[1:]), kind="hard")


def face2ppg(T, fs, win_s=10.0, hop_s=1.0, r_max=32, kfd_min=0.85, dfa_min=0.5):
    idx, rgb, z = tile_set(T, "g9")
    S = method_tiles(rgb, fs, "pos")
    n, K = S.shape; L = int(win_s * fs); H = int(hop_s * fs)
    face = S.mean(1); ww = []
    for s0 in range(0, max(1, n - L + 1), H):
        seg = S[s0:s0 + L]; fseg = face[s0:s0 + L]
        var_ok = seg.std(0) > 1e-9
        kg = katz_fd(fseg)
        kfd = np.array([katz_fd(seg[:, k]) for k in range(K)])
        keep = var_ok & (kfd / kg >= kfd_min)
        alpha = np.array([dfa_alpha(seg[:, k]) if keep[k] else np.nan for k in range(K)])
        keep &= ~(alpha < dfa_min)
        f, _ = psd(seg[:, 0], fs); band = (f >= 0.75) & (f <= 4.0)
        energy = np.array([psd(seg[:, k], fs)[1][band].sum() for k in range(K)])
        if keep.sum() > r_max:
            sel = np.flatnonzero(keep)[np.argsort(-energy[keep])[:r_max]]
        elif keep.sum() >= 2:
            sel = np.flatnonzero(keep)
        else:
            sel = np.argsort(-energy)[:r_max]
        w = np.zeros(K); w[sel] = 1.0; ww.append((s0, w))
    Wf = ola_weights(n, fs, win_s, hop_s, ww)
    return dict(S=S, Wf=Wf, zone=z, tiles=idx, updates=np.array([s / fs + win_s / 2 for s, _ in ww]), kind="ola")


KOSSACK_ZONES = np.array(["upper", "middle", "middle", "middle", "mixed"])   # forehead, cheeks, nose, union


def kossack(Rg, T, fs, win_s=10.0, hop_s=3.0):
    """Rg: region traces (results/regions/<subject>.npz). ROIs: forehead, cheek_left, cheek_right, nose, union of the
    four. Returns roi=True so e5_run.py splits the union ROI's share by its pixel composition (for every Kossack
    variant, including the fast one)."""
    rois = {k: fill_nan(Rg[k]) for k in ["forehead", "cheek_left", "cheek_right"]}
    rois["nose"] = fill_nan(T["nose"])
    cnts = {"forehead": Rg["n_forehead"], "cheek_left": Rg["n_cheek_left"], "cheek_right": Rg["n_cheek_right"], "nose": T["n_nose"]}
    tot = sum(c.astype(float) for c in cnts.values())
    rois["union"] = sum(cnts[k][:, None] * rois[k] for k in cnts) / np.maximum(tot, 1)[:, None]
    names = list(rois)
    S = np.column_stack([pulse(rois[k], fs, "pos") for k in names])
    n, K = S.shape; L = int(win_s * fs); H = int(hop_s * fs); Wf = np.zeros((n, K)); ups = []
    starts = list(range(0, max(1, n - L + 1), H))
    for j, s0 in enumerate(starts):
        seg = S[s0:s0 + L]
        mx = []
        for k in range(K):
            f, p = psd(seg[:, k], fs); b = (f >= 0.75) & (f <= 4.0); mx.append(np.sqrt(p[b].max()))
        cs = np.corrcoef(seg.T).sum(1)
        mm = lambda a: (a - a.min()) / (a.max() - a.min()) if a.max() > a.min() else np.zeros_like(a)
        best = int(np.argmax(mm(np.array(mx)) + mm(cs)))
        a_, b_ = s0 + L - H, s0 + L                                          # the window's newest 3 s
        if j == 0:
            a_ = 0
        if j == len(starts) - 1:
            b_ = n
        w = np.zeros(K); w[best] = 1.0; Wf[a_:b_] = w; ups.append(a_ / fs)
    return dict(S=S, Wf=Wf, zone=KOSSACK_ZONES.copy(), tiles=np.arange(K), roi_names=names, roi=True,
                updates=np.array(ups[1:]), kind="hard")


def bobbia(T, fs, win_s=20.0, hop_s=10.0, half=0.1, cache=None):
    """cache: optional dict shared by calls on the SAME T and fs (bobbia and bobbia_fast use identical tile signals)."""
    if cache is not None and "bobbia" in cache:
        idx, z, S = cache["bobbia"]
    else:
        idx, rgb, z = tile_set(T, "g16")
        G = 16; pos = {t: i for i, t in enumerate(idx)}
        nb = []                                                      # neighbour averaging (8-neighbourhood + self)
        for t in idx:
            r, c = divmod(t, G)
            nb.append([pos[rr * G + cc] for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                       if 0 <= rr < G and 0 <= cc < G and (rr * G + cc) in pos])
        rgbn = np.stack([rgb[:, j].mean(1) for j in nb], 1)
        S = np.column_stack([zs(fill_nan(chrom(fill_nan(rgbn[:, k]), fs, band=BOBBIA_BAND)))
                             for k in range(rgbn.shape[1])])
        if cache is not None:
            cache["bobbia"] = (idx, z, S)
    n, K = S.shape; L = int(win_s * fs); H = int(hop_s * fs); ww = []
    starts = list(range(0, max(1, n - L + 1), H))
    if starts[-1] + L < n:
        starts.append(max(0, n - L))
    for s0 in starts:
        seg = S[s0:s0 + L]; snr = np.zeros(K)
        for k in range(K):
            f, p = psd(seg[:, k], fs); b = (f >= 40 / 60) & (f <= 240 / 60); f0 = f[b][np.argmax(p[b])]
            sig = b & ((np.abs(f - f0) <= half) | (np.abs(f - 2 * f0) <= half))
            snr[k] = 10 * np.log10(p[sig].sum() / max(p[b & ~sig].sum(), 1e-20))
        e = np.exp((snr - snr.max()) * np.log(10)); ww.append((s0, e / e.sum()))     # 10^SNR / sum, stable
    Wf = ola_weights(n, fs, win_s, hop_s, ww)
    return dict(S=S, Wf=Wf, zone=z, tiles=idx, updates=np.array([s / fs + win_s / 2 for s, _ in ww]), kind="ola")


def tile_chrom_fusion(T, fs, snr_map):
    """Static per-tile CHROM pulse fusion (formerly 'li_static'). snr_map: (256,) mean CHROM SNR (dB) per g16 tile from
    OTHER videos (face coordinates); weights 2^SNR, constant over time."""
    idx, rgb, z = tile_set(T, "g16")
    S = method_tiles(rgb, fs, "chrom")
    w = 2.0 ** np.nan_to_num(snr_map[idx], nan=-30.0); w /= w.sum()
    return dict(S=S, Wf=np.tile(w, (len(S), 1)), zone=z, tiles=idx, updates=np.array([]), kind="static")


def tile_snr_map(T, fs):
    """CHROM SNR (dB) of every g16 tile over the whole recording (NaN for unusable tiles): input to tile_chrom_fusion."""
    idx, rgb, _ = tile_set(T, "g16")
    S = method_tiles(rgb, fs, "chrom"); f0 = peak_freq(S.mean(1), fs)
    out = np.full(256, np.nan)
    for j, t in enumerate(idx):
        out[t] = snr_db(S[:, j], fs, f0)
    return out
