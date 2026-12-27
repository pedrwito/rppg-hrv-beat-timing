"""E5, deep-learning part: where do TS-CAN, DeepPhys and EfficientPhys look, does their spatial attention move between
face zones, and what does it cost HRV?

Models: rPPG-Toolbox implementations with the toolbox's PURE-trained weights (final_model_release/PURE_*.pth; never the
UBFC-trained ones: we test on UBFC).

Preprocessing, as the toolbox's PURE->UBFC-rPPG inference configs (configs/infer_configs/PURE_UBFC-rPPG_{TSCAN_BASIC,
DEEPPHYS_BASIC,EFFICIENTPHYS}.yaml) and dataset/data_loader/BaseLoader.py:
  - Haar-cascade face box on the FIRST frame only (largest box if several), enlarged 1.5x about its centre and kept
    fixed for the whole video (DO_DYNAMIC_DETECTION False); frames RGB, cropped, resized to 72x72 with INTER_AREA.
  - The data transforms run on the WHOLE recording, before chunking (BaseLoader.preprocess, then .chunk):
      TS-CAN, DeepPhys   [DiffNormalized, Standardized] stacked on the channel axis. DiffNormalized:
                         (x[t+1] - x[t]) / (x[t+1] + x[t] + 1e-7), divided by ONE SD over the whole recording, a zero
                         frame appended at the end; Standardized: minus the recording mean, over the recording SD.
      EfficientPhys      Standardized (whole recording); the model differences its input internally, so each chunk is
                         given one extra frame (the toolbox appends the batch's last frame).
    The follow-up v2 code normalised each 180-frame chunk separately and put a zero difference at every chunk end
    (audit/REVIEW.md, "DL preprocessing": up to +11 ms IBI RMS on d1_6). Fixed here; `--chunk-norm` reproduces the
    old per-chunk normalisation for the sensitivity comparison only.
  - 180-frame chunks; frame depth 10 (TS-CAN / EfficientPhys temporal-shift segments never cross a chunk).
  - EfficientPhys's extra frame: the toolbox concatenates the 4 chunks of a test batch and appends the batch's last
    frame, so inside a batch a chunk's last difference reaches the next chunk in the batch (with its lexicographic file
    order not always the next chunk in time), and the batch's last difference is zero. We give each chunk its TRUE next
    frame (the toolbox result for consecutive chunks) and repeat the last frame only at the end of the video.
  - OUR CHOICE: the toolbox drops the last partial chunk; we also run it (trimmed to a multiple of 10 frames, at least
    30) so the output covers the whole scored window.
Output: the model predicts the DiffNormalized pulse, so output t is the change from frame t to t+1. It is integrated
with a leading zero (pulse[t] = sum of outputs before t, i.e. frame t; the v2 code put it one frame early), then the
standard post-processing (0.7-3.5 Hz band-pass, z-score), polarity matched to the face POS of the same recording (as
v2; rppg.signal.orient's skew rule flips some integrated DL outputs, see score_variant), beats on the camera clock
(C.beats_of) and C.score.

Attention: forward hooks on attn_mask_1 (70x70) and attn_mask_2 (33x33), per frame. Each mask pixel is mapped to the
image through the fixed crop box and given a zone from that frame's landmarks: outside the face oval ("off-face"), or
upper / middle / lower (face-coordinate v against the brows and upper-lip lines, as for the E5 tiles). Zone attention
share per frame = mask mass in the zone / mask mass on the face. Caveat (audit): the masks gate learned features; they
carry no feature amplitude or sign, so a zone's attention share is not its physiological weight, and most of the mask
mass is off the face.

Variants per model:
  method          as published
  frozen_attn     both masks replaced by their whole-video mean, so attention can no longer move. NOT a clean control:
                  replacing the masks changes the network's computation, not only the movement of attention. For
                  EfficientPhys in particular the masks are computed from the motion branch itself (there is no
                  separate appearance branch), so a frozen mask is a different feature gate for every frame; read
                  method - frozen_attn as a network intervention, not as the cost of attention movement alone.
  aligned_video   every crop pixel's time series shifted by its zone's lag (exact FFT shift), so upper / middle /
                  lower pulses coincide in the input; masks free. (Shifting raw pixels also shifts motion and
                  appearance, not only the pulse.)
Zone lags: standard POS (C.pulse) on the usable g16 tiles of each zone vs the all-tile mean, narrow-band xcorr over the
scored window, + = later (as e5_run.py).

Stress mode (--stress): the constructed worst case of the E5 stress experiment (middle zone always degraded, upper and
lower alternating every P = 1, 2, 5, 20 s on the camera clock): Gaussian sensor noise sigma = 8 (8-bit units) per
camera pixel, i.e. sigma / sqrt(camera pixels per crop pixel) on the degraded zone's crop pixels, clipped to 0-255,
added BEFORE the toolbox normalisation.

Outputs (paths relative to this folder):
  results/e5_dl_per_video.csv              one row per subject x model x variant, plus the face_pos baseline
  results/e5_dl_dynamics/<subject>.npz     per-frame zone shares, predicted timing tau, mean mask 1
  results/e5_dl_stress_per_video.csv, results/e5_dl_stress_dynamics/   (--stress)
  results/e5_dl_per_video_chunknorm.csv    (--chunk-norm: old per-chunk normalisation, sensitivity only)
  With 5 or fewer subjects on the command line the CSV name gets a _<subjects> suffix.

Run:  cd studies/followup_hrv;  python e5_dl.py [--stress] [--chunk-norm] [--rescore] [subjects...]
  --rescore   no inference: re-score the model outputs saved in the dynamics npz files (y_<variant>, used) against
              the current reference records / beat detector, keeping the attention columns of the existing CSV.
GPU worker processes: RPPG_WORKERS (default 8; each holds a CUDA context and ~1 GB RAM, so 2-3 is plenty).
"""
from __future__ import annotations
import os
import sys
import time
import zlib
from multiprocessing import get_context
import numpy as np
import pandas as pd
import cv2

import common as C
import e5_methods as M
from rppg import ubfc, paths
from rppg.hrv import hrv, HRV_KEYS
from rppg.methods import pulse
from rppg.signal import zs, bandpass, narrow, xcorr_lag, dominant_hz, orient

TB = paths.TOOLBOX
ZONES = C.ZONES
MODELS = ["tscan", "deepphys", "efficientphys"]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
             150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
CHUNK, SZ, DEPTH = 180, 72, 10
STRESS_PERIODS = (1.0, 2.0, 5.0, 20.0)
STRESS_SIGMA = 8.0
SCORE_DROP = ("offsets", "ref_beats")

_MODELS: dict = {}


# ------------------------------------------------------------------ models (toolbox code, PURE weights)
def _torch():
    import torch
    if str(TB) not in sys.path:
        sys.path.insert(0, str(TB))
    return torch


def load_model(name):
    if name in _MODELS:
        return _MODELS[name]
    torch = _torch()
    from neural_methods.model.TS_CAN import TSCAN
    from neural_methods.model.DeepPhys import DeepPhys
    from neural_methods.model.EfficientPhys import EfficientPhys
    if name == "tscan":
        m = TSCAN(frame_depth=DEPTH, img_size=SZ); w = "PURE_TSCAN.pth"
    elif name == "deepphys":
        m = DeepPhys(img_size=SZ); w = "PURE_DeepPhys.pth"
    else:
        m = EfficientPhys(frame_depth=DEPTH, img_size=SZ); w = "PURE_EfficientPhys.pth"
    sd = torch.load(TB / "final_model_release" / w, map_location="cpu")
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _MODELS[name] = m.to(dev).eval()
    return _MODELS[name]


# ------------------------------------------------------------------ video: toolbox face crop
def face_box(rgb0):
    """BaseLoader.face_detection, backend HC, USE_LARGE_FACE_BOX, coefficient 1.5 (integer box as the toolbox stores
    it). Returns the box clipped to the frame as (x0, y0, w, h)."""
    det = cv2.CascadeClassifier(str(TB / "dataset" / "haarcascade_frontalface_default.xml"))
    fz = det.detectMultiScale(rgb0[:, :, :3].astype(np.uint8))
    box = [float(v) for v in fz[np.argmax(fz[:, 2])]] if len(fz) else [0.0, 0.0, rgb0.shape[0], rgb0.shape[1]]  # toolbox's (h, w) order
    c = 1.5
    box[0] = max(0, box[0] - (c - 1) / 2 * box[2]); box[1] = max(0, box[1] - (c - 1) / 2 * box[3])
    box[2] *= c; box[3] *= c
    x0, y0, bw, bh = (int(v) for v in box)
    H, W = rgb0.shape[:2]
    x1, y1 = min(x0 + bw, W), min(y0 + bh, H)
    return max(x0, 0), max(y0, 0), x1 - max(x0, 0), y1 - max(y0, 0)


def read_crop(subject):
    """All frames cropped with the first frame's box and resized to 72x72 (float32, RGB, 0-255)."""
    cap = cv2.VideoCapture(str(ubfc.video_path(subject)))
    ok, f = cap.read()
    box = face_box(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    x0, y0, bw, bh = box
    frames = []
    while ok:
        crop = cv2.cvtColor(f[y0:y0 + bh, x0:x0 + bw], cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(crop, (SZ, SZ), interpolation=cv2.INTER_AREA))
        ok, f = cap.read()
    cap.release()
    return np.asarray(frames).astype(np.float32), box


def zone_maps(lms, valid, n, box, size, zone_v):
    """Per frame: (size x size) int8 map, -1 off-face, 0/1/2 = upper/middle/lower."""
    x0, y0, bw, bh = box
    jj, ii = np.meshgrid(np.arange(size), np.arange(size))
    py = y0 + (ii + 0.5) * bh / size
    out = np.full((n, size, size), -1, np.int8); last = None
    for t in range(n):
        if t < len(valid) and (valid[t] or last is None):
            last = lms[t].astype(np.float32)
        lo, hi = last.min(0), last.max(0); c, half = (lo + hi) / 2, (hi - lo) / 2
        oval = ((last[FACE_OVAL] - [x0, y0]) * [size / bw, size / bh]).astype(np.int32)
        m = np.zeros((size, size), np.uint8); cv2.fillPoly(m, [oval], 1)
        v = (py - c[1]) / half[1]
        zz = np.where(v < zone_v[0], 0, np.where(v < zone_v[2], 1, 2)).astype(np.int8)
        out[t] = np.where(m > 0, zz, -1)
    return out


# ------------------------------------------------------------------ toolbox transforms
def diff_normalize(x):
    """BaseLoader.diff_normalize_data on an (n, h, w, c) array: one SD over all of x, zero frame appended."""
    d = (x[1:] - x[:-1]) / (x[1:] + x[:-1] + 1e-7)
    d /= np.std(d, dtype=np.float64)
    d = np.concatenate([d, np.zeros_like(d[:1])]); d[np.isnan(d)] = 0
    return d.astype(np.float32, copy=False)


def standardize(x):
    """BaseLoader.standardized_data: one mean and SD over all of x."""
    d = x - np.mean(x, dtype=np.float64)
    d /= np.std(d, dtype=np.float64); d[np.isnan(d)] = 0
    return d.astype(np.float32, copy=False)


def chunks(n):
    out = [(s, s + CHUNK) for s in range(0, n - CHUNK + 1, CHUNK)]
    e = out[-1][1] if out else 0
    rem = (n - e) // DEPTH * DEPTH
    if rem >= 30:                                                   # OUR CHOICE: the toolbox drops this partial chunk
        out.append((e, e + rem))
    return out


def _ndiff(seg):
    return (seg[1:] - seg[:-1]) / (seg[1:] + seg[:-1] + 1e-7)


def recording_stats(x, block=256):
    """The scalars of the toolbox's whole-recording transforms, accumulated in blocks (no full-size temporaries):
    SD of all normalised frame differences (DiffNormalized), mean and SD of all values (Standardized)."""
    n = len(x); s = ss = ds = dss = 0.0; cnt = dcnt = 0
    for a in range(0, n, block):
        b = min(n, a + block); v = x[a:b].astype(np.float64)
        s += v.sum(); ss += (v * v).sum(); cnt += v.size
        d = _ndiff(x[a:min(b + 1, n)].astype(np.float64))
        ds += d.sum(); dss += (d * d).sum(); dcnt += d.size
    mean = s / cnt
    return dict(diff_sd=np.sqrt(dss / dcnt - (ds / dcnt) ** 2), mean=mean, sd=np.sqrt(ss / cnt - mean ** 2))


def chunk_inputs(frames, name, chunk_norm=False, stats=None):
    """Yields (s0, s1, model input (frames, h, w, c)) per chunk. Default: the toolbox's whole-recording DiffNormalized /
    Standardized (BaseLoader.diff_normalize_data / standardized_data, then .chunk), applied chunk by chunk with the
    recording's scalars, so a chunk's last difference uses the true next frame and only the recording's last frame
    gets the toolbox's appended zero."""
    n = len(frames)
    if chunk_norm:                                                  # v2 behaviour, for the sensitivity run only
        for s0, s1 in chunks(n):
            x = frames[s0:s1]
            if name == "efficientphys":
                inp = standardize(x); yield s0, s1, np.concatenate([inp, inp[-1:]], 0)
            else:
                yield s0, s1, np.concatenate([diff_normalize(x), standardize(x)], axis=3)
        return
    st = stats or recording_stats(frames)
    for s0, s1 in chunks(n):
        if name == "efficientphys":
            seg = frames[s0:min(s1 + 1, n)]
            if len(seg) == s1 - s0:                                 # end of the video: repeat the last frame
                seg = np.concatenate([seg, seg[-1:]], 0)
            yield s0, s1, ((seg - st["mean"]) / st["sd"]).astype(np.float32)
        else:
            d = _ndiff(frames[s0:min(s1 + 1, n)].astype(np.float64)) / st["diff_sd"]
            if len(d) < s1 - s0:                                    # last frame of the recording: appended zero
                d = np.concatenate([d, np.zeros_like(d[:1])], 0)
            d[np.isnan(d)] = 0
            z = (frames[s0:s1] - st["mean"]) / st["sd"]
            yield s0, s1, np.concatenate([d, z], axis=3).astype(np.float32)


def run_model(name, frames, freeze=None, chunk_norm=False, stats=None):
    """Per-frame output (the pulse derivative), the frames covered, mask1 (n_used,70,70), mask2 (n_used,33,33).
    freeze: (mean1, mean2) imposed on both attention masks."""
    torch = _torch()
    model = load_model(name); dev = next(model.parameters()).device
    caps = {"m1": [], "m2": []}; hooks = []
    for k, mod in (("m1", model.attn_mask_1), ("m2", model.attn_mask_2)):
        def hook(mod_, inp, out, k=k):
            if freeze is not None:
                fz = torch.as_tensor(freeze[0 if k == "m1" else 1], device=out.device, dtype=out.dtype)
                out = fz[None, None].expand_as(out).contiguous()
            caps[k].append(out.detach().float().cpu().numpy()[:, 0])
            return out
        hooks.append(mod.register_forward_hook(hook))
    n = len(frames); y = np.full(n, np.nan); used = np.zeros(n, bool)
    try:
        with torch.no_grad():
            for s0, s1, inp in chunk_inputs(frames, name, chunk_norm, stats):
                t = torch.as_tensor(np.ascontiguousarray(inp.transpose(0, 3, 1, 2)), dtype=torch.float32, device=dev)
                y[s0:s1] = model(t).float().cpu().numpy().ravel()[: s1 - s0]; used[s0:s1] = True
    finally:
        for h in hooks:
            h.remove()
    return y, used, np.concatenate(caps["m1"])[: used.sum()], np.concatenate(caps["m2"])[: used.sum()]


# ------------------------------------------------------------------ signals
def shift_cols(X, sec, fs, pad_s=10.0, block=1024):
    """rppg.signal.shift applied to every column of X (n, P) (same padding, same FFT phase ramp), in column blocks."""
    X = np.asarray(X); n = len(X)
    if sec == 0 or n < 4:
        return X.copy()
    p = min(n - 1, int(pad_s * fs) + int(np.ceil(abs(sec) * fs)) + 1); N = n + 2 * p
    ramp = np.exp(2j * np.pi * np.fft.rfftfreq(N, 1 / fs) * sec)[:, None]
    if N % 2 == 0:
        ramp[-1] = 0.0
    out = np.empty(X.shape, X.dtype)
    for c in range(0, X.shape[1], block):
        Xp = np.pad(X[:, c:c + block].astype(np.float64), ((p, p), (0, 0)), mode="reflect")
        out[:, c:c + block] = np.fft.irfft(np.fft.rfft(Xp, axis=0) * ramp, N, axis=0)[p:p + n]
    return out


def zone_lags(subject, fs, f0, i0, i1):
    T = np.load(C.RES / "tiles_e5" / f"{subject}.npz")
    _, rgb, zone = M.tile_set(T, "g16")
    Sx = M.method_tiles(rgb, fs, "pos"); ref_sig = narrow(zs(Sx.mean(1)), fs, f0)
    L = {zn: xcorr_lag(narrow(zs(Sx[:, zone == zn].mean(1)), fs, f0)[i0:i1], ref_sig[i0:i1], fs)[0]
         if (zone == zn).any() else 0.0 for zn in ZONES}
    return L, T["zone_v"]


def shares(mask, zmap):
    """mask (n,h,w), zmap (n,h,w) int8 -> (n,3) zone shares of the on-face mass, (n,) off-face share."""
    n = min(len(mask), len(zmap)); mask, zmap = mask[:n], zmap[:n]
    tot = mask.reshape(n, -1).sum(1); face = np.where(zmap >= 0, mask, 0).reshape(n, -1).sum(1)
    sh = np.column_stack([np.where(zmap == k, mask, 0).reshape(n, -1).sum(1) / np.maximum(face, 1e-12) for k in range(3)])
    return sh, 1 - face / np.maximum(tot, 1e-12)


from e5_stress import degraded  # noqa: E402  (same zone schedule as the classical stress test)


def dl_pulse(y, used):
    """Integrate the per-frame derivative (output t = change from frame t to t+1) so that sample t is frame t."""
    sig = np.where(used, np.nan_to_num(y), 0.0)
    return np.concatenate([[0.0], np.cumsum(sig)[:-1]])


def score_row(subject, rb, R):
    return {k: v for k, v in C.score(rb, R).items() if k not in SCORE_DROP}


# ------------------------------------------------------------------ one recording
def work_one(subject, frames, box, ctx, pert=None, chunk_norm=False):
    R, fs, a, times, face_pos, n = ctx["R"], ctx["fs"], ctx["R"]["delay"], ctx["times"], ctx["face_pos"], len(frames)
    i0, i1, Lz, zone_v, z70, z33, z72 = (ctx[k] for k in ("i0", "i1", "Lz", "zone_v", "z70", "z33", "z72"))
    if pert is not None:
        rng = np.random.default_rng(zlib.crc32(f"dl|{subject}|{pert['scenario']}|{pert['period']}".encode()))
        D = degraded(times - times[0], pert["scenario"], pert["period"])          # (n, 3) upper/middle/lower
        px_area = (box[2] / SZ) * (box[3] / SZ)                                    # camera pixels averaged per crop pixel
        sd = pert["sigma"] / np.sqrt(max(px_area, 1.0))
        on = np.zeros((n, SZ, SZ), bool)
        for k in range(3):
            on |= (z72 == k) & D[:, k][:, None, None]
        noise = rng.standard_normal(frames.shape, dtype=np.float32)
        noise *= (sd * on)[..., None]
        frames = np.clip(frames + noise, 0, 255); del noise, on
    # aligned video: each crop pixel shifted by its zone lag (zone = the pixel's most common label over the video)
    zpix = np.apply_along_axis(lambda c: np.bincount(c + 1, minlength=4).argmax() - 1, 0, z72.reshape(n, -1)).reshape(SZ, SZ)
    al = frames.copy()
    for k, zn in enumerate(ZONES):
        m = zpix == k
        if m.any():
            blk = al[:, m, :]; sh_ = blk.shape
            al[:, m, :] = shift_cols(blk.reshape(n, -1), Lz[zn], fs).reshape(sh_)
    refb = R["beats"][(R["beats"] >= R["t0"]) & (R["beats"] <= R["t1"])]
    rmssd0 = hrv(refb, R["exclude"])["rmssd"]
    rows, dyn = [], {}
    st_f, st_al = (None, None) if chunk_norm else (recording_stats(frames), recording_stats(al))
    for name in MODELS:
        y, used, m1, m2 = run_model(name, frames, chunk_norm=chunk_norm, stats=st_f)
        mean1, mean2 = m1.mean(0), m2.mean(0)
        variants = {"method": (y, used),
                    "frozen_attn": run_model(name, frames, freeze=(mean1, mean2), chunk_norm=chunk_norm, stats=st_f)[:2],
                    "aligned_video": run_model(name, al, chunk_norm=chunk_norm, stats=st_al)[:2]}
        idx_used = np.flatnonzero(used)
        sh1, off1 = shares(m1, z70[idx_used]); sh2, off2 = shares(m2, z33[idx_used])
        share = np.full((n, 3), np.nan); share[idx_used[: len(sh1)]] = sh1
        tau = np.nansum(share * np.array([Lz[z] for z in ZONES])[None, :], 1)
        sec = int(round(fs)); w = idx_used[: len(sh1)]
        d1s = np.abs(sh1[sec:] - sh1[:-sec]) if len(sh1) > sec else np.zeros((1, 3))
        dom = np.argmax(sh1, 1)
        dur_min = len(sh1) / fs / 60
        tb = np.interp(refb + a, times, np.nan_to_num(tau))
        pred = np.sqrt(rmssd0 ** 2 + np.mean((1000 * np.diff(np.diff(tb))) ** 2)) - rmssd0
        dyn[name] = dict(share=share.astype(np.float32), tau=tau.astype(np.float32), mean_mask1=mean1.astype(np.float32))
        zm = z70[w]                                                     # uniform-attention reference: pixel areas
        area_off = float(np.mean(zm < 0)); area_z = [float(np.mean(zm[zm >= 0] == k)) for k in range(3)]
        common = dict(subject=subject, method=name, off_face_share_m1=float(off1.mean()), off_face_share_m2=float(off2.mean()),
                      off_face_area_frac=area_off, area_upper=area_z[0], area_middle=area_z[1], area_lower=area_z[2],
                      share_upper_mean=float(np.nanmean(sh1[:, 0])), share_middle_mean=float(np.nanmean(sh1[:, 1])),
                      share_lower_mean=float(np.nanmean(sh1[:, 2])),
                      dshare_1s_upper_med=float(np.median(d1s[:, 0])), dshare_1s_middle_med=float(np.median(d1s[:, 1])),
                      dshare_1s_lower_med=float(np.median(d1s[:, 2])), dshare_1s_max_p95=float(np.percentile(d1s.max(1), 95)),
                      pct_seconds_big_shift=100 * float(np.mean(d1s.max(1) > 0.2)),
                      dominant_zone_changes_per_min=float(np.sum(np.diff(dom) != 0) / max(dur_min, 1e-6)),
                      frame_to_frame_share_change_med=float(np.median(np.abs(np.diff(sh1, axis=0)).max(1))),
                      tau_range_ms=1000 * float(np.nanmax(tau[w]) - np.nanmin(tau[w])), tau_sd_ms=1000 * float(np.nanstd(tau[w])),
                      pred_rmssd_inflation_ms=float(pred), lag_upper_ms=1000 * Lz["upper"], lag_middle_ms=1000 * Lz["middle"],
                      lag_lower_ms=1000 * Lz["lower"], frames_covered_pct=100 * float(used.mean()))
        dyn[name]["used"] = used
        for var, (yy, uu) in variants.items():
            dyn[name][f"y_{var}"] = yy.astype(np.float32)                  # raw model output: lets --rescore re-score
            rows.append(dict(common, variant=var, **score_variant(subject, yy, uu, ctx)))
    rows.append(dict(subject=subject, method="face_pos", variant="baseline", **score_row(subject, C.beats_of(subject, face_pos), R)))
    if pert is not None:
        for r in rows:
            r.update(scenario=pert["scenario"], period_s=pert["period"], sigma_px=pert["sigma"])
    dyn_path(subject, pert, chunk_norm).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dyn_path(subject, pert, chunk_norm), box=np.array(box),
                        **{f"{m}__{k}": v for m, dd in dyn.items() for k, v in dd.items()})
    return rows


def dyn_path(subject, pert=None, chunk_norm=False):
    d = "e5_dl_chunknorm_dynamics" if chunk_norm else "e5_dl_dynamics" if pert is None else "e5_dl_stress_dynamics"
    tag_ = "" if pert is None else f"__{pert['scenario']}_{pert['period']:g}s"
    return C.RES / d / f"{subject}{tag_}.npz"


def score_variant(subject, y, used, ctx):
    """Model output -> standard pulse -> camera-clock beats -> scores. Polarity: the sign that correlates positively with
    the recording's face POS (matching a reference signal, as v2). rppg.signal.orient is NOT used: on the integrated DL
    outputs its derivative-skew rule picked the wrong sign in 14 of 450 normal-mode runs (e.g. all three models on
    subject44, ~100 % missed beats); whether it agrees is kept as the diagnostic column orient_agrees_face_pos."""
    p = zs(bandpass(dl_pulse(y, used), ctx["fs"]))
    fp = ctx["face_pos"]
    po = p if np.corrcoef(p, fp)[0, 1] >= 0 else -p
    agree = bool(np.array_equal(orient(p), po))
    return dict(orient_agrees_face_pos=agree, **score_row(subject, C.beats_of(subject, po), ctx["R"]))


def scoring_context(subject, n=None):
    R = C.ref(subject); fs = C.fs(subject)
    face_pos = C.pulse_of(subject, C.traces(subject)["face"])
    n = len(face_pos) if n is None else min(n, len(face_pos)); face_pos = face_pos[:n]
    times = C.times(subject, n)
    i0, i1 = int(np.searchsorted(times, R["t0"] + R["delay"])), int(np.searchsorted(times, R["t1"] + R["delay"]))
    return dict(R=R, fs=fs, face_pos=face_pos, times=times, i0=i0, i1=i1)


def rescore(args):
    """Re-score saved model outputs (dynamics npz) against the current reference records and beat detector; the
    attention / dynamics columns are kept from the existing CSV rows."""
    subject, rows, chunk_norm = args
    ctx = scoring_context(subject); out = []
    for r in rows:
        r.pop("polarity_agrees_face_pos", None)                         # pre-fix diagnostic column (orient() polarity)
        if r["method"] == "face_pos":
            sc = score_row(subject, C.beats_of(subject, ctx["face_pos"]), ctx["R"])
        else:
            pert = None if "scenario" not in r or pd.isna(r.get("scenario")) else dict(scenario=r["scenario"], period=r["period_s"])
            z = np.load(dyn_path(subject, pert, chunk_norm))
            sc = score_variant(subject, z[f"{r['method']}__y_{r['variant']}"].astype(float), z[f"{r['method']}__used"], ctx)
        out.append({**r, **sc})
    return out


def work(args):
    subject, stress, chunk_norm = args
    t_start = time.time()
    try:
        _torch().set_num_threads(1)
        frames, box = read_crop(subject)
        ctx = scoring_context(subject, len(frames))
        n, fs, i0, i1 = len(ctx["face_pos"]), ctx["fs"], ctx["i0"], ctx["i1"]; frames = frames[:n]
        f0 = dominant_hz(ctx["face_pos"][i0:i1], fs)
        Lz, zone_v = zone_lags(subject, fs, f0, i0, i1)
        lms, valid = ubfc.landmarks(subject)
        ctx.update(Lz=Lz, zone_v=zone_v, z70=zone_maps(lms, valid, n, box, 70, zone_v),
                   z33=zone_maps(lms, valid, n, box, 33, zone_v), z72=zone_maps(lms, valid, n, box, SZ, zone_v))
        del lms
        perts = [dict(scenario="worst", period=P, sigma=STRESS_SIGMA) for P in STRESS_PERIODS] if stress else [None]
        rows = []
        for pert in perts:
            rows += work_one(subject, frames, box, ctx, pert, chunk_norm)
        print(f"{subject} done ({time.time() - t_start:.0f} s)", flush=True)
        return subject, rows
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        print(subject, "FAILED", repr(e), flush=True)
        return subject, None


def out_path(subs, stress, chunk_norm):
    tag = "" if len(subs) > 5 else "_" + "_".join(subs)
    base = "e5_dl_stress_per_video" if stress else "e5_dl_per_video"
    return C.RES / f"{base}{'_chunknorm' if chunk_norm else ''}{tag}.csv"


def summary(d):
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 60)
    keys = [k for k in C.DELTA_KEYS if k in d.columns]
    by = (["scenario", "period_s"] if "scenario" in d.columns else []) + ["method", "variant"]
    print(d.groupby(by, sort=False)[keys].median().round(2).to_string())
    dc = ["off_face_share_m1", "off_face_area_frac", "area_upper", "area_middle", "area_lower", "share_upper_mean",
          "share_middle_mean", "share_lower_mean", "dshare_1s_upper_med", "dshare_1s_max_p95", "pct_seconds_big_shift",
          "dominant_zone_changes_per_min", "frame_to_frame_share_change_med", "tau_range_ms", "tau_sd_ms", "pred_rmssd_inflation_ms"]
    m = d[d.variant == "method"]
    print(m.groupby(by[:-1])[dc].median().round(3).to_string())


def main(argv):
    import warnings
    warnings.filterwarnings("ignore")
    stress, chunk_norm = "--stress" in argv, "--chunk-norm" in argv
    subs = [s for s in argv if not s.startswith("--")] or C.subjects()
    out = out_path(subs, stress, chunk_norm)
    if "--rescore" in argv:                                            # no inference: re-score the saved outputs
        d = pd.read_csv(out); t0 = time.time()
        jobs = [(s, g.to_dict("records"), chunk_norm) for s, g in d.groupby("subject", sort=False)]
        with get_context("spawn").Pool(max(1, min(C.WORKERS, len(jobs)))) as pool:
            d = pd.DataFrame([r for rs in pool.map(rescore, jobs, chunksize=1) for r in rs])
        d.to_csv(out, index=False)
        print(f"{out.name}: re-scored {d.subject.nunique()} recordings, {len(d)} rows, {time.time() - t0:.0f} s")
        summary(d); return
    rows, failed, t0 = [], [], time.time()
    nproc = max(1, min(C.WORKERS, len(subs)))
    with get_context("spawn").Pool(nproc, maxtasksperchild=4) as pool:
        for s, r in pool.imap_unordered(work, [(s, stress, chunk_norm) for s in subs], chunksize=1):
            if r is None:
                failed.append(s)
            else:
                rows += r; pd.DataFrame(rows).to_csv(out, index=False)
    for s in list(failed):                                             # one serial retry (e.g. a transient MemoryError)
        _, r = work((s, stress, chunk_norm))
        if r is not None:
            rows += r; failed.remove(s)
    d = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(subs)}
    d = d.sort_values("subject", key=lambda c: c.map(order), kind="stable")
    d.to_csv(out, index=False)
    print(f"{out.name}: {d.subject.nunique()} recordings, {len(d)} rows, {time.time() - t0:.0f} s; failed: {failed}")
    summary(d)


if __name__ == "__main__":
    main(sys.argv[1:])
