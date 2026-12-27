"""E5 under stress: make the published adaptive methods switch ON PURPOSE by degrading face zones, then measure the
timing and switching costs (same variants as e5_run.py: method / aligned / frozen / smooth, plus the plain full face).

Why: on clean UBFC videos the methods' zone changes are driven by noise in their window-wise quality estimates; the
paper's question is what happens when one zone really gets worse (dim light, sensor noise) and the method moves away.
Degradation = sensor noise only (no brightness or colour change, so E4's brightness-step artefacts do not confound):
independent Gaussian noise of sigma_px (8-bit units) per pixel and channel in the degraded zone, every frame.

ONE SHARED NOISY VIDEO per recording and seed (changed in the port; audit/REVIEW.md 5.8). Before, the g16 grid, the g9
grid and the anatomical ROIs each got their own independent noise draw, which is not one noisy video. Now the noise
is rendered once, on the g16 tiles, and every other trace is built from it:
  g16 tile t   noise mean e_t = sigma / sqrt(n_t) * z_t (z_t standard normal per frame and channel), if t's zone is
               degraded at that frame (the zone of a g16 tile is that of its centre, as before).
  any other region (g9 tile, forehead, cheeks, chin, nose ROI) = a union of parts of g16 tiles. The pixel count of
               its part in tile t is m = f * n_t (f: the g9-g16 rectangle overlap fraction in face coordinates, or the
               tile's pixel share of the ROI from extract_e5's area_share), and the noise SUM of those m pixels is
               drawn exactly given the tile's noise: sigma * (m / sqrt(n_t) z_t + sqrt(m (1 - f)) r), r standard
               normal (the conditional law of a subset sum of i.i.d. pixels given the full sum). The region's noise
               is the sum over its parts divided by sum m. So every trace has the exact noise variance of its pixels
               and the correct correlation with every g16 tile; the one approximation is that pixels are assumed
               spread evenly inside a g16 tile, and two partial parts of the same tile (a g9 part and an ROI part)
               share only the tile-level component.
  full face    rebuilt from the perturbed g16 tiles (pixel-count weighted: exactly the face-skin mean), as before.
The standard-normal draws z, r depend only on (recording, seed): every method, variant, scenario and period of a
recording sees the same noise realisation (common random numbers); only where it is applied changes. SEEDS = 3
repeated draws give the draw-to-draw uncertainty (e5_stress_summary.py).
Methods: the five that can change zone, plus FAST VARIANTS (our construction, not published: the same rules with 2-4 s
windows updated every 1-2 s), to see what a more reactive, real-time version would do.
Scenarios (the degraded zone alternates every P s on the camera clock, P = 1, 2, 5, 10, 20 s: faster than, near, and
slower than the methods' update rates):
  alt     upper zone degraded, then lower zone degraded, alternating; middle zone clean (realistic: e.g. light moving
          between forehead and chin)
  worst   CONSTRUCTED WORST CASE: middle zone always degraded + the upper/lower alternation, forcing switches between the
          forehead and the chin (the zone pair with the largest offset)
Output: results/e5_stress_per_video.csv (one row per subject, scenario, period, seed, method, variant),
        results/e5_stress_dynamics/
Run from studies/followup_hrv:  python e5_stress.py [subjects...]
"""
from __future__ import annotations
import sys
import zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd

import common as C

RES = C.RES
SCENARIOS = ["alt", "worst"]
PERIODS = [1.0, 2.0, 5.0, 10.0, 20.0]
SEEDS = [0, 1, 2]
STRESS_METHODS = ["distanceppg", "kiddle_face", "face2ppg", "kossack", "bobbia",
                  "distanceppg_fast", "kiddle_face_fast", "kossack_fast", "bobbia_fast"]
SIGMA = 8.0
ROI_AREAS = {"forehead": 0, "cheek_left": 1, "cheek_right": 2, "chin": 3}   # rows of g16_area_share; nose = 4


def degraded(t, scenario, period):
    """Boolean (n, 3) for zones upper / middle / lower: degraded at each frame (t: camera-clock times)."""
    phase = ((np.asarray(t) - t[0]) // period % 2) == 0
    d = np.zeros((len(t), 3), bool); d[:, 0] = phase; d[:, 2] = ~phase
    if scenario == "worst":
        d[:, 1] = True
    return d


def _grid_overlap(Ga, Gb):
    """Fraction of each tile of the Ga x Ga grid (rows) covered by each tile of the Gb x Gb grid, both on [-1, 1]^2."""
    ea, eb = np.linspace(-1, 1, Ga + 1), np.linspace(-1, 1, Gb + 1)
    ov = np.clip(np.minimum(ea[1:, None], eb[None, 1:]) - np.maximum(ea[:-1, None], eb[None, :-1]), 0, None)
    f1 = ov / (ea[1:] - ea[:-1])[:, None]                                         # (Ga, Gb) per axis
    return np.einsum("ik,jl->ijkl", f1, f1).reshape(Ga * Ga, Gb * Gb)            # tile index = row * G + col


def _parts_noise(rng, e_sum, n16, on, frac):
    """Noise mean of composite regions made of parts of g16 tiles.
    e_sum (n, 256, 3): standard-normal tile draws z; n16 (n, 256) tile pixel counts; on (n, 256) tile degraded;
    frac (256, R): fraction of each tile's pixels in each region. Returns (noise mean (n, R, 3) in units of sigma)."""
    ti, ri = np.nonzero(frac > 0)
    f = frac[ti, ri]
    nt = n16[:, ti]                                                               # (n, P)
    m = nt * f[None, :]
    r = rng.standard_normal((len(n16), len(ti), 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(nt > 0, m / np.sqrt(np.maximum(nt, 1)), 0.0)
    b = np.sqrt(np.maximum(m * (1 - f[None, :]), 0.0))
    part = (a[..., None] * e_sum[:, ti] + b[..., None] * r) * on[:, ti][..., None]  # noise sums of the parts / sigma
    out = np.zeros((len(n16), frac.shape[1], 3)); msum = np.zeros((len(n16), frac.shape[1]))
    for p in range(len(ti)):                                                      # sum parts per region
        out[:, ri[p]] += part[:, p]; msum[:, ri[p]] += m[:, p]
    return out / np.maximum(msum, 1e-9)[..., None]


def apply(T, Rg, t, pert, subject):
    """Perturbed copies of the tile file T and the region traces Rg (t: camera-clock time of each frame)."""
    seed = int(pert.get("seed", 0)); sig = float(pert["sigma"])
    rng = np.random.default_rng(zlib.crc32(f"{subject}|e5_stress|seed{seed}".encode()))   # same draws for every scenario
    T = dict(T); Rg = dict(Rg)
    n16 = T["g16_n"].astype(float); n = len(n16)
    zv = T["zone_v"]
    zone16 = np.where(T["g16_v"] < zv[0], 0, np.where(T["g16_v"] < zv[2], 1, 2))
    on = degraded(t, pert["scenario"], pert["period"])[:, zone16]                 # (n, 256)
    z = rng.standard_normal((n, 256, 3))                                          # the shared g16 tile draws
    # g16 tiles: exact tile-mean noise
    T["g16_rgb"] = T["g16_rgb"].astype(np.float64) + sig * z * (on / np.sqrt(np.maximum(n16, 1)))[..., None]
    # g9 tiles: parts of g16 tiles (rectangle overlaps in face coordinates)
    T["g9_rgb"] = T["g9_rgb"].astype(np.float64) + sig * _parts_noise(rng, z, n16, on, _grid_overlap(16, 9))
    # anatomical ROIs and the nose: parts of g16 tiles by pixel share
    share = np.asarray(T["g16_area_share"], float)                                # (5 areas, 256)
    roi_noise = sig * _parts_noise(rng, z, n16, on, share.T)                      # (n, 5, 3)
    for key, a in ROI_AREAS.items():
        Rg[key] = Rg[key] + roi_noise[:, a]
    T["nose"] = T["nose"] + roi_noise[:, 4]
    # full face rebuilt from the perturbed g16 tiles (pixel-count weighted: exactly the face-skin mean)
    rgb = T["g16_rgb"]
    Rg["face"] = np.nansum(np.nan_to_num(rgb) * n16[..., None], 1) / np.maximum(n16.sum(1), 1)[:, None]
    return T, Rg


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    import e5_run as E
    subs = [a for a in sys.argv[1:] if not a.startswith("--")] or C.subjects()
    maps = E.snr_maps()
    jobs = []
    for s in subs:
        snr = E.loo_map(maps, s)
        for seed in SEEDS:
            for sc in SCENARIOS:
                for P in PERIODS:
                    jobs.append((s, snr, dict(scenario=sc, period=P, sigma=SIGMA, seed=seed, methods=STRESS_METHODS)))
    with Pool(C.WORKERS) as pool:
        res = pool.map(E.work, jobs, chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    tag = "" if len(subs) > 5 else "_" + "_".join(subs)
    d.to_csv(RES / f"e5_stress_per_video{tag}.csv", index=False)
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    dyn = ["share_upper_mean", "share_middle_mean", "share_lower_mean", "pct_updates_big_shift", "dominant_zone_changes_per_min",
           "tau_jump_med_ms", "tau_jump_p90_ms", "tau_range_ms", "pred_rmssd_inflation_ms"]
    print(d[d.variant == "method"].groupby(["scenario", "period_s", "method"])[dyn].median().round(2).to_string())
