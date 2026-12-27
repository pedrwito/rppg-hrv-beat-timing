"""E5 (H5): do published region-selection / weighting methods switch between face regions, when, how much, how fast,
and what does it cost HRV? (classical methods; the deep-learning attention models are in e5_dl.py)

Per video and method (e5_methods.py), four variants of the same method:
  method    as published
  aligned   every tile first shifted by its zone's lag (exact shift, rppg.signal.shift) so upper / middle / lower pulses
            coincide; same weights -> timing part = method - aligned
  smooth    weights linearly interpolated between update centres (a cross-fade instead of abrupt switches; for
            overlap-add methods the weights are already blended, so smooth = method)
  frozen    the method's own time-averaged weights, constant: same average composition, no switching
            -> switching cost = method - frozen
Plus the plain full-face POS baseline (C.pulse_of). Each fused output follows docs/PIPELINE_STANDARD.md: NaN fill,
0.7-3.5 Hz band-pass, z-score, polarity of the face POS (correlation sign; the face POS itself is oriented by the
standard derivative-skew rule), beats by rppg.beats on the CAMERA clock (C.beats_of), scored by rppg.score (optimal
ordered matching within 0.15 s, extra beats counted in exactly the scored window, stall exclusions on both sides, the
full HRV metric set).
Weight dynamics, from the pulse share of each zone p_z(t) = sum_{k in z} Wf a_k / sum Wf a_k (a_k = tile pulse amplitude):
  updates per minute, median |change in each zone's share| per update, % of updates moving any zone share by > 0.2,
  dominant-zone changes per minute, and the predicted timing tau(t) = sum_z p_z(t) L_z with its jumps at updates and
  its predicted RMSSD inflation (E2 formula on the finger beats). All dynamics are measured inside the scored window
  (camera-clock samples of [t0 + delay, t1 + delay]); rates are per minute of that window. (Before the port, update
  counts covered the whole video but were divided by the window length, and update sample indices were truncated, so
  an update could be read one frame early.)
  Kossack (every variant, including kossack_fast): the union ROI's share is split into zones by its pixel composition.
  (Before the port this was done only for name == "kossack", so kossack_fast's zone shares missed the union's mass.)
Zones: upper (above the brows), middle (brows to upper lip), lower (below the upper lip). Zone lag L_z = narrow-band
xcorr of the zone's mean tile signal against the all-tile mean (+ = later), inside the scored window.
Method schedules run on samples at fs = C.fs(subject); update times are mapped to the camera clock (C.times) wherever
they meet beat times.
Output: results/e5_per_video.csv, results/e5_dynamics/<subject>.npz (per-frame zone shares and tau, for the page)
Run from studies/followup_hrv:  python e5_run.py [subjects...]
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

import common as C
import e5_methods as M
from rppg.signal import fill_nan, bandpass, zs, dominant_hz, narrow, xcorr_lag, shift
from rppg.hrv import hrv, HRV_METRICS

RES = C.RES
TILES = RES / "tiles_e5"
ZONES = C.ZONES
METHODS = ["distanceppg", "kiddle", "kiddle_face", "face2ppg", "kossack", "bobbia", "tile_chrom_fusion"]


# ------------------------------------------------------------------ printing (the standard metric set, grouped)
_BEAT_LABELS = {"missed_pct": "missed %", "extra_pct": "extra %", "ibi_mae_ms": "IBI MAE ms", "ibi_rms_ms": "IBI RMS ms",
                "ibi_p90_ms": "IBI p90 ms", "timing_sd_ms": "timing SD ms"}
_SHORT = {"hr": "HR", "sdnn": "SDNN", "sd2": "SD2", "rmssd": "RMSSD", "pnn50": "pNN50", "pnn20": "pNN20", "sd1": "SD1",
          "sd1_sd2": "SD1/SD2", "hf_ln": "lnHF*"}


def table(df, index, digits=1):
    """Median per group of every beat metric and every HRV bias, in the standard order."""
    cols = [(k, f"[beat] {_BEAT_LABELS[k]}") for k in C.BEAT_KEYS]
    cols += [(f"{k}_bias", f"[{g}] {_SHORT[k]}") for k, _, g in HRV_METRICS]
    cols = [(c, lab) for c, lab in cols if c in df.columns]
    t = df.groupby(index, sort=False)[[c for c, _ in cols]].median()
    t.columns = [lab for _, lab in cols]
    return t.round(digits)


# ------------------------------------------------------------------ leave-one-video-out SNR maps
def snr_maps():
    p = RES / "e5_snr_maps.npz"
    if p.exists():
        z = np.load(p); return {k: z[k] for k in z.files}
    subs = C.subjects()
    with Pool(C.WORKERS) as pool:
        maps = pool.map(_snr_one, subs, chunksize=1)
    out = dict(zip(subs, maps))
    np.savez_compressed(p, **out)
    return out


def _snr_one(s):
    return M.tile_snr_map(np.load(TILES / f"{s}.npz"), C.fs(s))


def loo_map(maps, s):
    return np.nanmean(np.array([maps[o] for o in C.subjects() if o != s and o in maps]), 0)


# ------------------------------------------------------------------ helpers
def post(y, fs, face_pos):
    """Standard post-processing of a fused pulse; polarity from the (oriented) face POS."""
    y = zs(bandpass(fill_nan(y), fs))
    return y if np.corrcoef(y, face_pos)[0, 1] >= 0 else -y


def smooth_weights(Wf, fs, updates):
    """Weights linearly interpolated between the centres of the update segments (schedule in samples at fs)."""
    if len(updates) == 0:
        return Wf
    n = len(Wf); t = np.arange(n) / fs
    edges = np.r_[0.0, updates, n / fs]
    centres = (edges[:-1] + edges[1:]) / 2
    Wc = np.array([Wf[min(n - 1, int(c * fs))] for c in centres])
    return np.column_stack([np.interp(t, centres, Wc[:, k]) for k in range(Wf.shape[1])])


def run_method(name, T, Rg, fs, snr_map, cache=None):
    """cache: per-recording dict (same T, fs) so methods sharing tile signals compute them once."""
    if name == "distanceppg":
        return M.distanceppg(T, fs)
    if name == "kiddle":
        return M.kiddle(T, fs, "middle")
    if name == "kiddle_face":
        return M.kiddle(T, fs, "all")
    if name == "face2ppg":
        return M.face2ppg(T, fs)
    if name == "kossack":
        return M.kossack(Rg, T, fs)
    if name == "bobbia":
        return M.bobbia(T, fs, cache=cache)
    if name == "tile_chrom_fusion":
        return M.tile_chrom_fusion(T, fs, snr_map)
    # FAST VARIANTS (our construction, not published): the same rules with short windows, as a real-time system might use
    if name == "distanceppg_fast":
        return M.distanceppg(T, fs, epoch_s=2.0)
    if name == "kiddle_face_fast":
        return M.kiddle(T, fs, "all", seg_s=2.0)
    if name == "kossack_fast":
        return M.kossack(Rg, T, fs, win_s=4.0, hop_s=1.0)
    if name == "bobbia_fast":
        return M.bobbia(T, fs, win_s=4.0, hop_s=1.0, cache=cache)
    raise ValueError(name)


def zone_shares(out, Sx, Wf, i0, i1, Rg, T):
    """Pulse share of each zone per frame. ROI methods (Kossack, any window): the union ROI is split by its pixel
    composition (forehead -> upper; cheeks and nose -> middle)."""
    zone = np.asarray(out["zone"])
    amp = Sx[i0:i1].std(0)
    eff = Wf * amp[None, :]; tot = np.maximum(np.abs(eff).sum(1), 1e-12)
    share = {zn: np.abs(eff[:, zone == zn]).sum(1) / tot for zn in ZONES}
    if out.get("roi", False):
        cf, cl, cr, cn = (Rg["n_forehead"].astype(float), Rg["n_cheek_left"].astype(float),
                          Rg["n_cheek_right"].astype(float), T["n_nose"].astype(float))
        ct = np.maximum(cf + cl + cr + cn, 1)
        u = np.abs(eff[:, zone == "mixed"]).sum(1) / tot
        share["upper"] = share["upper"] + u * cf / ct
        share["middle"] = share["middle"] + u * (cl + cr + cn) / ct
    return share


# ------------------------------------------------------------------ one recording
def work(args):
    subject, snr_map = args[:2]
    pert = args[2] if len(args) > 2 else None                          # optional perturbation (e5_stress.py)
    try:
        T = dict(np.load(TILES / f"{subject}.npz")); Rg = dict(C.traces(subject))
        R = C.ref(subject); fs, a = C.fs(subject), R["delay"]
        face_pos = C.pulse_of(subject, Rg["face"], "pos")              # clean face: polarity and HR reference only
        n = len(face_pos); tc = C.times(subject, n)                     # camera clock of every frame
        if pert is not None:
            import e5_stress
            T, Rg = e5_stress.apply(T, Rg, tc, pert, subject)
        i0 = int(np.searchsorted(tc, R["t0"] + a)); i1 = int(np.searchsorted(tc, R["t1"] + a, side="right"))
        f0 = dominant_hz(face_pos[i0:i1], fs)
        refb = R["beats"][(R["beats"] >= R["t0"]) & (R["beats"] <= R["t1"])]
        rmssd0 = hrv(refb, R["exclude"])["rmssd"]
        dur_min = (R["t1"] - R["t0"]) / 60
        rows = []; dyn = {}; cache = {}
        fp = C.pulse_of(subject, Rg["face"], "pos"); fp = fp if np.corrcoef(fp, face_pos)[0, 1] >= 0 else -fp
        base = C.score(C.beats_of(subject, fp), R)
        rows.append(dict(subject=subject, method="face_pos", variant="baseline", **{k: base[k] for k in C.DELTA_KEYS}))
        for name in (pert.get("methods", METHODS) if pert is not None else METHODS):
            out = run_method(name, T, Rg, fs, snr_map, cache)
            Sx, Wf, zone, ups = out["S"], out["Wf"], np.asarray(out["zone"]), np.asarray(out["updates"], float)
            K = Sx.shape[1]
            # zone lags (vs the all-tile mean), + = later; Kossack's union ROI ('mixed') gets no lag
            ref_sig = narrow(zs(Sx.mean(1)), fs, f0)
            Lz = {}
            for zn in ZONES:
                m = zone == zn
                Lz[zn] = xcorr_lag(narrow(zs(Sx[:, m].mean(1)), fs, f0)[i0:i1], ref_sig[i0:i1], fs)[0] if m.any() else 0.0
            Lk = np.array([Lz.get(zone[k], 0.0) for k in range(K)])
            S_al = np.column_stack([shift(Sx[:, k], Lk[k], fs) for k in range(K)])
            variants = {"method": (Wf, Sx), "aligned": (Wf, S_al), "frozen": (np.tile(Wf.mean(0), (n, 1)), Sx)}
            variants["smooth"] = (smooth_weights(Wf, fs, ups) if out["kind"] == "hard" else Wf, Sx)
            # weight dynamics: zone pulse shares, inside the scored window
            share = zone_shares(out, Sx, Wf, i0, i1, Rg, T)
            tau = sum(share[zn] * Lz[zn] for zn in ZONES)                 # s
            upd_all = np.clip(np.round(ups * fs).astype(int), 1, n - 1)  # update sample indices (schedule at fs)
            ups_t = tc[upd_all]                                           # the same updates on the camera clock
            upd_idx = upd_all[(upd_all >= i0) & (upd_all < i1)]
            dom = np.argmax(np.column_stack([share[zn] for zn in ZONES]), 1)
            if len(upd_idx):
                d_share = {zn: np.abs(share[zn][upd_idx] - share[zn][upd_idx - 1]) for zn in ZONES}
                # for overlap-add methods "updates" are window centres: measure change across one hop
                if out["kind"] == "ola" and len(upd_all) > 1:
                    hop = int(np.median(np.diff(upd_all)))
                    j = np.clip(upd_idx + hop // 2, 0, n - 1); i_ = np.clip(upd_idx - hop // 2, 0, n - 1)
                    d_share = {zn: np.abs(share[zn][j] - share[zn][i_]) for zn in ZONES}
                big = np.max(np.column_stack([d_share[zn] for zn in ZONES]), 1) > 0.2
                dom_changes = int(np.sum(dom[upd_idx] != dom[upd_idx - 1])) if out["kind"] == "hard" else int(np.sum(np.diff(dom[i0:i1]) != 0))
                dtau = np.abs(tau[np.clip(upd_idx + 1, 0, n - 1)] - tau[upd_idx - 1]) if out["kind"] == "hard" else \
                    (np.abs(np.diff(tau[upd_idx])) if len(upd_idx) > 1 else np.array([0.0]))
            else:
                d_share = {zn: np.array([0.0]) for zn in ZONES}; big = np.array([False]); dom_changes = 0; dtau = np.array([0.0])
            tb = np.interp(refb + a, tc, tau)
            pred = np.sqrt(rmssd0 ** 2 + np.mean((1000 * np.diff(np.diff(tb))) ** 2)) - rmssd0 if len(tb) > 3 else np.nan
            dyn[name] = dict(share=np.column_stack([share[zn] for zn in ZONES]).astype(np.float32), tau=tau.astype(np.float32),
                             updates=ups_t)
            common = dict(subject=subject, method=name, n_units=K, updates_per_min=len(upd_idx) / max(dur_min, 1e-6),
                          lag_upper_ms=1000 * Lz["upper"], lag_middle_ms=1000 * Lz["middle"], lag_lower_ms=1000 * Lz["lower"],
                          share_upper_mean=float(share["upper"][i0:i1].mean()), share_middle_mean=float(share["middle"][i0:i1].mean()),
                          share_lower_mean=float(share["lower"][i0:i1].mean()),
                          dshare_upper_med=float(np.median(d_share["upper"])), dshare_middle_med=float(np.median(d_share["middle"])),
                          dshare_lower_med=float(np.median(d_share["lower"])), pct_updates_big_shift=100 * float(np.mean(big)),
                          dominant_zone_changes_per_min=dom_changes / max(dur_min, 1e-6),
                          tau_jump_med_ms=1000 * float(np.median(dtau)), tau_jump_p90_ms=1000 * float(np.percentile(dtau, 90)),
                          tau_range_ms=1000 * float(np.ptp(tau[i0:i1])), pred_rmssd_inflation_ms=float(pred))
            for var, (W_, S_) in variants.items():
                y = post((W_ * S_).sum(1), fs, face_pos)
                sc = C.score(C.beats_of(subject, y), R, with_offsets=True)
                off = 1000 * sc["offsets"]; rb = sc["ref_beats"] + a          # reference beats on the camera clock
                d = np.abs(np.diff(off))
                straddle = np.array([np.any((ups_t > rb[i]) & (ups_t < rb[i + 1])) for i in range(len(rb) - 1)]) \
                    if len(ups_t) else np.zeros(max(len(rb) - 1, 0), bool)
                okd = np.isfinite(d)
                jump = float(np.nanmean(d[okd & straddle]) - np.nanmean(d[okd & ~straddle])) if (okd & straddle).sum() > 3 else np.nan
                rows.append(dict(common, variant=var, jump_at_update_ms=jump, **{k: sc[k] for k in C.DELTA_KEYS}))
        tag = "" if pert is None else f"__{pert['scenario']}_{pert['period']:g}s_seed{pert.get('seed', 0)}"
        ddir = RES / ("e5_dynamics" if pert is None else "e5_stress_dynamics"); ddir.mkdir(exist_ok=True)
        if pert is not None:
            for r in rows:
                r.update(scenario=pert["scenario"], period_s=pert["period"], sigma_px=pert["sigma"], seed=pert.get("seed", 0))
        np.savez_compressed(ddir / f"{subject}{tag}.npz",
                            **{f"{m}__{k}": v for m, dd in dyn.items() for k, v in dd.items()})
        print(subject, tag, "done", flush=True)
        return rows
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        print(subject, "FAILED", repr(e), flush=True)
        return []


def main(subs):
    maps = snr_maps()
    args = [(s, loo_map(maps, s)) for s in subs]
    with Pool(C.WORKERS) as pool:
        res = pool.map(work, args, chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    tag = "" if len(subs) > 5 else "_" + "_".join(subs)
    d.to_csv(RES / f"e5_per_video{tag}.csv", index=False)
    return d


DYNCOLS = ["updates_per_min", "share_upper_mean", "share_middle_mean", "share_lower_mean", "dshare_upper_med",
           "dshare_middle_med", "dshare_lower_med", "pct_updates_big_shift", "dominant_zone_changes_per_min",
           "tau_jump_med_ms", "tau_jump_p90_ms", "tau_range_ms", "pred_rmssd_inflation_ms", "lag_upper_ms",
           "lag_middle_ms", "lag_lower_ms"]

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    subs = [a for a in sys.argv[1:] if not a.startswith("--")] or C.subjects()
    d = main(subs)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print(table(d, ["method", "variant"]).to_string())
    print(d[d.variant == "method"].groupby("method")[DYNCOLS].median().round(2).to_string())
