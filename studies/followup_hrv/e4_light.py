"""E4 (H4): is the full face vulnerable when light changes its region composition? Full face vs single regions, under
realistic synthetic lighting perturbations, for GREEN, CHROM, POS and ICA.

Light model. Camera gamma 2.2, no clipping (8-bit values are NOT capped at 255; D29 in docs/followup_paper/
decision_log.md records that +100% would clip a large share of real pixels, and plans a no-saturation per-video gain
with saturation / auto-exposure as separate conditions: future work, not implemented here): a light gain g on a zone
multiplies every encoded pixel of the zone by g^(1/2.2), so a zone's mean RGB scales exactly the same way and
perturbations can be applied to zone traces without re-rendering video. Colour lights use one gain per channel.
Zones: face skin split into upper (above the brows) / middle (brows to upper lip) / lower (below the upper lip), each
into left / right (u < 0 / u >= 0): six zone traces from the g16 tiles (pixel-count weighted), which add up exactly to
the face-skin trace.
Scenarios (gain alternates between 1 and 1 + A every P s; abrupt or 1 s fade). The on/off schedule and the fade are laid
out in seconds on the CAMERA clock (C.times), not on frame index / fps:
  uniform      all zones                         brightness change, NO composition change (control)
  upper        upper zones only                  composition shifts toward the forehead
  lower        lower zones only                  composition shifts toward the chin
  side         left zones only                   composition shifts left/right: little timing difference (control)
  warm_upper   upper zones, warm lamp            R 1+A, G 1+0.6A, B 1+0.3A: brightness AND colour change
A = 0.5, 1.0; P = 1, 2, 5 s.
Cameras: ideal (fixed exposure) and auto-exposure (a global gain that brings the mean face brightness back to its
unperturbed level with a 0.5 s time constant on the camera clock; it acts on all zones, so it adds a common brightness
transient).
Signals: face (all six zones), face_aligned (each zone shifted by its lag before mixing, rppg.signal.shift at the camera
rate: removes the timing part of the composition change), and single regions forehead (upper zones), cheeks+nose
(middle), chin (lower) under the same light. Pulse: rppg.methods.pulse (0.7-3.5 Hz), polarity of the face-skin POS
pulse; beats by the standard detector mapped through the camera clock (C.beats_of).
Every signal is scored against the finger (C.score: optimal matcher, 0.15 s tolerance, extra beats counted in the scored
window, exclusions on both sides; full beat + HRV metric set) and compared with the same signal unperturbed:
  change = perturbed - unperturbed (paired, per video)
  timing part of the full-face damage = change(face) - change(face_aligned)
Composition actually produced: pulse share of the upper zones in the face signal, light on vs off.
Output: results/e4_per_video.csv
Run from studies/followup_hrv:  python e4_light.py [subjects...]
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

import common as C
from rppg.methods import pulse
from rppg.signal import fill_nan, bandpass, zs, narrow, dominant_hz, xcorr_lag, shift

TILES = C.RES / "tiles_e5"
METHODS = C.RGB_METHODS
SCEN = {"uniform": ("all", (1, 1, 1)), "upper": ("upper", (1, 1, 1)), "lower": ("lower", (1, 1, 1)),
        "side": ("left", (1, 1, 1)), "warm_upper": ("upper", (1.0, 0.6, 0.3))}
AMPS = [0.5, 1.0]
PERIODS = [1.0, 2.0, 5.0]
CAMS = ["ideal", "auto_exposure"]
GAMMA = 2.2


# ------------------------------------------------------------------ study helpers shared by the E4 scripts
def schedule(t, period, xfade):
    """Light schedule on the camera clock t (s). Returns (on, hi): hi is True during [2kP, (2k+1)P) after the first
    frame; on is hi as 0/1, or for xfade > 0 its centred moving average over xfade seconds (a linear ramp of xfade s at
    each switch; the wave is held at its first / last value beyond the recording)."""
    t = np.asarray(t, float) - float(t[0])
    hi = ((t // period) % 2) == 0
    if xfade <= 0:
        return hi.astype(float), hi

    def integral(x):                                     # integral of the periodic on-indicator from 0 to x
        return np.floor(x / (2 * period)) * period + np.minimum(np.mod(x, 2 * period), period)
    T, h = t[-1], xfade / 2
    a, b = t - h, t + h
    w = (integral(np.clip(b, 0, T)) - integral(np.clip(a, 0, T))
         + np.clip(-a, 0, None) * hi[0] + np.clip(b - T, 0, None) * hi[-1])
    return w / xfade, hi


def window_idx(t, R):
    """Sample range of the scored window [t0, t1] (reference time) on the camera clock (rPPG time = reference + delay)."""
    return int(np.searchsorted(t, R["t0"] + R["delay"])), int(np.searchsorted(t, R["t1"] + R["delay"], "right"))


def load(subject):
    """Zone traces, face-skin POS pulse (polarity reference), sample rate, camera clock and reference record."""
    T = np.load(TILES / f"{subject}.npz"); Rg = C.traces(subject)
    zt = zone_traces(T); n = len(next(iter(zt.values()))[0])
    face_pos = C.pulse_of(subject, Rg["face"][:n], "pos")
    return zt, n, face_pos, C.fs(subject), C.times(subject, n), C.ref(subject)


def polarity_to(ref_sig):
    """Flip a pulse to the polarity of ref_sig (the face-skin POS pulse)."""
    return lambda y: y if np.corrcoef(y, ref_sig)[0, 1] >= 0 else -y


def zone_traces(T):
    rgb, n = T["g16_rgb"].astype(float), T["g16_n"].astype(float)
    u, v, zv = T["g16_u"], T["g16_v"], T["zone_v"]
    vz = np.where(v < zv[0], "upper", np.where(v < zv[2], "middle", "lower"))
    side = np.where(u < 0, "left", "right")
    out = {}
    for a in ["upper", "middle", "lower"]:
        for s in ["left", "right"]:
            m = (vz == a) & (side == s)
            nn = n[:, m]; tot = nn.sum(1)
            out[(a, s)] = (np.nansum(np.nan_to_num(rgb[:, m]) * nn[..., None], 1) / np.maximum(tot, 1)[:, None], tot)
    return out


def mix(zt, keys, gains=None, shifts=None, fs=None):
    num = 0; den = 0
    for k in keys:
        x, nn = zt[k]
        if shifts is not None and shifts.get(k[0], 0) != 0:
            x = shift(x, shifts[k[0]], fs)
        g = gains[k] if gains is not None else 1.0
        num = num + nn[:, None] * x * g; den = den + nn
    return num / np.maximum(den, 1)[:, None]


def auto_exposure(zt, gains_lin, t, tau=0.5):
    """Global linear gain that returns the mean linear face brightness to its unperturbed level (first-order lag with
    time constant tau seconds, stepped on the camera clock t)."""
    base = 0; pert = 0
    for k, (x, nn) in zt.items():
        lum = (x.mean(1) / 255.0) ** GAMMA
        base = base + nn * lum; pert = pert + nn * lum * gains_lin[k].mean(1)
    target = base / np.maximum(pert, 1e-12)                     # gain that would undo the change instantly
    a = 1 - np.exp(-np.diff(t) / tau); g = np.empty_like(target); g[0] = 1.0
    for i in range(1, len(target)):
        g[i] = g[i - 1] + a[i - 1] * (target[i] - g[i - 1])
    return g


from report import GROUP_ORDER, BEAT_LABELS, SHORT, LEGEND, table  # noqa: E402




# ------------------------------------------------------------------ experiment
def work(subject):
    try:
        zt, n, face_pos, fs, t, R = load(subject)
        i0, i1 = window_idx(t, R)
        f0 = dominant_hz(face_pos[i0:i1], fs)
        allk = list(zt)
        regions = {"face": allk, "forehead": [k for k in allk if k[0] == "upper"], "cheeks_nose": [k for k in allk if k[0] == "middle"],
                   "chin": [k for k in allk if k[0] == "lower"]}
        orient_face = polarity_to(face_pos)
        rows = []
        for m in METHODS:
            def sig(x):
                return orient_face(pulse(x, fs, m))

            def sc(x):
                return C.score(C.beats_of(subject, sig(x)), R)
            face0 = mix(zt, allk)
            ref_n = narrow(zs(sig(face0)), fs, f0)
            lags = {z: xcorr_lag(narrow(zs(sig(mix(zt, [k for k in allk if k[0] == z]))), fs, f0)[i0:i1], ref_n[i0:i1], fs)[0]
                    for z in ["upper", "middle", "lower"]}
            amp = {k: np.std(bandpass(zt[k][0][:, 1], fs)[i0:i1]) / max(np.mean(zt[k][0][i0:i1, 1]), 1e-9) for k in allk}
            base_sc = {rname: sc(mix(zt, keys)) for rname, keys in regions.items()}
            base_sc["face_aligned"] = sc(mix(zt, allk, shifts=lags, fs=fs))
            for sname, (target, col) in SCEN.items():
                hit = [k for k in allk if (target == "all" or k[0] == target or k[1] == target)]
                for A in AMPS:
                    for P in PERIODS:
                        for xf in (0.0, 1.0):
                            on, hi = schedule(t, P, xf)                 # 1 while the light is on
                            for cam in CAMS:
                                g_lin = {k: (1 + A * on[:, None] * np.array(col)[None, :]) if k in hit else np.ones((n, 3)) for k in allk}
                                if cam == "auto_exposure":
                                    ge = auto_exposure(zt, g_lin, t)
                                    g_lin = {k: g_lin[k] * ge[:, None] for k in allk}
                                g_enc = {k: g_lin[k] ** (1 / GAMMA) for k in allk}
                                # pulse share of the upper zones in the face, light on vs off (ideal composition)
                                wz = {k: zt[k][1] * g_enc[k][:, 1] * np.mean(zt[k][0][i0:i1, 1]) * amp[k] for k in allk}
                                tot = sum(wz.values())
                                up = sum(wz[k] for k in allk if k[0] == "upper") / np.maximum(tot, 1e-12)
                                d_up = float(np.mean(up[i0:i1][hi[i0:i1]]) - np.mean(up[i0:i1][~hi[i0:i1]]))
                                common = dict(subject=subject, method=m, scenario=sname, A=A, period_s=P, xfade_s=xf, camera=cam,
                                              d_upper_pulse_share=d_up, lag_upper_ms=1000 * lags["upper"], lag_lower_ms=1000 * lags["lower"])
                                sigs = {rname: mix(zt, keys, g_enc) for rname, keys in regions.items()}
                                sigs["face_aligned"] = mix(zt, allk, g_enc, shifts=lags, fs=fs)
                                for rname, x in sigs.items():
                                    s_ = sc(x)
                                    rows.append(dict(common, signal=rname, **{k: s_[k] - base_sc[rname][k] for k in C.DELTA_KEYS},
                                                     **{f"base_{k}": base_sc[rname][k] for k in ("rmssd_bias", "ibi_rms_ms")}))
        print(subject, "done", flush=True)
        return rows
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print(subject, "FAILED", repr(e), flush=True)
        return []


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    subs = [a for a in sys.argv[1:] if not a.startswith("--")] or C.subjects()
    with Pool(C.WORKERS) as pool:
        res = pool.map(work, subs, chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    tag = "" if len(subs) > 5 else "_" + "_".join(subs)
    d.to_csv(C.RES / f"e4_per_video{tag}.csv", index=False)
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    q = d[(d.A == 1.0) & (d.period_s == 2.0) & (d.xfade_s == 0.0) & (d.method == "pos")]
    print("POS, A = +100%, every 2 s, abrupt: change vs unperturbed (median over videos)")
    print(table(q, ["camera", "scenario", "signal"]).to_string())
    print("\nComposition produced (change in the upper zones' pulse share, light on - off), POS, ideal camera:")
    print(d[(d.method == "pos") & (d.camera == "ideal") & (d.signal == "face")].groupby(["scenario", "A"]).d_upper_pulse_share.median().round(3).to_string())
