"""E4 mechanism tests (ported from the auditor's audit/mechanism_tests.py, review items C21 and C22; same zone traces and
light model as e4_light.py, standard scoring).

T1 (C21): the control 'face_samecolour' (e4_colour_check.py, e4_fix.py) equalises each zone's mean colour per channel,
which equalises BOTH the zone's chromaticity and its brightness. Split it:
  samecolour  zone rescaled per channel to the face's mean colour (chromaticity AND brightness equalised)
  samechroma  zone rescaled to the face's chromaticity, keeping its own luminance (R+G+B)
  samebright  zone rescaled by one scalar to the face's luminance, keeping its own chromaticity
If the mechanism is chromatic mixing, samechroma should remove the damage and samebright should not.
T2 (C22): pulse fusion as in e4_fix.py z-scores each zone pulse AFTER the light is applied, so a zone whose pulse is
dominated by the light artefact is automatically down-weighted. Compare with fixed weights:
  pf_adaptive  z-score of each perturbed zone pulse, pixel-count weighted mean (e4_fix.py's pulse_fusion)
  pf_fixed     each perturbed zone pulse divided by the SD of the same zone's CLEAN pulse (no adaptive down-weighting)
Zone pulses: rppg.methods.RAW[method] then the 0.7-3.5 Hz band-pass (no z-score), polarity of the face-skin POS pulse.
Conditions: +100% light, every 2 s on the camera clock, abrupt, ideal camera, scenarios upper / lower / side; POS,
CHROM, GREEN. Every signal is scored with C.score (camera clock, optimal matcher at 0.15 s, extra beats in the scored
window, exclusions on both sides) and reported as change vs the same signal clean, full beat + HRV metric set.
Output: results/e4_mechanism.csv
Run from studies/followup_hrv:  python e4_mechanism.py
"""
from __future__ import annotations
from multiprocessing import Pool
import numpy as np
import pandas as pd

import common as C
from rppg.methods import pulse, RAW
from rppg.signal import fill_nan, bandpass, zs
from e4_light import load, polarity_to, schedule, mix, GAMMA, SCEN

METHODS = ["pos", "chrom", "green"]
SCENARIOS = ["upper", "lower", "side"]
VARIANTS = ["natural", "samecolour", "samechroma", "samebright", "pf_adaptive", "pf_fixed"]


def raw_pulse(x, fs, m):
    return bandpass(fill_nan(RAW[m](fill_nan(x), fs)), fs)


def work(subject):
    zt, n, face_pos, fs, t, R = load(subject)
    allk = list(zt)
    fmean = np.nanmean(mix(zt, allk), 0)
    zmean = {k: np.nanmean(x, 0) for k, (x, nn) in zt.items()}
    variants = {
        "natural": zt,
        "samecolour": {k: (x / zmean[k] * fmean, nn) for k, (x, nn) in zt.items()},
        "samechroma": {k: (x / zmean[k] * fmean * (zmean[k].sum() / fmean.sum()), nn) for k, (x, nn) in zt.items()},
        "samebright": {k: (x * (fmean.sum() / zmean[k].sum()), nn) for k, (x, nn) in zt.items()},
    }
    npx = {k: float(np.median(nn)) for k, (x, nn) in zt.items()}
    orient_face = polarity_to(face_pos)
    on, _ = schedule(t, 2.0, 0.0)
    rows = []
    for m in METHODS:
        def sc(y):
            return C.score(C.beats_of(subject, y), R)
        clean_raw = {k: orient_face(raw_pulse(zt[k][0], fs, m)) for k in allk}
        sd_clean = {k: np.std(v) for k, v in clean_raw.items()}
        base = {vn: sc(orient_face(pulse(mix(zz, allk), fs, m))) for vn, zz in variants.items()}
        base["pf_adaptive"] = sc(zs(sum(npx[k] * zs(clean_raw[k]) for k in allk)))
        base["pf_fixed"] = sc(zs(sum(npx[k] * clean_raw[k] / sd_clean[k] for k in allk)))
        for scen in SCENARIOS:
            target, col = SCEN[scen]
            hit = [k for k in allk if (k[0] == target or k[1] == target)]
            g = {k: ((1 + on[:, None] * np.array(col)[None, :]) if k in hit else np.ones((n, 3))) ** (1 / GAMMA) for k in allk}
            sigs = {vn: orient_face(pulse(mix(zz, allk, g), fs, m)) for vn, zz in variants.items()}
            pert_raw = {k: orient_face(raw_pulse(zt[k][0] * g[k], fs, m)) for k in allk}
            sigs["pf_adaptive"] = zs(sum(npx[k] * zs(pert_raw[k]) for k in allk))
            sigs["pf_fixed"] = zs(sum(npx[k] * pert_raw[k] / sd_clean[k] for k in allk))
            # how much does adaptive z-scoring down-weight the lit zones? ratio of lit-zone SD perturbed / clean
            infl = float(np.median([np.std(pert_raw[k]) / sd_clean[k] for k in hit]))
            for vn, y in sigs.items():
                s_ = sc(y)
                rows.append(dict(subject=subject, method=m, scenario=scen, variant=vn, lit_sd_inflation=infl,
                                 **{k: s_[k] - base[vn][k] for k in C.DELTA_KEYS}))
    print(subject, "done", flush=True)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    with Pool(C.WORKERS) as p:
        res = p.map(work, C.subjects(), chunksize=1)
    d = pd.DataFrame([r for a in res for r in a])
    d.to_csv(C.RES / "e4_mechanism.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("Median change vs clean (+100% light, every 2 s, abrupt, ideal camera):")
    for k in C.DELTA_KEYS:
        print(f"\n{k}:")
        print(d.pivot_table(index=["method", "scenario"], columns="variant", values=k, aggfunc="median")[VARIANTS].round(2).to_string())
    print("\nmedian SD inflation of lit-zone pulses (perturbed/clean):")
    print(d[d.variant == "natural"].groupby(["method", "scenario"]).lit_sd_inflation.median().round(2).to_string())
