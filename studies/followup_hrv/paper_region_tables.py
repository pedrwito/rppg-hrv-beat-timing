"""Numbers of the paper's Results on the facial regions, collected from the outputs of E1-E5 (17 Nov 2026).

Runs no experiment: it reads the per-recording outputs of the region experiments and writes the values quoted in
Results section "Effect of the facial regions", with the paper's statistics.

    results/e1_summary.csv ......... delay between regions (E1, run of 17 Oct 2026)
    results/e2_summary.csv ......... simulated delay on finger and face beats (E2, run of 26 Oct 2026, MSPTDfast)
    results/e3_per_video.csv ....... switching between forehead and cheeks, POS, complete switch (E3, 17 Oct 2026)
    results/e4_mechanism.csv, e4_summary.csv, e4_timing.csv ... uneven lighting, POS (E4, 17 Oct 2026)
    results/e5_per_video.csv, e5_dl_per_video.csv ............. published methods and deep models (E5, 1 Nov 2026)
        |
        v  per recording: paired change (or bias against the finger); then median over recordings with a 95 %
        v  bootstrap interval over recordings (2000 resamples, seed 0), as in the paper's Statistical analysis
        v
    results/paper_regions/{delay,simulated_delay,weights_model,switching,lighting,published_methods}.csv, report.log
    simulated_delay.csv and weights_model.csv also hold the values given by the model of Methods (Eqs. 1 and 2)

  Definitions (as in each experiment's own script):
    switching, effect of the delay  = (mixed - constant) - (aligned mixed - aligned constant)
    switching, effect of the switch = aligned mixed - aligned constant
    lighting                        = perturbed - unperturbed; delay part = face - face with zones aligned
    published methods               = as published - regions aligned;  as published - weights kept constant
  DESIGN CHOICES: which conditions are quoted (POS; forehead-cheeks; complete switch; light +100 % every 2 s on the
    lower zones); the bootstrap for these tables; "kiddle" (30 tiles) as the Kiddle method.
  REPRODUCE (repository root):  python studies/followup_hrv/paper_region_tables.py
  LIMITS: E1, E3 and E4 were run with the study's previous beat detector, E2 and E5 with MSPTDfast;
    the E2 table has medians only (its per-recording changes are not stored).
"""
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "paper_regions"
K = ["hr", "sdnn", "sd2", "rmssd", "pnn50", "pnn20", "sd1", "sd1_sd2"]
RNG = np.random.default_rng(0)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def ci(v, n=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = np.median(v[RNG.integers(0, len(v), (n, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)


def row(v):
    m, lo, hi, n = ci(v); return dict(median=m, lo=lo, hi=hi, n=n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    # ---- delay between regions
    e1 = pd.read_csv(RES / "e1_summary.csv"); e1 = e1[(e1.variant == "all") & (e1.method == "pos")]
    d = e1[["pair", "n_videos", "beat_median_ms", "beat_ci", "pct_A_later", "abs_median_ms", "abs_ci", "p_vs_ctrl", "xcorr_median_ms"]]
    d.to_csv(OUT / "delay.csv", index=False); say("=== delay between regions (POS; + = first region later)"); say(d.round(1).to_string(index=False))
    # ---- simulated delay
    e2 = pd.read_csv(RES / "e2_summary.csv"); e2 = e2[(e2.amplitude == "L") & (e2.transition_beats == 1) & e2.pattern.str.startswith("every")]
    d = e2[["pattern", "A_ms_median", "n"] + [f"ref_{k}_change" for k in K] + [f"rppg_{k}_change" for k in K]].copy()
    # model (Methods, Eq. 2): RMSSD_obs^2 = RMSSD^2 + 2 A^2 / n for one change every n >= 2 beats, + 4 A^2 for n = 1
    pv2 = pd.read_csv(RES / "e2_per_video.csv"); pv2 = pv2[(pv2.amplitude == "L") & (pv2.transition_beats == 1)]
    pf, pr = [], []
    for pat in d.pattern:
        n = int(pat.replace("every", "")); g = pv2[pv2.pattern == pat].groupby("subject").first(); k = 4.0 if n == 1 else 2.0 / n
        f0 = g.rmssd_ref0; r0 = g.rmssd_ref0 + g.rppg_rmssd_bias0
        pf.append(float((np.sqrt(f0 ** 2 + k * g.A_ms ** 2) - f0).median())); pr.append(float((np.sqrt(r0 ** 2 + k * g.A_ms ** 2) - r0).median()))
    d["ref_rmssd_model"] = pf; d["rppg_rmssd_model"] = pr
    d.to_csv(OUT / "simulated_delay.csv", index=False); say("\n=== simulated delay (median change; ref = finger beats, rppg = face beats)"); say(d.round(2).to_string(index=False))
    # ---- switching between regions
    pv = pd.read_csv(RES / "e3_per_video.csv"); p = pv[(pv.method == "pos") & (pv.pair == "forehead-cheeks") & (pv.dw == 1.0)]

    def arm(per, xf, a, k):
        return p[(p.period_s == per) & (p.xfade_s == xf) & (p.arm == a)].set_index("subject")[f"d_{k}"]
    rows = []
    for per in (1.0, 2.0, 5.0, 10.0):
        for xf in (0.0, 1.0):
            for k in [f"{x}_bias" for x in K] + ["ibi_rms_ms", "missed_pct", "extra_pct"]:
                sw = arm(per, xf, "aligned", k) - arm(per, xf, "aligned_static", k)
                dl = arm(per, xf, "mix", k) - sw
                rows.append(dict(period_s=per, transition_s=xf, metric=k.replace("_bias", ""), effect="switch", **row(sw)))
                rows.append(dict(period_s=per, transition_s=xf, metric=k.replace("_bias", ""), effect="delay", **row(dl)))
    d = pd.DataFrame(rows); d.to_csv(OUT / "switching.csv", index=False)
    # model (Methods, Eq. 1): shift of the mixed pulse between the two states = (p_hi - p_lo) x delay
    pm = pv[(pv.method == "pos") & (pv.pair == "forehead-cheeks") & (pv.xfade_s == 0)]; wrows = []
    for dw in (0.2, 0.5, 1.0):
        for per in (5.0, 10.0):
            g = pm[(pm.dw == dw) & (pm.period_s == per) & (pm.arm == "mix")]; ga = pm[(pm.dw == dw) & (pm.period_s == per) & (pm.arm == "aligned")]
            wrows.append(dict(weight_change=dw, period_s=per, predicted_ms=g.pred_effect_ms.median(), aligned_ms=ga.effect_ms.median(), **{"measured_" + k_: v_ for k_, v_ in row(g.effect_ms).items()}))
    wm = pd.DataFrame(wrows); wm.to_csv(OUT / "weights_model.csv", index=False)
    say("\n=== weights model: shift of the mixed pulse between the two weight states (ms), predicted (p_hi - p_lo) x delay against measured")
    say(wm.round(2).to_string(index=False))
    # Eq. 2 for one complete, abrupt switch per second on the face pulse (n = beats per second)
    u = pd.read_csv(RES / "e0i" / "ubfc_per_recording.csv"); u = u[(u.method == "standard") & (u.fiducial == "peak")].set_index("subject")
    g = pv2[pv2.pattern == "every1"].groupby("subject").first(); nb = (u.finger_std_hr.reindex(g.index) / 60.0).clip(lower=1.0); r0 = g.rmssd_ref0 + g.rppg_rmssd_bias0
    say("\nEq. 2 for one abrupt complete switch per second, face pulse: predicted change in RMSSD, median %.1f ms (beats per switch, median %.2f)" % (
        float((np.sqrt(r0 ** 2 + 2 * g.A_ms ** 2 / nb) - r0).median()), float(nb.median())))
    say("\n=== switching forehead / cheeks, complete switch (median [95 % CI] of the paired change)")
    say(d[d.metric.isin(["rmssd", "ibi_rms_ms"])].round(2).to_string(index=False))
    say(d[(d.period_s == 1) & (d.transition_s == 0)].round(2).to_string(index=False))
    # ---- lighting
    m = pd.read_csv(RES / "e4_mechanism.csv"); m = m[m.method == "pos"]; rows = []
    for sc in ("lower", "upper", "side"):
        for v in ("natural", "samechroma", "samebright", "samecolour"):
            g = m[(m.scenario == sc) & (m.variant == v)]
            for k in [f"{x}_bias" for x in K] + ["ibi_rms_ms"]:
                rows.append(dict(light=sc, condition=v, metric=k.replace("_bias", ""), **row(g[k])))
    d = pd.DataFrame(rows); d.to_csv(OUT / "lighting.csv", index=False)
    say("\n=== lighting, +100 % every 2 s, abrupt (median [95 % CI] of the change against the unperturbed signal)")
    say(d[d.metric == "rmssd"].round(2).to_string(index=False)); say(d[(d.light == "lower") & (d.condition == "natural")].round(2).to_string(index=False))
    s4 = pd.read_csv(RES / "e4_summary.csv"); t4 = pd.read_csv(RES / "e4_timing.csv")
    q = s4[(s4.method == "pos") & (s4.camera == "ideal") & (s4.scenario == "lower") & (s4.A == 1.0) & (s4.signal == "face")]
    say("lower light, face, RMSSD change by period and transition:"); say(q[["period_s", "xfade_s", "rmssd_bias", "ibi_rms_ms"]].round(2).to_string(index=False))
    q = t4[(t4.method == "pos") & (t4.camera == "ideal") & (t4.scenario == "lower") & (t4.A == 1.0)]
    say("delay part (face - face aligned):"); say(q[["period_s", "xfade_s", "rmssd_bias", "p_rmssd_bias"]].round(2).to_string(index=False))
    # ---- published methods
    e5 = pd.read_csv(RES / "e5_per_video.csv", low_memory=False); dl = pd.read_csv(RES / "e5_dl_per_video.csv", low_memory=False); rows = []
    base = e5[e5.method == "face_pos"].set_index("subject")
    for k in ("rmssd_bias", "ibi_rms_ms"):
        rows.append(dict(method="face_pos", quantity=k, **row(base[k])))
    for src, names, al, fr in ((e5, ["distanceppg", "bobbia", "kossack", "kiddle", "face2ppg"], "aligned", "frozen"), (dl, ["tscan", "deepphys", "efficientphys"], "aligned_video", "frozen_attn")):
        for mth in names:
            g = {v: src[(src.method == mth) & (src.variant == v)].set_index("subject") for v in ("method", al, fr)}
            for k in ("rmssd_bias", "ibi_rms_ms", "missed_pct", "extra_pct"):
                rows.append(dict(method=mth, quantity=k, **row(g["method"][k])))
            for k in [f"{x}_bias" for x in K]:
                rows.append(dict(method=mth, quantity="delay_" + k.replace("_bias", ""), **row((g["method"][k] - g[al][k]).dropna())))
                rows.append(dict(method=mth, quantity="weights_" + k.replace("_bias", ""), **row((g["method"][k] - g[fr][k]).dropna())))
    d = pd.DataFrame(rows); d.to_csv(OUT / "published_methods.csv", index=False)
    say("\n=== published methods (median [95 % CI]; delay = as published - aligned; weights = as published - constant weights)")
    say(d[d.quantity.isin(["rmssd_bias", "ibi_rms_ms", "missed_pct", "extra_pct", "delay_rmssd", "weights_rmssd"])].round(2).to_string(index=False))
    say("largest |delay part| over all indices and methods (median):", round(float(d[d.quantity.str.startswith("delay_")]["median"].abs().max()), 2),
        "| in ms indices only:", round(float(d[d.quantity.isin(["delay_sdnn", "delay_sd2", "delay_rmssd", "delay_sd1"])]["median"].abs().max()), 2))
    (OUT / "report.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
