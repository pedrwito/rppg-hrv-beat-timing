"""Standard result tables for the follow-up study: the full metric set in the standard order and labels."""
from __future__ import annotations
import common as C

GROUP_ORDER = ["beat accuracy", "level", "overall", "beat-to-beat", "ratio", "frequency"]
BEAT_LABELS = {"missed_pct": "missed %", "extra_pct": "extra %", "ibi_mae_ms": "IBI MAE ms", "ibi_rms_ms": "IBI RMS ms",
               "ibi_p90_ms": "IBI p90 ms", "timing_sd_ms": "timing SD ms"}
SHORT = {"hr": "HR", "sdnn": "SDNN", "sd2": "SD2", "rmssd": "RMSSD", "pnn50": "pNN50", "pnn20": "pNN20", "sd1": "SD1",
         "sd1_sd2": "SD1/SD2", "hf_ln": "lnHF*"}
LEGEND = ("Groups: [level] mean HR; [overall] SDNN, SD2 = all/slow variability; [beat-to-beat] RMSSD, pNN50, pNN20, SD1 = "
          "successive-difference metrics; [ratio] SD1/SD2; [frequency] lnHF* = exploratory (~1 min windows).")


def table(df, index, prefix="", suffix="_bias", beat=True, agg="median", digits=1):
    """The standard metric set (beat metrics, then every HRV metric by group), aggregated over videos per group of
    `index`. Columns that are missing from df are skipped."""
    cols = [(prefix + k, f"[beat] {BEAT_LABELS[k]}") for k in C.BEAT_KEYS] if beat else []
    for g in GROUP_ORDER[1:]:
        cols += [(prefix + k + suffix, f"[{g}] {SHORT[k]}") for k, _, gg in C.HRV_METRICS if gg == g]
    cols = [(c, lab) for c, lab in cols if c in df.columns]
    t = df.groupby(index, sort=False)[[c for c, _ in cols]].agg(agg)
    t.columns = [lab for _, lab in cols]
    return t.round(digits)
