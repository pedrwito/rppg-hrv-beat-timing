"""LaTeX tables and key numbers of the paper's Results on the clinical datasets (cost, ectopic beats, AF, added noise).

Runs no experiment: it reads the summary tables of the paper run (results/e0i/tables/*.csv, e0i_paper_tables.py, D64-D65)
and writes the table bodies used in Results sections 3.3-3.6, so that no number is copied by hand.

    results/e0i/tables/cost_vs_ecg.csv ..... change of every index against the standard pulse, per group and method
    results/e0i/tables/ectopic.csv ......... isolated ectopic beats: found, prematurity kept
    results/e0i/tables/af_indices.csv ...... AF indices: share kept, correlation with the truth, AUC
    results/e0i/tables/detection.csv ....... missed and added beats
        |  scoring = confirmed intervals, fiducial = peak; noise levels: clean | UBFC median | UBFC noisiest third
        v
    results/paper_clinical/{cost,ectopic,af}.tex, report.log

  DESIGN CHOICES: which columns each table has; values without confidence intervals in the tables (the intervals of
    the main quantities are in the figures and in the text).
  REPRODUCE (repository root):  python studies/followup_hrv/paper_clinical_tables.py
"""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
TAB = RES / "e0i" / "tables"
OUT = RES / "paper_clinical"
K = ["hr", "sdnn", "rmssd", "pnn50", "pnn20", "sd1", "sd2", "sd1_sd2"]
M = [("standard", "Standard"), ("fixed_1.5", r"Fixed band, $\pm$1.5\,Hz"), ("fixed_1.0", r"Fixed band, $\pm$1.0\,Hz"), ("fixed_0.75", r"Fixed band, $\pm$0.75\,Hz"),
     ("fixed_0.5", r"Fixed band, $\pm$0.5\,Hz"), ("fixed_0.3", r"Fixed band, $\pm$0.3\,Hz"), ("smooth_med3", "Smoothing, median of 3"),
     ("smooth_ma5", "Smoothing, mean of 5"), ("gudi", "Gudi et al."), ("hrvcam", "HRVCam filter"), ("hrvcam_desa", "HRVCam with DESA"), ("he_19", "He et al."), ("naito_hr", "Naito et al.")]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def num(v, d=1):
    if pd.isna(v):
        return ""
    s = f"{v:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s if not s.startswith("-") else f"$-{s[1:]}$"


def cost():
    c = pd.read_csv(TAB / "cost_vs_ecg.csv"); c = c[(c.fiducial == "peak") & c.level.isin(["clean", "-"])]
    rows = []
    for grp, title in (("VitalDB sinus (NN)", "VitalDB, sinus rhythm"), ("MIMIC non-AF", "MIMIC PERform AF, patients not in AF")):
        g = c[(c.group == grp) & (c.scoring == "confirmed")]
        s = g[g.method == "standard"].set_index("metric")
        rows.append(r"\multicolumn{9}{@{}l}{\emph{" + title + f" ({int(s.loc['rmssd'].n_patients)} patients)" + r"}} \\")
        rows.append(r"\emph{ECG} & " + " & ".join(r"\emph{" + num(s.loc[k].true_median, 2 if k == "sd1_sd2" else 1) + "}" for k in K) + r" \\")
        rows.append("Standard, error & " + " & ".join(num(s.loc[k].err_vs_ecg, 2 if k == "sd1_sd2" else 1) for k in K) + r" \\")
        rows.append(r"\addlinespace")
        for m, name in M[1:]:
            z = g[g.method == m].set_index("metric")
            rows.append(f"{name} & " + " & ".join(num(z.loc[k].change_vs_standard, 2 if k == "sd1_sd2" else 1) for k in K) + r" \\")
        rows.append(r"\midrule")
        say(f"\n{grp}: confirmed; RMSSD true {s.loc['rmssd'].true_median:.2f}, standard err {s.loc['rmssd'].err_vs_ecg:.2f} [{s.loc['rmssd'].err_lo:.2f}, {s.loc['rmssd'].err_hi:.2f}], patients {int(s.loc['rmssd'].n_patients)}, windows {int(s.loc['rmssd'].n_windows)}")
        z = g[g.metric == "rmssd"].set_index("method")
        say(z.loc[[m for m, _ in M], ["change_vs_standard", "change_lo", "change_hi", "p_change", "err_vs_ecg"]].round(2).to_string())
        pp = c[(c.group == grp) & (c.method == "perfect PPG") & (c.metric == "rmssd")]
        say("perfect PPG (all intervals):", pp[["err_vs_ecg", "err_lo", "err_hi", "true_median", "n_patients"]].round(2).to_dict("records"))
        a = c[(c.group == grp) & (c.scoring == "all") & (c.metric == "rmssd")].set_index("method")
        say("all intervals, change:", {m: round(float(a.loc[m].change_vs_standard), 2) for m in ("fixed_0.5", "fixed_0.3", "gudi", "he_19", "naito_hr")}, "standard err", round(float(a.loc["standard"].err_vs_ecg), 2))
    mu = pd.read_csv(TAB / "cost_vs_ecg.csv"); mu = mu[(mu.fiducial == "midup") & (mu.level == "clean") & (mu.scoring == "confirmed") & (mu.method == "standard") & (mu.metric == "rmssd")]
    say("\nmid-upslope, standard, error vs ECG:", mu[["group", "err_vs_ecg", "err_lo", "err_hi"]].round(2).to_dict("records"))
    (OUT / "cost.tex").write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    g = c[(c.group == "MIMIC AF") & (c.scoring == "confirmed")]
    for k in ("rmssd", "sdnn", "nrmssd_raw"):
        z = g[g.metric == k].set_index("method")
        say(f"\nMIMIC AF {k}: true {z.loc['standard'].true_median:.3f}, standard err {z.loc['standard'].err_vs_ecg:.3f} [{z.loc['standard'].err_lo:.3f}, {z.loc['standard'].err_hi:.3f}]")
        say(z.loc[[m for m, _ in M], ["change_vs_standard", "change_lo", "change_hi", "p_change"]].round(3).to_string())


def ectopic():
    e = pd.read_csv(TAB / "ectopic.csv"); e = e[e.fiducial == "peak"]
    rows = []
    for m, name in M:
        cells = []
        for lv in ("clean", "ubfc_median"):
            for kind in ("S", "V"):
                r = e[(e.method == m) & (e.level == lv) & (e.kind == kind)].iloc[0]
                cells += [num(100 * r.found_patient_median, 0), num(r.kept_patient_median, 2)]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    (OUT / "ectopic.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for lv in ("clean", "ubfc_median", "ubfc_worst"):
        q = e[e.level == lv].set_index(["method", "kind"])
        say(f"\nectopic {lv}: n S {int(q.loc[('standard', 'S')].n_beats)} in {int(q.loc[('standard', 'S')].n_patients)} patients; V {int(q.loc[('standard', 'V')].n_beats)} in {int(q.loc[('standard', 'V')].n_patients)}")
        say(q.loc[[(m, k) for m, _ in M for k in "SV"], ["found_pooled", "found_patient_median", "found_lo", "found_hi", "kept_patient_median", "kept_lo", "kept_hi"]].round(2).to_string())


def af():
    a = pd.read_csv(TAB / "af_indices.csv"); a = a[a.scoring == "confirmed"]
    rows = []
    for m, name in M:
        cells = []
        for k in ("nrmssd", "pnn50", "nmadsd", "sampen"):
            r = a[(a.method == m) & (a.level == "clean") & (a["index"] == k)].iloc[0]; cells.append(num(r.kept_patient_median, 2))
        for lv in ("clean", "ubfc_median"):
            r = a[(a.method == m) & (a.level == lv) & (a["index"] == "sampen")].iloc[0]; cells.append(num(r.auc_windows, 2))
        r = a[(a.method == m) & (a.level == "ubfc_median") & (a["index"] == "nrmssd")].iloc[0]; cells.insert(4, num(r.kept_patient_median, 2))
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    (OUT / "af.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for lv in ("clean", "ubfc_median", "ubfc_worst"):
        for k in ("nrmssd", "pnn50", "nmadsd", "sampen"):
            q = a[(a.level == lv) & (a["index"] == k)].set_index("method")
            say(f"\nAF {lv} {k}: true (AF patients) {q.loc['standard'].true_af_patient_median:.3f}; windows {int(q.loc['standard'].n_af_windows)}; AUC of the truth {q.loc['standard'].auc_truth_windows:.2f}")
            say(q.loc[[m for m, _ in M], ["kept_patient_median", "kept_lo", "kept_hi", "rho_with_truth", "auc_windows", "auc_patients"]].round(2).to_string())
    d = pd.read_csv(TAB / "detection.csv"); q = d[(d.fiducial == "peak") & (d.level == "clean")]
    say("\nmissed / added beats, clean, peak (patient median):"); say(q.pivot(index="method", columns="dataset", values=["missed_pct", "extra_pct"]).round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cost(); ectopic(); af()
    (OUT / "report.log").write_text("\n".join(LOG), encoding="utf-8")
