"""Shared helpers for the follow-up study (does merging face regions hurt HRV?). Everything signal-related comes from
the rppg library; this file only knows where this study keeps its files and how its signals become beats."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rppg import ubfc, beats, reference, score as _score  # noqa: E402
from rppg.methods import pulse  # noqa: E402
from rppg.signal import orient  # noqa: E402
from rppg.hrv import HRV_KEYS, HRV_METRICS  # noqa: E402

import os  # noqa: E402
WORKERS = int(os.environ.get("RPPG_WORKERS", 8))   # process-pool size for per-recording loops

RES = HERE / "results"
REGIONS = RES / "regions"        # per-recording region traces (rppg.masks.extract_traces), <subject>.npz
REF_DIR = RES / "ref"            # reference records (rppg.reference), <subject>.npz

BEAT_KEYS = _score.BEAT_KEYS
DELTA_KEYS = BEAT_KEYS + [f"{k}_bias" for k in HRV_KEYS]   # what experiments report as paired changes


def subjects() -> list[str]:
    return ubfc.subjects()


def traces(subject: str):
    return np.load(REGIONS / f"{subject}.npz")


RGB_METHODS = ["green", "chrom", "pos", "ica"]          # the four standard rPPG methods, in report order
ZONES = ["upper", "middle", "lower"]                     # face zones of the E4/E5 tile grids


def region_traces(z) -> dict:
    """Region RGB traces of a traces() file (NaN-filled), plus 'cheeks' = pixel-count-weighted mean of both cheeks."""
    from rppg.signal import fill_nan
    tr = {r: fill_nan(z[r]) for r in ["face", "forehead", "chin", "top", "bottom", "cheek_left", "cheek_right"]}
    nl, nr = z["n_cheek_left"].astype(float)[:, None], z["n_cheek_right"].astype(float)[:, None]
    tr["cheeks"] = (nl * tr["cheek_left"] + nr * tr["cheek_right"]) / np.maximum(nl + nr, 1)
    return tr


def region_rows(z) -> dict:
    """Median image row of each region's pixel centroid (for rolling-shutter geometry), incl. pixel-weighted cheeks."""
    rows = {r: float(np.nanmedian(z[f"row_{r}"])) for r in ["forehead", "chin", "top", "bottom", "cheek_left", "cheek_right"]}
    rows["cheeks"] = float(np.nanmedian((z["n_cheek_left"] * z["row_cheek_left"] + z["n_cheek_right"] * z["row_cheek_right"])
                                        / np.maximum(z["n_cheek_left"] + z["n_cheek_right"], 1)))
    return rows


def fs(subject: str) -> float:
    """Sample rate of the video signals: 1 / camera frame interval."""
    return 1.0 / ubfc.frame_interval(subject)


def times(subject: str, n: int) -> np.ndarray:
    """Camera-clock time of each video sample."""
    return ubfc.video_times(subject, n)


def beats_of(subject: str, x) -> np.ndarray:
    """Beat times (s, camera clock) of an already filtered, oriented pulse signal of this recording."""
    return beats.detect(np.asarray(x, float), fs(subject), times(subject, len(x)))


def pulse_of(subject: str, rgb, method="pos", notch_hz=()) -> np.ndarray:
    """Standard pulse signal of an RGB trace, oriented so pulses rise fast."""
    return orient(pulse(rgb, fs(subject), method, notch_hz))


def ref(subject: str) -> dict:
    return reference.load(subject, REF_DIR)


def score(rb, R, **kw) -> dict:
    return _score.score(rb, R, **kw)
