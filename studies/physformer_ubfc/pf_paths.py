"""Where the PhysFormer-on-UBFC study finds its code dependencies, data and outputs.

Import this module (``import pf_paths``) before anything else in a study script. It puts the repository root on
``sys.path`` (so ``rppg`` imports) and takes every data location from ``rppg.paths``. The ``use_*`` helpers add the
external code this study still depends on; each is idempotent.
"""
from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[1]


def _add(path: Path) -> None:
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)


_add(REPO)
_add(STUDY)

from rppg import paths as _rp  # noqa: E402

# ---- data (all owned by rppg.paths) ----
UBFC = _rp.UBFC                                  # UBFC_DATASET_MERGED
UBFC2 = _rp.UBFC / "DATASET_2"
UBFC_RESULTS = _rp.UBFC_RESULTS                  # "UBFC results PhysFormer and POS all subjects" (master table, cached signals)
LANDMARKS = _rp.LANDMARKS                        # saved MediaPipe landmarks <subject>[__<variant>].npz
COMPARISON_TABLE = _rp.COMPARISON_TABLE          # ubfc2_hr_hrv_comparison.csv (the master table)
TOOLBOX = _rp.TOOLBOX                            # external_tools/rPPG-Toolbox
# rPPG-Toolbox signals and tables written by run_rppg_toolbox_ubfc.py. Kept at the repository root because the
# compression/oracle code reads them through its --data-root layout (<root>/rppg_toolbox_outputs/...).
TOOLBOX_OUTPUTS = REPO / "rppg_toolbox_outputs" / "ubfc_unsupervised"

# ---- external code ----
PHYSFORMER = REPO / "external_tools" / "PhysFormer"          # vendored upstream PhysFormer (model/, Loadtemporal_data_test.py)
CHECKPOINT = PHYSFORMER / "Physformer_VIPL_fold1.pkl"       # author-released VIPL-HR fold-1 weights
IWINAC = REPO / "studies" / "iwinac2026_roi_lag"             # frozen: Methods/, Tools/, IppgSignalObtainer.py

# ---- this study's outputs ----
RESULTS = STUDY / "results"
CROP_CACHE = RESULTS / "data" / "ubfc_valid_crops_mp"        # 128x128 face crops per subject (train_physformer_ubfc.py)
RUNS = RESULTS / "runs" / "ubfc_physformer_loss_experiments" # training runs, one folder per loss mode
CONFIGS = STUDY / "configs"


def use_physformer() -> None:
    """Make the vendored PhysFormer importable: ``from model import ...``, ``from Loadtemporal_data_test import ...``."""
    _add(PHYSFORMER)


def use_iwinac_tools() -> None:
    """Make the frozen IWINAC code importable (``Methods.pos``, ``Tools.ParametersCalculator``, ``IppgSignalObtainer``).

    Legacy only: ParametersCalculator has known errors (docs/PIPELINE_STANDARD.md, section 10)."""
    import numpy as np
    if not hasattr(np, "mat"):          # NumPy 2 removed np.mat; the old code still uses it
        np.mat = np.asmatrix  # type: ignore[attr-defined]
    _add(IWINAC)


def use_toolbox() -> None:
    """Make rPPG-Toolbox's ``unsupervised_methods`` importable."""
    import numpy as np
    if not hasattr(np, "mat"):
        np.mat = np.asmatrix  # type: ignore[attr-defined]
    _add(TOOLBOX)
