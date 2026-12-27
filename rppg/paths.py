"""Where the data and shared inputs live. Every other module takes its paths from here, so moving a data folder means
editing this file only."""
from __future__ import annotations
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RPPG_DATA", REPO))         # folder with the datasets (see README); default: the repository

UBFC = DATA / "UBFC_DATASET_MERGED"                     # DATASET_1/<n>-gt/{vid.avi,gtdump.xmp}, DATASET_2/subjectN/{vid.avi,ground_truth.txt}
UBFC_RESULTS = DATA / "UBFC results PhysFormer and POS all subjects"
LANDMARKS = UBFC_RESULTS / "prerequisites" / "face_landmarks_ubfc"   # <subject>[__<variant>].npz: landmarks (N,478,2), bboxes, valid
COMPARISON_TABLE = UBFC_RESULTS / "tables" / "ubfc2_hr_hrv_comparison.csv"
TOOLBOX = DATA / "external_tools" / "rPPG-Toolbox"

# Standard derived data shared by every study: per-recording region traces (rppg.masks.extract_traces) and finger
# reference records (rppg.reference). Built by studies/followup_hrv/build_reference.py.
FACE_TRACES = REPO / "studies" / "followup_hrv" / "results" / "regions"
REFERENCE_DIR = REPO / "studies" / "followup_hrv" / "results" / "ref"
NOISE_VIDEOS = DATA / "noise_videos"

# Dataset 1 recordings: study id -> folder name
D1 = {"d1_5": "5-gt", "d1_6": "6-gt", "d1_7": "7-gt", "d1_8": "8-gt", "d1_10": "10-gt",
      "d1_11": "11-gt", "d1_12": "12-gt", "d1_after_exercise": "after-exercise"}
