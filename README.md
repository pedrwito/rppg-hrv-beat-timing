# Beat-timing methods for heart rate variability with remote photoplethysmography

Code of the article "Remote photoplethysmography: how beat-timing methods affect heart rate variability".
It contains our implementations of the published methods, the evaluation, and the summary tables behind the results.

## Where each method is

| Method | Function | File |
|---|---|---|
| POS pulse signal and standard filter | `pos`, `pulse` | `rppg/methods.py` |
| Beat detection (MSPTDfast), systolic peak and mid-upslope point | `detect` | `rppg/beats.py` |
| Interval cleaning and HRV indices | `hrv` | `rppg/hrv.py` |
| Pairing with the reference beats | `match` | `rppg/match.py` |
| Fixed bands | `variant` | `studies/followup_hrv/e0_band_limit.py` |
| Gudi et al., Pai et al. (HRVCam), He et al., Naito et al. | `PUBLISHED`, `hrvcam_desa` | `studies/followup_hrv/published_methods.py` |
| Kumar, Bobbia, Kossack, Kiddle, Face2PPG | see the module description | `studies/followup_hrv/e5_methods.py` |
| TS-CAN, DeepPhys, EfficientPhys | uses rPPG-Toolbox | `studies/followup_hrv/e5_dl.py` |

These are implementations from the text of each article, not the code of its authors. The choices that an article does
not state are listed in the description at the top of each file and in Supplementary Table S6.

## Data

The datasets are not included. Download them from their authors and set `RPPG_DATA` to the folder that contains them
(default: the root of this repository).

| Dataset | Folder inside `RPPG_DATA` |
|---|---|
| UBFC-rPPG | `UBFC_DATASET_MERGED/DATASET_1`, `UBFC_DATASET_MERGED/DATASET_2` |
| VitalDB Arrhythmia Database (annotations) | `data/external/vitaldb_arrhythmia/extracted` (the signals are downloaded by the `vitaldb` package) |
| MIMIC PERform AF | `data/external/mimic_perform_af/extracted` |
| rPPG-Toolbox, only for the deep learning models | `external_tools/rPPG-Toolbox` |

## Run

```
pip install -r requirements.txt
python -m pytest tests -q
python studies/followup_hrv/check_published_methods.py      # band of each implementation
```

Facial regions, from `studies/followup_hrv`: `extract_regions.py`, `extract_e5.py`, `build_reference.py`,
`e1_offsets.py`, `e2_timing_bound.py`, `e3_composition.py`, `e4_light.py`, `e4_summary.py`, `e4_mechanism.py`,
`e5_run.py`, `e5_dl.py`. The first two need the facial landmarks (`studies/physformer_ubfc/detect_landmarks_ubfc.py`).

Bands: `e0i_paper_tables.py` (all the tables; `--limit=N` for a short test), then `e0l_variability.py`,
`e0m_prefilter_check.py`, `e0n_third_beat.py` and `e0o_af_all_indices.py`. Last, `paper_region_tables.py` and
`paper_clinical_tables.py` collect the values given in the article.

`paper_results/` contains the summary tables of the article (no signals and no data of single recordings).

## Licence

MIT (`LICENSE`). The beat detector is ported from NeuroKit2, also MIT (`THIRD_PARTY_LICENSES`). The datasets and
rPPG-Toolbox are not part of this repository and keep the licences of their authors.
