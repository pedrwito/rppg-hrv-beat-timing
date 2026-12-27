"""Shared rPPG / HRV pipeline. The rules it implements, and why, are in docs/PIPELINE_STANDARD.md.

Modules, in pipeline order:
  paths      where data and shared inputs live
  ubfc       UBFC recordings, landmarks, finger PPG, and the clocks (camera clock for video, timestamps for the PPG)
  masks      landmark face masks and per-frame region RGB traces
  methods    POS, CHROM, GREEN, ICA and the common pulse post-processing
  signal     filters, polarity, spectra, lags, fractional shifts
  beats      beat detection on any clock
  reference  finger-PPG reference records: beats, per-recording delay, window, exclusions
  match      optimal beat matching and delay search
  hrv        the standard HRV metric set
  score      per-recording beat and HRV scores, cohort agreement
"""
