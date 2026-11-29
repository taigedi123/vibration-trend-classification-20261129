# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series (`sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) and
estimate when its baseline changed.

`main.py` (Python 3.13 standard library only) reads one JSON line from
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to
`MAKEFUN_OUTPUT_DIR`, classifying the trend in log amplitude.
