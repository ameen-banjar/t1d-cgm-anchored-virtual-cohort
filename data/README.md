# Data policy

This repository does not redistribute participant-level CGM records.

`data/derived/virtual_profile_summary.csv` contains 150 simulator-derived
profile summaries (30 base physiologies x 5 dosing families). These are virtual cohort members, not real participants.
To reproduce the analysis:

1. Obtain T1DiabetesGranada under the provider's terms.
2. Place participant traces in `data/raw/real_cgm/`.
3. Create `data/raw/real_summary.csv` with `python3 scripts/build_real_summary.py`.
4. Place Simglucose traces in `data/raw/virtual_traces/`.
5. Run `bash scripts/run_full_analysis.sh`.

The committed outputs are aggregate statistics only. Participant-level
results are written to `outputs/private/` and are never committed
(`scripts/privacy_scan.py`).
