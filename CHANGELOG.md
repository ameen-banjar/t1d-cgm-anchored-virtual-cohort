# Changelog

## v0.2.2 (2026-12-13)

Release matching the second revision of the manuscript
(IEEE JBHI, JBHI-04134-2026.R1).

### Corrections
- **Virtual library: 150 profiles.** The V05 traces were exact copies of the
  V03 traces (identical simulation inputs), so V05 is removed.
  `data/derived/virtual_profile_summary.csv` now has 150 rows.
- **Simulation manifest.** `configs/simulation_manifest.yaml` now describes the
  design that was simulated: all families use the default Simglucose basal
  rate and identical meals and differ only in the meal-bolus multiplier
  (m = 1.00, 0.91, 1.40, 0.60, 0.80 of 0.55 U/kg; CR = 500/TDD, CF = 1800/TDD).
- **Real whole-day summaries.** New `scripts/build_real_summary.py` applies the
  inclusion rule (15-minute screening grid, at least 100 grid readings) and
  computes all summaries from every raw reading.
- **CV.** `metrics.summarize_glucose` uses the population standard deviation
  (1/n), as in the manuscript.
- **Participant-level files.** Matches and the Libre scan sensitivity are
  written to `outputs/private/` only. Three participant-level CSV files that
  had been committed in v0.2.0 and v0.2.1 were removed from the repository
  history. A new `scripts/privacy_scan.py` runs in CI.

### Added
- `scripts/revision_r2_baselines.py`: Table VI baselines with one shared
  scaler, including the unmatched centroid (M0), the capacity-constrained
  variant and the adult-plus-adolescent library.
- `scripts/revision_rescue_duration.py`: rescue-protocol and duration-window
  sensitivity analyses.
- `scripts/revision_r2_supplementary.py`: 15-minute sampling sensitivity,
  extreme-risk subgroups and age cross-tabulation.

### Updated
- All aggregate tables and figures in `outputs/` regenerated with the
  150-profile library and the full-read real summaries.
  (`outputs/revision/virtual_temporal_all180.csv` is now
  `virtual_temporal_library.csv`.)
