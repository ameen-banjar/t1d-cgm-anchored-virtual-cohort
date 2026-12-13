#!/usr/bin/env python3
"""Build the real whole-day summary from provider-authorized CGM traces.

Two steps, exactly as described in Section III-B of the manuscript:

1. Inclusion (Stage 1). Each trace is placed on a 15-minute clock grid
   (readings at 0, 15, 30 and 45 minutes past the hour), the first missing
   grid point of each gap is filled by time interpolation, and records with
   fewer than 100 grid readings are excluded. The grid decides inclusion only.
2. Summaries. For every included participant, all whole-day summaries are
   computed from every raw reading, after exact duplicate timestamps are
   collapsed and without interpolation.

Inputs are participant-level data and stay private:
  --trace-dir  folder of <subject_id>.csv files (columns Time/CGM or
               timestamp/glucose_mgdl), default data/raw/real_cgm
Outputs (git-ignored):
  data/raw/real_summary.csv
  outputs/private/inclusion_screening.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t1d_virtual_cohort.io import read_trace  # noqa: E402
from t1d_virtual_cohort.metrics import summarize_glucose  # noqa: E402

MIN_GRID_READINGS = 100


def screening_grid_count(trace: pd.DataFrame) -> int:
    """Number of 15-minute grid readings after one-step time interpolation."""
    series = (
        trace.drop_duplicates("timestamp", keep="first")
        .set_index("timestamp")["glucose_mgdl"]
        .sort_index()
    )
    grid = series.resample("15min").asfreq()
    filled = grid.interpolate(method="time", limit=1)
    return int(filled.notna().sum())


def _first_reading_order(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    time_col = next(c for c in ["timestamp", "ts", "Time", "Datetime"] if c in raw)
    glucose_col = next(c for c in ["glucose_mgdl", "CGM", "Glucose"] if c in raw)
    out = raw[[time_col, glucose_col]].rename(
        columns={time_col: "timestamp", glucose_col: "glucose_mgdl"}
    )
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", format="mixed")
    out["glucose_mgdl"] = pd.to_numeric(out["glucose_mgdl"], errors="coerce")
    return out.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace-dir", default=str(ROOT / "data/raw/real_cgm"))
    parser.add_argument("--output", default=str(ROOT / "data/raw/real_summary.csv"))
    args = parser.parse_args()

    files = sorted(Path(args.trace_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"No CGM traces found in {args.trace_dir}")

    screening, summaries = [], []
    for path in files:
        subject_id = path.stem.replace("_processed", "")
        grid_n = screening_grid_count(_first_reading_order(path))
        trace = read_trace(path)
        span_days = (
            trace["timestamp"].max() - trace["timestamp"].min()
        ).total_seconds() / 86400
        included = grid_n >= MIN_GRID_READINGS
        screening.append(
            {
                "subject_id": subject_id,
                "raw_readings": len(trace),
                "span_days": span_days,
                "grid_readings": grid_n,
                "included": included,
            }
        )
        if included:
            row = summarize_glucose(trace["glucose_mgdl"])
            row["subject_id"] = subject_id
            row["n_readings"] = len(trace)
            summaries.append(row)

    screen = pd.DataFrame(screening)
    private = ROOT / "outputs/private"
    private.mkdir(parents=True, exist_ok=True)
    screen.to_csv(private / "inclusion_screening.csv", index=False)

    summary = pd.DataFrame(summaries)
    cols = ["subject_id"] + [c for c in summary.columns if c != "subject_id"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    summary[cols].to_csv(args.output, index=False)

    excluded = screen[~screen["included"]]
    print(f"Records screened: {len(screen)}")
    print(f"Included: {int(screen['included'].sum())}; excluded: {len(excluded)}")
    if len(excluded):
        print(
            "Excluded spans (days): "
            f"{excluded['span_days'].min():.1f} to {excluded['span_days'].max():.1f}"
        )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
