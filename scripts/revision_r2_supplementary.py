#!/usr/bin/env python3
"""Supplementary analyses of the revised manuscript.

1. Sampling-step sensitivity (Section III-C): virtual metrics recomputed from
   one reading per 15-minute slot instead of the native 3-minute step; the
   matching and the whole-day and diurnal tests are repeated.
2. Extreme-risk subgroups (Supplementary Table S1): agreement metrics for the
   top decile of real whole-day HBGI and LBGI.
3. Age cross-tabulation (Section IV-B), only when --patient-info is given
   (T1DiabetesGranada Patient_info.csv; age = year of first measurement minus
   birth year).

Run after the main pipeline (reads outputs/private/matches_3d.csv and
outputs/private/diurnal_subject_level.csv).
Outputs (aggregate only) in outputs/revision/:
  r2_sampling_sensitivity.csv, r2_extreme_risk.csv, r2_age_crosstab.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t1d_virtual_cohort.io import index_virtual_traces, read_virtual_summary  # noqa: E402
from t1d_virtual_cohort.metrics import risk_indices, summarize_glucose  # noqa: E402
from t1d_virtual_cohort.statistics import cluster_bootstrap_mean_ci, paired_tost  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "rb", ROOT / "scripts/revision_baseline_comparisons.py"
)
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

F3 = ["mean_glucose_mgdl", "cv_percent", "tir_percent"]
METRICS = F3 + ["gmi_percent", "tbr_percent", "tar_percent", "lbgi", "hbgi"]
DIURNAL = {"nocturnal": (0, 6), "dawn": (4, 8)}
DIURNAL_MARGINS = {"lbgi": 1.0, "hbgi": 2.0}
OUT = ROOT / "outputs/revision"
PRIVATE = ROOT / "outputs/private"


def window_risk(trace: pd.DataFrame, start: int, end: int) -> tuple[float, float]:
    hour = trace["Time"].dt.hour + trace["Time"].dt.minute / 60
    return risk_indices(trace.loc[(hour >= start) & (hour < end), "CGM"])


def match(real: pd.DataFrame, lib: pd.DataFrame) -> np.ndarray:
    both = pd.concat([real[F3], lib[F3]])
    lo, hi = both.min(), both.max()
    r = ((real[F3] - lo) / (hi - lo)).values
    v = ((lib[F3] - lo) / (hi - lo)).values
    return np.linalg.norm(r[:, None] - v[None], axis=2).argmin(1)


def sampling_sensitivity(virtual_traces: str) -> pd.DataFrame:
    lib = read_virtual_summary(ROOT / "data/derived/virtual_profile_summary.csv")
    index = index_virtual_traces(virtual_traces)
    rows = []
    for member in lib.itertuples():
        trace = pd.read_csv(
            index[(member.virtual_id, member.scenario)],
            usecols=["Time", "CGM"],
            parse_dates=["Time"],
        )
        t15 = trace[trace["Time"].dt.minute % 15 == 0]
        row = summarize_glucose(t15["CGM"])
        for window, (a, b) in DIURNAL.items():
            row[f"{window}_lbgi"], row[f"{window}_hbgi"] = window_risk(t15, a, b)
        rows.append(row)
    lib15 = lib[["virtual_id", "scenario"]].join(pd.DataFrame(rows))

    real = pd.read_csv(ROOT / "data/raw/real_summary.csv")
    j3, j15 = match(real, lib), match(real, lib15)
    keys = (lib15["virtual_id"] + "|" + lib15["scenario"]).values

    m = pd.DataFrame({"subject_id": real["subject_id"], "member_key": keys[j15]})
    for c in METRICS:
        m[f"real_{c}"] = real[c].values
        m[f"virtual_{c}"] = lib15[c].values[j15]
    whole = rb._full_metric_table(m, "15-min virtual")
    out = [
        {
            "analysis": "whole_day",
            "metric": r.metric,
            "bias": r.bias,
            "ci90_lo": r.ci90_lo,
            "ci90_hi": r.ci90_hi,
            "boot_lo": r.boot_lo,
            "boot_hi": r.boot_hi,
            "verdict": r.verdict,
        }
        for r in whole.itertuples()
    ]

    diurnal = pd.read_csv(PRIVATE / "diurnal_subject_level.csv")
    diurnal = diurnal[diurnal["qualified"]].reset_index(drop=True)
    member = m.set_index("subject_id").loc[diurnal["subject_id"], "member_key"].values
    pos = dict(zip(keys, range(len(keys))))
    idx = np.array([pos[k] for k in member])
    for window in DIURNAL:
        for risk, margin in DIURNAL_MARGINS.items():
            col = f"{window}_{risk}"
            real_v = diurnal[f"real_{col}"].values
            virt_v = lib15[col].values[idx]
            t = paired_tost(real_v, virt_v, margin)
            lo, hi = cluster_bootstrap_mean_ci(
                pd.Series(real_v - virt_v), pd.Series(member), replicates=2000, seed=2026
            )
            robust = t["equivalent"] and lo > -margin and hi < margin
            out.append(
                {
                    "analysis": "diurnal_70pct",
                    "metric": col,
                    "bias": t["bias_real_minus_virtual"],
                    "ci90_lo": t["ci90_low"],
                    "ci90_hi": t["ci90_high"],
                    "boot_lo": lo,
                    "boot_hi": hi,
                    "verdict": "Robust equivalent" if robust
                    else ("Not robust" if t["equivalent"] else "Not equivalent"),
                }
            )
    result = pd.DataFrame(out)
    result.insert(0, "assignments_changed", int((j3 != j15).sum()))
    result.insert(1, "participants", len(real))
    return result


def extreme_risk() -> pd.DataFrame:
    m = pd.read_csv(PRIVATE / "matches_3d.csv")
    n = int(round(0.10 * len(m)))
    rows = []
    for metric in ["hbgi", "lbgi"]:
        top = m.nlargest(n, f"real_{metric}")
        bt = rb._beyond_tost(top[f"real_{metric}"], top[f"virtual_{metric}"])
        rows.append(
            {"subgroup": f"top_decile_real_{metric}", "n": n,
             "threshold": float(top[f"real_{metric}"].min()), **bt}
        )
    return pd.DataFrame(rows)


def age_crosstab(patient_info: str) -> pd.DataFrame:
    info = pd.read_csv(patient_info)
    info["age"] = (
        pd.to_datetime(info["Initial_measurement_date"]).dt.year - info["Birth_year"]
    )
    m = pd.read_csv(PRIVATE / "matches_3d.csv").merge(
        info[["Patient_ID", "age"]], left_on="subject_id", right_on="Patient_ID"
    )
    m["real_group"] = np.where(m["age"] >= 18, "adult (>=18)", "adolescent (13-17)")
    m["matched_set"] = m["virtual_id"].str.split("#").str[0]
    return pd.crosstab(m["real_group"], m["matched_set"], margins=True).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--virtual-traces", default=str(ROOT / "data/raw/virtual_traces"))
    ap.add_argument("--patient-info", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    s = sampling_sensitivity(args.virtual_traces)
    s.to_csv(OUT / "r2_sampling_sensitivity.csv", index=False)
    print(f"15-min virtual: {s.assignments_changed.iloc[0]} of "
          f"{s.participants.iloc[0]} assignments changed")
    print(s[["analysis", "metric", "bias", "ci90_lo", "ci90_hi", "verdict"]]
          .round(2).to_string(index=False))

    e = extreme_risk()
    e.to_csv(OUT / "r2_extreme_risk.csv", index=False)
    print(e[["subgroup", "n", "threshold", "mae", "rmse", "loa_lo", "loa_hi"]]
          .round(2).to_string(index=False))

    if args.patient_info:
        a = age_crosstab(args.patient_info)
        a.to_csv(OUT / "r2_age_crosstab.csv", index=False)
        print(a.to_string(index=False))


if __name__ == "__main__":
    main()
