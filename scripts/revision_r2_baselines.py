#!/usr/bin/env python3
"""Baseline comparison of matching configurations (manuscript Table VI).

Library: 150 profiles (30 base physiologies x 5 dosing families).
All configurations use ONE min-max scaler fitted on the real participants
plus the full 150-profile library, so 3D distances are comparable across rows.
Configurations: B1 mean only, B2 mean+CV, B3 mean+TIR, B4 proposed 3D,
B5 adult-only library, B6 adult+adolescent library, B4 with at most 10
participants per member (optimal assignment), M0 unmatched library centroid,
and random assignment (median of 50 seeds).

Inputs: data/raw/real_summary.csv (private; see scripts/build_real_summary.py)
        data/derived/virtual_profile_summary.csv
Outputs (aggregate only): outputs/revision/r2_baseline_summary.csv,
        r2_baseline_full.csv, r2_nearest_gap.csv
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "outputs" / "revision"
sys.path.insert(0, str(PKG / "src"))
spec = importlib.util.spec_from_file_location("rb", PKG / "scripts/revision_baseline_comparisons.py")
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from t1d_virtual_cohort.io import read_real_summary, read_virtual_summary  # noqa: E402

F3 = ["mean_glucose_mgdl", "cv_percent", "tir_percent"]
L2 = ["tbr_percent", "tar_percent", "lbgi", "hbgi"]
METRICS = F3 + ["gmi_percent"] + L2

real = read_real_summary(PKG / "data/raw/real_summary.csv").reset_index(drop=True)
lib = read_virtual_summary(PKG / "data/derived/virtual_profile_summary.csv").reset_index(drop=True)
assert len(lib) == 150 and not lib.duplicated(F3).any()

lo = pd.concat([real[F3], lib[F3]]).min(); hi = pd.concat([real[F3], lib[F3]]).max()
def scaled(df, feats): return ((df[feats] - lo[feats]) / (hi[feats] - lo[feats])).values

def build(idx, sub, feats, dist):
    m = pd.DataFrame({"subject_id": real["subject_id"].values, "distance": dist})
    m["member_key"] = sub["virtual_id"].values[idx] + "|" + sub["scenario"].values[idx]
    for c in METRICS:
        m[f"real_{c}"] = real[c].values; m[f"virtual_{c}"] = sub[c].values[idx]
    return m

def nearest(sub, feats):
    D = np.linalg.norm(scaled(real, feats)[:, None] - scaled(sub, feats)[None], axis=2)
    j = D.argmin(1)
    # 3-D distance reported for every configuration (comparable column)
    D3 = np.linalg.norm(scaled(real, F3) - scaled(sub, F3)[j], axis=1)
    return build(j, sub, feats, D3), D

def capacity(sub, cap=10):
    D = np.linalg.norm(scaled(real, F3)[:, None] - scaled(sub, F3)[None], axis=2)
    rows, cols = linear_sum_assignment(np.repeat(D, cap, axis=1))
    j = np.empty(len(real), int); j[rows] = cols // cap
    return build(j, sub, F3, D[np.arange(len(real)), j])

def m0(sub):
    m = pd.DataFrame({"subject_id": real["subject_id"].values})
    m["member_key"] = "centroid"
    cen = sub[METRICS].mean()
    for c in METRICS:
        m[f"real_{c}"] = real[c].values; m[f"virtual_{c}"] = cen[c]
    m["distance"] = np.linalg.norm(scaled(real, F3) - ((cen[F3] - lo) / (hi - lo)).values, axis=1)
    return m

def score(m, label):
    t = rb._full_metric_table(m, label).set_index("metric")
    return {"method": label, "L1": int(t.loc[F3, "n_equiv"].sum()),
            "L2": int(t.loc[L2, "n_equiv"].sum()),
            "mean_dist_3d": round(float(m["distance"].mean()), 3) if "distance" in m else np.nan,
            "unique_profiles": m["member_key"].nunique()}, t.assign(method=label)

adult = lib[lib["virtual_id"].str.startswith("adult")].reset_index(drop=True)
adult_ado = lib[~lib["virtual_id"].str.startswith("child")].reset_index(drop=True)
configs = {
    "B1 mean only": nearest(lib, ["mean_glucose_mgdl"])[0],
    "B2 mean+CV": nearest(lib, ["mean_glucose_mgdl", "cv_percent"])[0],
    "B3 mean+TIR": nearest(lib, ["mean_glucose_mgdl", "tir_percent"])[0],
    "B4 mean+CV+TIR (proposed)": nearest(lib, F3)[0],
    "B5 adult-only (50)": nearest(adult, F3)[0],
    "B6 adult+adolescent (100)": nearest(adult_ado, F3)[0],
    "B4 capacity <=10/profile": capacity(lib, 10),
    "M0 unmatched centroid": m0(lib),
}
summ, full = [], []
for k, m in configs.items():
    s, t = score(m, k); summ.append(s); full.append(t)
# random assignment, 50 seeds, median counts
rnd = []
for seed in range(50):
    j = np.random.default_rng(seed).integers(0, len(lib), len(real))
    rnd.append(score(build(j, lib, F3, np.full(len(real), np.nan)), "rand")[0])
r = pd.DataFrame(rnd)
summ.append({"method": "Random (median 50 seeds)", "L1": int(r.L1.median()),
             "L2": int(r.L2.median()), "mean_dist_3d": np.nan, "unique_profiles": np.nan})

# nearest-member uniqueness (proposed)
_, D = nearest(lib, F3); s = np.sort(D, 1); gap = s[:, 1] - s[:, 0]
uniq = {"exact_ties": int((gap < 1e-12).sum()), "gap_median": float(np.median(gap)),
        "gap_q25": float(np.quantile(gap, .25)), "gap_lt_0.005": int((gap < 0.005).sum()),
        "gap_lt_0.01": int((gap < 0.01).sum())}

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summ).to_csv(OUT / "r2_baseline_summary.csv", index=False)
pd.concat(full).to_csv(OUT / "r2_baseline_full.csv")
pd.Series(uniq).to_csv(OUT / "r2_nearest_gap.csv")
print(pd.DataFrame(summ).to_string(index=False)); print(uniq)
