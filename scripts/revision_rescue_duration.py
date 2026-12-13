#!/usr/bin/env python3
"""Rescue-protocol and duration-window sensitivity analyses
(manuscript Section IV-E; Supplementary Tables S2 and S3).

(a) Rescue sensitivity: pairs whose matched 90-day virtual trace contains a
    nocturnal (00:00-06:00) run of glucose < 54 mg/dL lasting >= 20 min are
    excluded, and nocturnal LBGI agreement is re-tested.
(b) Duration window: 200 replicates; each participant's matched virtual
    metrics are recomputed on a random contiguous window of the participant's
    recording length (calendar days, capped at 90), and paired TOST is repeated.

Run after the main pipeline (it reads outputs/private/matches_3d.csv and
outputs/private/diurnal_subject_level.csv).
Usage: python scripts/revision_rescue_duration.py
         [--real-traces data/raw/real_cgm] [--virtual-traces data/raw/virtual_traces]
         [--no-duration]
Outputs (aggregate only): outputs/revision/rescue_sensitivity.csv,
         outputs/revision/duration_window_sensitivity.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument("--real-traces",default=str(ROOT/"data/raw/real_cgm"))
ap.add_argument("--virtual-traces",default=str(ROOT/"data/raw/virtual_traces"))
ap.add_argument("--no-duration",action="store_true")
args=ap.parse_args()
OUT=ROOT/"outputs/revision"; OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"src"))
from t1d_virtual_cohort.statistics import paired_tost, cluster_bootstrap_mean_ci
from t1d_virtual_cohort.io import index_virtual_traces
SIM_INDEX=index_virtual_traces(args.virtual_traces)
RAW=Path(args.real_traces)
M=pd.read_csv(ROOT/"outputs/private/matches_3d.csv"); D=pd.read_csv(ROOT/"outputs/private/diurnal_subject_level.csv"); D=D[D.qualified].reset_index(drop=True)
def trace(key):
    vid,sc=key.split("|"); t=pd.read_csv(SIM_INDEX[(vid,sc)],usecols=["Time","CGM"],parse_dates=["Time"]); return t
traces={k:trace(k) for k in set(M.member_key)}
def rescue_flag(t):
    h=t.Time.dt.hour; night=(h<6).values; low=(t.CGM.values<54)&night
    run=0
    for v in low:
        run=run+1 if v else 0
        if run*3>=20: return True
    return False
flag={k:rescue_flag(t) for k,t in traces.items()}
D["rescue"]=D.member_key.map(flag)
keep=D[~D.rescue]
res=[]
for lab,dd in [("all",D),("after_rescue_exclusion",keep)]:
    t=paired_tost(dd.real_nocturnal_lbgi,dd.virtual_nocturnal_lbgi,1.0)
    b=cluster_bootstrap_mean_ci(dd.real_nocturnal_lbgi-dd.virtual_nocturnal_lbgi,dd.member_key,replicates=2000,seed=2026)
    res.append(dict(set=lab,n=len(dd),bias=t["bias_real_minus_virtual"],ci_lo=t["ci90_low"],ci_hi=t["ci90_high"],boot_lo=b[0],boot_hi=b[1],tost_equiv=t["equivalent"],robust=t["equivalent"] and b[0]>-1 and b[1]<1))
R=pd.DataFrame(res); print(R.round(3).to_string(index=False)); print("flagged pairs:",int(D.rescue.sum()),"of",len(D),"; flagged members:",sum(flag.values()))
R.to_csv(OUT/"rescue_sensitivity.csv",index=False)
if args.no_duration: sys.exit()
# ---- duration windows ----
def risk(g):
    f=1.509*(np.log(g)**1.084-5.381); r=10*f**2; return np.where(f<0,r,0),np.where(f>0,r,0)
def daily(t):
    t=t.copy(); t["d"]=(t.Time-t.Time.iloc[0]).dt.days; g=t.CGM.values.astype(float); lb,hb=risk(g); h=t.Time.dt.hour.values
    t["n"]=1; t["s"]=g; t["ss"]=g*g; t["tir"]=((g>=70)&(g<=180)); t["tbr"]=g<70; t["tar"]=g>180; t["lb"]=lb; t["hb"]=hb
    for w,(a,b) in {"N":(0,6),"D":(4,8)}.items():
        m=(h>=a)&(h<b); t[w+"n"]=m; t[w+"lb"]=lb*m; t[w+"hb"]=hb*m
    cols=["n","s","ss","tir","tbr","tar","lb","hb","Nn","Nlb","Nhb","Dn","Dlb","Dhb"]
    a=t.groupby("d")[cols].sum().reindex(range(90),fill_value=0).values
    return np.vstack([np.zeros(len(cols)),np.cumsum(a,0)])
C={k:daily(t) for k,t in traces.items()}
span={}
for sid in M.subject_id:
    tt=pd.read_csv(RAW/f"{sid}.csv",usecols=["Time"],parse_dates=["Time"]).Time
    span[sid]=int(min(90,max(1,(tt.max().normalize()-tt.min().normalize()).days+1)))
M["L"]=M.subject_id.map(span); print("window length: median",M.L.median(),"; at 90-day cap:",int((M.L==90).sum()))
mg={"mean_glucose_mgdl":10,"cv_percent":5,"tir_percent":5,"gmi_percent":.5,"tbr_percent":3,"tar_percent":5,"lbgi":1,"hbgi":2}
dmg={"nocturnal_lbgi":1,"nocturnal_hbgi":2,"dawn_lbgi":1,"dawn_hbgi":2}
rng=np.random.default_rng(2026); Dset=D.set_index("subject_id")
out=[]
for rep in range(200):
    V={k:[] for k in list(mg)+list(dmg)}
    for r in M.itertuples():
        c=C[r.member_key]; s0=rng.integers(0,90-r.L+1); x=c[s0+r.L]-c[s0]
        n,s,ss=x[0],x[1],x[2]; mu=s/n
        V["mean_glucose_mgdl"].append(mu); V["cv_percent"].append(100*np.sqrt(max(ss/n-mu*mu,0))/mu)
        V["tir_percent"].append(100*x[3]/n); V["tbr_percent"].append(100*x[4]/n); V["tar_percent"].append(100*x[5]/n)
        V["gmi_percent"].append(3.31+0.02392*mu); V["lbgi"].append(x[6]/n); V["hbgi"].append(x[7]/n)
        V["nocturnal_lbgi"].append(x[9]/x[8] if x[8] else np.nan); V["nocturnal_hbgi"].append(x[10]/x[8] if x[8] else np.nan)
        V["dawn_lbgi"].append(x[12]/x[11] if x[11] else np.nan); V["dawn_hbgi"].append(x[13]/x[11] if x[11] else np.nan)
    row={"rep":rep}
    for m,d in mg.items():
        t=paired_tost(M[f"real_{m}"].values,np.array(V[m]),d); row[m]=t["equivalent"]
    idx=M.reset_index().set_index("subject_id").loc[D.subject_id,"index"].values
    for m,d in dmg.items():
        v=np.array(V[m])[idx]; t=paired_tost(D[f"real_{m}"].values,v,d); row[m]=t["equivalent"]
    out.append(row)
O=pd.DataFrame(out); O.to_csv(OUT/"duration_window_sensitivity.csv",index=False)
print("share of 200 replicates with paired-TOST equivalence:"); print(O.drop(columns="rep").mean().round(3).to_string())
