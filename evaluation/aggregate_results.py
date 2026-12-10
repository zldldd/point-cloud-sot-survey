from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

from project_paths import DATA_DIR, RESULTS_DIR, OUTPUT_DIR
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifest',type=Path,default=DATA_DIR/'manifest_enriched.csv')
parser.add_argument('--results',type=Path,default=RESULTS_DIR)
parser.add_argument('--output',type=Path,default=OUTPUT_DIR/'analysis')
args=parser.parse_args()
RESULTS=args.results;OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
if not RESULTS.is_dir():parser.error(f'Per-tracklet result directory not found: {RESULTS}')
manifest_file=args.manifest;manifest=pd.read_csv(manifest_file)
expected={
("bat","KITTI","Car"),("bat","KITTI","Pedestrian"),("bat","nuScenes","Car"),
("m2track","KITTI","Car"),("m2track","KITTI","Pedestrian"),("m2track","nuScenes","Car"),
("stnet","KITTI","Car"),("stnet","KITTI","Pedestrian"),("stnet","KITTI","Van"),("stnet","KITTI","Cyclist"),
("cxtrack","KITTI","Car"),("cxtrack","KITTI","Pedestrian"),("cxtrack","KITTI","Van"),("cxtrack","KITTI","Cyclist"),
("trackany","KITTI","Car"),("trackany","KITTI","Pedestrian"),("trackany","KITTI","Van"),("trackany","KITTI","Cyclist"),("trackany","nuScenes","Car")}
records=[];paths={}
for d in RESULTS.iterdir():
 if not d.is_dir():continue
 backend="original_cuda" if d.name.endswith("_original_cuda") else "pytorch_fallback"
 for sf in d.glob("summary.jsonl"):
  for line in sf.read_text(encoding="utf-8").splitlines():
   if not line.strip():continue
   r=json.loads(line);r["operator_backend"]=r.get("operator_backend",backend);r["result_dir"]=d.name;records.append(r);paths[(r["method"],r["dataset"],r["category"],r["tracklet_key"],r["operator_backend"])]=d/f"{r['tracklet_key'] if r['method']!='trackany' else r['category']+'_'+r['tracklet_key']}.npz"
df=pd.DataFrame(records).drop_duplicates(["method","dataset","category","tracklet_key","operator_backend"],keep="last")
# Remove any smoke-test rows shorter than the manifest length.
df=df.merge(manifest[["tracklet_key","length"]].rename(columns={"length":"manifest_length"}),on="tracklet_key",how="left")
df=df[df.frames==df.manifest_length].copy().reset_index(drop=True)
df["record_id"]=np.arange(len(df))
id_paths={int(r.record_id):paths.get((r.method,r.dataset,r.category,r.tracklet_key,r.operator_backend)) for r in df.itertuples()}
coverage=df.groupby(["operator_backend","method","dataset","category"]).agg(tracklets=("tracklet_key","nunique"),frames=("frames","sum")).reset_index()
coverage.to_csv(OUT/"coverage.csv",index=False,encoding="utf-8-sig")

def pooled(g,field):return float(np.average(g[field],weights=g["frames"]))
def summarize(g):
 ious=[];ces=[];recoverable=recovered=episodes=0
 for _,r in g.iterrows():
  p=id_paths.get(int(r.record_id))
  if p and p.exists():
   z=np.load(p,allow_pickle=True);iou=np.asarray(z["iou"],float);ce=np.asarray(z["ce"],float);ious.extend(iou);ces.extend(ce)
   low=iou<.1;i=0
   while i<len(low):
    if not low[i]:i+=1;continue
    j=i
    while j<len(low) and low[j]:j+=1
    if j-i>=3:
     episodes+=1
     if len(low)-j>=10:
      recoverable+=1;window=low[j:j+10];ok=False
      for k in range(0,8):
       if np.all(iou[j+k:j+k+3]>=.5):ok=True;break
      recovered+=int(ok)
    i=j
 return pd.Series({"tracklets":len(g),"frames":int(g.frames.sum()),"success_frame_weighted":pooled(g,"success"),"precision_frame_weighted":pooled(g,"precision"),"success_tracklet_macro":g.success.mean(),"precision_tracklet_macro":g.precision.mean(),"mean_iou_frame_weighted":pooled(g,"mean_iou"),"mean_ce_frame_weighted":pooled(g,"mean_ce"),"large_error_ce_gt_1m_percent":100*np.mean(np.asarray(ces)>1) if ces else np.nan,"low_overlap_episodes":episodes,"recovery_evaluable_episodes":recoverable,"recovered_within_10_frames":recovered,"recovery_rate_percent":100*recovered/recoverable if recoverable else np.nan,"network_decode_ms":pooled(g,"mean_network_decode_ms_excluding_initial"),"end_to_end_ms":pooled(g,"mean_total_ms_excluding_initial")})
groupcols=["operator_backend","method","dataset","category"]
overall=df.groupby(groupcols).apply(summarize,include_groups=False).reset_index();overall.to_csv(OUT/"overall_by_category.csv",index=False,encoding="utf-8-sig")
dataset=df.groupby(["operator_backend","method","dataset"]).apply(summarize,include_groups=False).reset_index();dataset.to_csv(OUT/"overall_by_dataset.csv",index=False,encoding="utf-8-sig")
# Tracklet-cluster bootstrap intervals for macro Success/Precision.
rng=np.random.default_rng(20261209);boot=[]
for key,g in df.groupby(groupcols):
 s=g.success.to_numpy();p=g.precision.to_numpy();n=len(g);idx=rng.integers(0,n,size=(5000,n));bs=s[idx].mean(1);bp=p[idx].mean(1)
 boot.append(dict(zip(groupcols,key))|{"success_macro_ci_low":np.quantile(bs,.025),"success_macro_ci_high":np.quantile(bs,.975),"precision_macro_ci_low":np.quantile(bp,.025),"precision_macro_ci_high":np.quantile(bp,.975),"bootstrap_tracklets":n,"bootstrap_replicates":5000})
pd.DataFrame(boot).to_csv(OUT/"bootstrap_confidence_intervals.csv",index=False,encoding="utf-8-sig")
# Covariate-stratified analysis, using fixed interpretable thresholds.
strat=df.merge(manifest,on=["tracklet_key","dataset","category"],how="left",suffixes=("","_m"))
strat["distance_stratum"]=pd.cut(strat.initial_distance_m,[-np.inf,20,40,np.inf],labels=["<20 m","20–40 m",">40 m"])
strat["motion_stratum"]=pd.cut(strat.mean_displacement_m,[-np.inf,.1,.3,np.inf],labels=["<0.1 m/frame","0.1–0.3",">0.3 m/frame"])
if "mean_inbox_points" in strat:strat["density_stratum"]=pd.cut(strat.mean_inbox_points,[-np.inf,50,200,np.inf],labels=["<50 pts","50–200 pts",">200 pts"])
strat["occlusion_stratum"]=np.where(strat.max_occlusion_label<0,"not annotated",np.where(strat.max_occlusion_label>0,"occlusion present","none reported"))
strat_rows=[]
for variable in ["distance_stratum","motion_stratum","density_stratum","occlusion_stratum"]:
 if variable not in strat:continue
 for key,g in strat.groupby(["operator_backend","method","dataset","category",variable],observed=True):
  row=dict(zip(["operator_backend","method","dataset","category","stratum_value"],key));row["stratum_variable"]=variable;row["tracklets"]=len(g);row["frames"]=int(g.frames.sum());row["success_frame_weighted"]=pooled(g,"success");row["precision_frame_weighted"]=pooled(g,"precision");strat_rows.append(row)
pd.DataFrame(strat_rows).to_csv(OUT/"stratified_metrics.csv",index=False,encoding="utf-8-sig")
# Paired original-CUDA minus fallback sensitivity on common tracklets.
orig=df[df.operator_backend=="original_cuda"];fall=df[df.operator_backend=="pytorch_fallback"];keys=["method","dataset","category","tracklet_key"]
paired=orig.merge(fall,on=keys,suffixes=("_cuda","_fallback"))
if len(paired):
 paired["success_delta_cuda_minus_fallback"]=paired.success_cuda-paired.success_fallback;paired["precision_delta_cuda_minus_fallback"]=paired.precision_cuda-paired.precision_fallback
 paired[["method","dataset","category","tracklet_key","success_cuda","success_fallback","success_delta_cuda_minus_fallback"]].rename(columns={"success_cuda":"success_cuda","success_fallback":"success_fallback","success_delta_cuda_minus_fallback":"delta_cuda_minus_fallback"}).to_csv(OUT/"backend_paired_tracklets.csv",index=False,encoding="utf-8-sig")
 paired.groupby(["method","dataset","category"]).agg(paired_tracklets=("tracklet_key","nunique"),mean_success_delta=("success_delta_cuda_minus_fallback","mean"),mean_precision_delta=("precision_delta_cuda_minus_fallback","mean"),max_abs_success_delta=("success_delta_cuda_minus_fallback",lambda x:float(np.max(np.abs(x))))).reset_index().to_csv(OUT/"backend_paired_sensitivity.csv",index=False,encoding="utf-8-sig")
print('records',len(df),'original',len(orig),'fallback',len(fall));print(coverage.to_string(index=False));print(overall.to_string(index=False))
