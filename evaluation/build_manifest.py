from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import pandas as pd

from project_paths import DATA_DIR, KITTI_ROOT as KITTI, NUSCENES_METADATA as NUSC
OUT = DATA_DIR
OUT.mkdir(parents=True, exist_ok=True)
cols = ["frame","track_id","type","truncated","occluded","alpha","bbox_left","bbox_top","bbox_right","bbox_bottom","height","width","length","x","y","z","rotation_y"]
rows=[]
for category in ["Car","Pedestrian","Van","Cyclist"]:
    for scene in ["0019","0020"]:
        df=pd.read_csv(KITTI/"data_tracking_label_2/training/label_02"/f"{scene}.txt",sep=" ",names=cols)
        df=df[df.type==category]
        for tid,g in df.groupby("track_id"):
            segments=[]
            for _,r in g.sort_values("frame").iterrows():
                if not segments or r.frame>segments[-1][-1].frame+1: segments.append([])
                segments[-1].append(r)
            for seg in segments:
                if len(seg)<10: continue
                centers=np.array([[float(r.x),float(r.y),float(r.z)] for r in seg])
                motion=np.linalg.norm(np.diff(centers,axis=0),axis=1)
                rows.append({"dataset":"KITTI","category":category,"tracklet_key":f"{scene}_{int(tid)}_{int(seg[0].frame)}","scene":scene,"track_id":int(tid),"instance_token":"","start_frame":int(seg[0].frame),"length":len(seg),"initial_distance_m":float(np.linalg.norm(centers[0])),"mean_displacement_m":float(motion.mean()),"max_displacement_m":float(motion.max()),"max_occlusion_label":int(max(r.occluded for r in seg)),"selection_rule":"all_contiguous_tracklets_length>=10"})
js=lambda n:json.loads((NUSC/f"{n}.json").read_text())
instance=js("instance"); annotations=js("sample_annotation"); samples=js("sample"); categories=js("category"); sample_data=js("sample_data"); ego_poses=js("ego_pose")
amap={a["token"]:a for a in annotations}; smap={s["token"]:s for s in samples}; cmap={c["token"]:c["name"] for c in categories}; epmap={e["token"]:e for e in ego_poses}
lidar_by_sample={s["sample_token"]:s for s in sample_data if "LIDAR_TOP" in s["filename"]}
candidates=[]
for inst in instance:
    if cmap[inst["category_token"]]!="vehicle.car": continue
    annos=[]; tok=inst["first_annotation_token"]
    while tok:
        annos.append(amap[tok]); tok=amap[tok]["next"]
    if len(annos)<20: continue
    centers=np.array([a["translation"] for a in annos],dtype=float)
    motion=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    scene=smap[annos[0]["sample_token"]]["scene_token"]
    first_sd=lidar_by_sample[annos[0]["sample_token"]];ego=np.array(epmap[first_sd["ego_pose_token"]]["translation"]);initial_distance=float(np.linalg.norm(centers[0]-ego))
    candidates.append({"dataset":"nuScenes","category":"Car","tracklet_key":inst["token"],"scene":scene,"track_id":-1,"instance_token":inst["token"],"start_frame":0,"length":len(annos),"initial_distance_m":initial_distance,"mean_displacement_m":float(motion.mean()),"max_displacement_m":float(motion.max()),"max_occlusion_label":-1})
def quantile_bin(values,value,bins):
    cuts=np.quantile(values,np.linspace(0,1,bins+1)[1:-1]); return int(np.searchsorted(cuts,value))
dist_values=[c["initial_distance_m"] for c in candidates]; motion_values=[c["mean_displacement_m"] for c in candidates]
for c in candidates:
    c["stratum"]=f"L{min(c['length']//10,4)}_D{quantile_bin(dist_values,c['initial_distance_m'],3)}_M{quantile_bin(motion_values,c['mean_displacement_m'],3)}"
selected=[]
for scene in sorted(set(c["scene"] for c in candidates)):
    group=[c for c in candidates if c["scene"]==scene]
    strata={}
    for c in group: strata.setdefault(c["stratum"],[]).append(c)
    for values in strata.values():
        values.sort(key=lambda c:hashlib.sha256((c["tracklet_key"]+"20261209").encode()).hexdigest())
    chosen=[]; keys=sorted(strata)
    while len(chosen)<min(6,len(group)) and any(strata.values()):
        for key in keys:
            if strata[key] and len(chosen)<min(6,len(group)): chosen.append(strata[key].pop(0))
    selected.extend(chosen)
if len(selected)<60:
    selected_keys={c["tracklet_key"] for c in selected}
    remaining=[c for c in candidates if c["tracklet_key"] not in selected_keys]
    strata={}
    for c in remaining: strata.setdefault(c["stratum"],[]).append(c)
    for values in strata.values(): values.sort(key=lambda c:hashlib.sha256((c["tracklet_key"]+"fill20261209").encode()).hexdigest())
    keys=sorted(strata)
    while len(selected)<60 and any(strata.values()):
        for key in keys:
            if strata[key] and len(selected)<60: selected.append(strata[key].pop(0))
for c in selected:
    c["selection_rule"]="six_per_scene_where_available_then_global_stratified_fill_to_60_seed20261209"
    c.pop("stratum",None)
rows.extend(selected)
for i,r in enumerate(rows): r["manifest_index"]=i
fields=["manifest_index","dataset","category","tracklet_key","scene","track_id","instance_token","start_frame","length","initial_distance_m","mean_displacement_m","max_displacement_m","max_occlusion_label","selection_rule"]
with (OUT/"manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rows])
(OUT/"selection_protocol.json").write_text(json.dumps({"kitti":"all contiguous tracklets with at least 10 annotated frames in standard test scenes 0019/0020","nuscenes":"60 Car tracklets, up to six per scene, round-robin across length/distance/motion strata with SHA256 seed 20261209","note":"nuScenes is reported as the dataset name; only the locally available annotated sequences are evaluated and counts are disclosed."},indent=2),encoding="utf-8")
print(pd.DataFrame(rows).groupby(["dataset","category"]).agg(tracklets=("length","size"),frames=("length","sum")).to_string())
print('total',len(rows),sum(r['length'] for r in rows))
