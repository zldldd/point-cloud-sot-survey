from pathlib import Path
import argparse
import json
import os
import pickle
import sys
import time
import types
import numpy as np
import pandas as pd

from project_paths import ROOT, EXTERNAL_DIR, QUALITATIVE_DIR, DATA_DIR, RESULTS_DIR, KITTI_ROOT, NUSCENES_ROOT, NUSCENES_METADATA
sys.path.insert(0, str(QUALITATIVE_DIR))
import torch
import env_setup
REPO = EXTERNAL_DIR / "Open3DSOT-main"
env_setup.install(str(REPO))
import pytorch_lightning as pl

def module_device(self):
    try: return next(self.parameters()).device
    except StopIteration: return torch.device("cpu")
pl.LightningModule.device = property(module_device)

import yaml
from easydict import EasyDict
from models.bat import BAT
from models.m2track import M2TRACK
from data_loader import KittiTracking, NuScenesTracking
from run_inference import iou3d, box_yaw


def load_ckpt(path):
    STUB=("pytorch_lightning","torchmetrics","nuscenes")
    class _Unpickler(pickle.Unpickler):
        def find_class(self,module,name):
            if module.startswith(STUB): return type(name,(),{"__setstate__":lambda self,s:None,"__init__":lambda self,*a,**k:None})
            return super().find_class(module,name)
    fake=types.SimpleNamespace(Unpickler=_Unpickler,load=pickle.load,loads=pickle.loads,__name__="pickle")
    return torch.load(path,map_location="cpu",weights_only=False,pickle_module=fake)


def kitti_sequence(ds, row):
    cols=["frame","track_id","type","truncated","occluded","alpha","bbox_left","bbox_top","bbox_right","bbox_bottom","height","width","length","x","y","z","rotation_y"]
    root=KITTI_ROOT
    df=pd.read_csv(root/"data_tracking_label_2/training/label_02"/f"{row['scene']}.txt",sep=" ",names=cols)
    g=df[(df.track_id==int(row["track_id"]))&(df.type==row["category"])].sort_values("frame")
    start=int(row["start_frame"]); annos=[r for _,r in g[g.frame>=start].iloc[:int(row["length"])].iterrows()]
    assert len(annos)==int(row["length"])
    return [ds.get_frame(row["scene"],a) for a in annos]


def evaluate(model, sequence, out_path, device, max_frames=None):
    n=len(sequence) if max_frames is None else min(len(sequence),max_frames)
    results={k:[] for k in ["gt","pred","iou","ce","frame_id","pre_ms","network_decode_ms","total_ms"]}
    boxes=[]
    with torch.no_grad():
        for i in range(n):
            frame=sequence[i]; gtbox=frame["3d_bbox"]
            t0=time.perf_counter()
            if i==0:
                boxes.append(gtbox); pre=net=0.0
            else:
                data,ref=model.build_input_dict(sequence,i,boxes)
                if device.startswith("cuda"): torch.cuda.synchronize()
                t1=time.perf_counter(); pre=(t1-t0)*1000
                pred=model.evaluate_one_sample(data,ref_box=ref)
                boxes.append(pred)
                if device.startswith("cuda"): torch.cuda.synchronize()
                net=(time.perf_counter()-t1)*1000
            pred=boxes[-1]
            g=(gtbox.center.copy(),gtbox.wlh.copy(),box_yaw(gtbox)); p=(pred.center.copy(),pred.wlh.copy(),box_yaw(pred))
            results["gt"].append(g);results["pred"].append(p);results["iou"].append(iou3d(g,p));results["ce"].append(float(np.linalg.norm(g[0]-p[0])));results["frame_id"].append(frame["frame_id"])
            results["pre_ms"].append(pre);results["network_decode_ms"].append(net);results["total_ms"].append((time.perf_counter()-t0)*1000)
    np.savez(out_path,**{k:np.array(v,dtype=object) for k,v in results.items()})
    iou=np.asarray(results["iou"],float);ce=np.asarray(results["ce"],float)
    success=float(np.mean([np.mean(iou>=t) for t in np.linspace(0,1,21)]))*100
    precision=float(np.mean([np.mean(ce<=d) for d in np.linspace(0,2,21)]))*100
    return {"frames":n,"success":success,"precision":precision,"mean_iou":float(iou.mean()),"mean_ce":float(ce.mean()),"failure_iou_lt_0_1":int((iou<.1).sum()),"identity_risk_ce_gt_1m":int((ce>1).sum()),"mean_pre_ms_excluding_initial":float(np.mean(results["pre_ms"][1:])) if n>1 else 0,"mean_network_decode_ms_excluding_initial":float(np.mean(results["network_decode_ms"][1:])) if n>1 else 0,"mean_total_ms_excluding_initial":float(np.mean(results["total_ms"][1:])) if n>1 else 0}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--model",choices=["bat","m2track"],required=True);ap.add_argument("--dataset",choices=["kitti","nuscenes"],required=True);ap.add_argument("--category",required=True);ap.add_argument("--device",default="cuda:0");ap.add_argument("--max-tracklets",type=int);ap.add_argument("--max-frames",type=int);ap.add_argument("--only",default="");ap.add_argument("--original-cuda",action="store_true");args=ap.parse_args()
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    if args.original_cuda:
        import original_cuda_runtime
        original_cuda_runtime.enable_open3dsot(env_setup)
    torch.manual_seed(20261209);np.random.seed(20261209)
    manifest=pd.read_csv(DATA_DIR/"manifest_enriched.csv")
    dsname="KITTI" if args.dataset=="kitti" else "nuScenes"
    rows=manifest[(manifest.dataset==dsname)&(manifest.category==args.category)]
    if args.only: rows=rows[rows.tracklet_key==args.only]
    if args.max_tracklets: rows=rows.iloc[:args.max_tracklets]
    if args.model=="bat":
        cfgfile="BAT_Car.yaml" if args.category=="Car" else "BAT_Pedestrian.yaml"
        if args.dataset=="nuscenes": cfgfile="BAT_CAR_NUSCENES.yaml"
        ckpt=f"bat_{'nuscenes' if args.dataset=='nuscenes' else 'kitti'}_{args.category.lower()}.ckpt"
    else:
        cfgfile="M2_Track_nuscene.yaml" if args.dataset=="nuscenes" else "M2_track_kitti.yaml"
        ckpt=f"mmtrack_{'nuscenes' if args.dataset=='nuscenes' else 'kitti'}_{args.category.lower()}.ckpt"
    cfg=EasyDict.wrap(yaml.safe_load((REPO/"cfgs"/cfgfile).read_text(encoding="utf-8")));cfg.category_name=args.category
    model=BAT(cfg) if args.model=="bat" else M2TRACK(cfg)
    state=load_ckpt(REPO/"pretrained_models"/ckpt);state=state.get("state_dict",state)
    missing,unexpected=model.load_state_dict(state,strict=False);print("CKPT",ckpt,"missing",len(missing),"unexpected",len(unexpected),flush=True)
    assert not missing
    model.to(args.device);model.eval()
    if args.dataset=="kitti": ds=KittiTracking(str(KITTI_ROOT),category=args.category)
    else: ds=NuScenesTracking(str(NUSCENES_ROOT),category="vehicle.car")
    nmap={t["instance_token"]:i for i,t in enumerate(ds.tracklets)} if args.dataset=="nuscenes" else {}
    backend="original_cuda" if args.original_cuda else "pytorch_fallback"
    outdir=RESULTS_DIR/f"{args.model}_{args.dataset}_{args.category}_{backend}";outdir.mkdir(parents=True,exist_ok=True)
    summary_path=outdir/"summary.jsonl"
    for _,row in rows.iterrows():
        key=row.tracklet_key;out=outdir/f"{key}.npz"
        if out.exists(): print("SKIP",key,flush=True);continue
        if args.dataset=="kitti": seq=kitti_sequence(ds,row)
        else: seq,_=ds.get_sequence(nmap[row.instance_token])
        print("START",args.model,dsname,args.category,key,len(seq),args.device,flush=True)
        metrics=evaluate(model,seq,out,args.device,args.max_frames)
        record={"method":args.model,"operator_backend":backend,"dataset":dsname,"category":args.category,"tracklet_key":key,"scene":row.scene,"length":int(row.length),"initial_distance_m":float(row.initial_distance_m),"mean_displacement_m":float(row.mean_displacement_m),"max_occlusion_label":int(row.max_occlusion_label),**metrics}
        with summary_path.open("a",encoding="utf-8") as f:f.write(json.dumps(record)+"\n")
        print("DONE",json.dumps(record),flush=True)

if __name__=="__main__":main()
