from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import yaml

from project_paths import ROOT, EXTERNAL_DIR, QUALITATIVE_DIR, DATA_DIR, RESULTS_DIR, KITTI_ROOT, NUSCENES_ROOT, NUSCENES_METADATA
sys.path.insert(0, str(QUALITATIVE_DIR))
import run_trackany as base
from models.TrackAny.model import TrackAny
from datasets.utils.pcd_utils import resample_pcd,crop_and_center_pcd,get_point_to_box_distance,get_pcd_in_box_mask,get_offset_box
from metrics3d import iou3d

def evaluate(model,cfg,seq,out,device,pack,max_frames=None):
    n=len(seq) if max_frames is None else min(len(seq),max_frames);d=cfg.dataset_cfg;boxes=[];last=np.array([0.,0.,0.,0.]);lwh=whl=None
    res={k:[] for k in ["gt","pred","iou","ce","frame_id","pre_ms","network_decode_ms","total_ms"]}
    with torch.no_grad():
        for i in range(n):
            frame=seq[i];t0=time.perf_counter();prev_id=max(i-1,0)
            if i==0:
                bb=frame["bbox"];lwh=np.array([bb.wlh[1],bb.wlh[0],bb.wlh[2]]);whl=np.array([bb.wlh[0],bb.wlh[2],bb.wlh[1]])
            else:bb=boxes[-1]
            pcd=crop_and_center_pcd(frame["pcd"],bb,offset=d.frame_offset,offset2=d.frame_offset2,scale=d.frame_scale)
            templ,tbox=crop_and_center_pcd(seq[prev_id]["pcd"],bb,offset=d.frame_offset,offset2=d.frame_offset2,scale=d.frame_scale,return_box=True)
            if i==0:boxes.append(frame["bbox"]);pre=net=0.0
            elif pcd.nbr_points()<=1:
                boxes.append(get_offset_box(boxes[-1],last,use_z=d.eval_cfg.use_z,is_training=False));pre=net=0.0
            else:
                pcd,_=resample_pcd(pcd,d.frame_npts,return_idx=True,is_training=False);templ,_=resample_pcd(templ,d.frame_npts,return_idx=True,is_training=False)
                smask=np.ones([pcd.points.shape[1]])*.5;sbc=np.zeros([pcd.points.shape[1],9]);tmask=get_pcd_in_box_mask(templ,tbox,scale=1.25).astype("float32");tbc=get_point_to_box_distance(templ,tbox)
                if i!=1:tmask[tmask==0]=.2;tmask[tmask==1]=.8
                mask=torch.cat([torch.tensor(tmask).unsqueeze(0).unsqueeze(1),torch.tensor(smask).unsqueeze(0).unsqueeze(1)],dim=1).to(device)
                bc=torch.cat([torch.tensor(tbc).unsqueeze(0).unsqueeze(1),torch.tensor(sbc).unsqueeze(0).unsqueeze(1)],dim=1).float().to(device)
                pcs=torch.cat([torch.tensor(templ.points.T,dtype=torch.float32,device=device).unsqueeze(0).unsqueeze(0),torch.tensor(pcd.points.T,dtype=torch.float32,device=device).unsqueeze(0).unsqueeze(0)],dim=1)
                torch.cuda.synchronize() if device.startswith("cuda") else None;t1=time.perf_counter();pre=(t1-t0)*1000
                embed=model(dict(pcds=pcs,mask_refs=mask,bc_refs=bc,cls_token=None),mode="embed")
                loc=model(dict(geo_feat=embed["feats"],mask_feat=embed["mask_feat"],xyz=embed["xyzs"][:,1,:,:],lwh=torch.tensor(lwh,dtype=torch.float32,device=device).unsqueeze(0),whl=torch.tensor(whl,dtype=torch.float32,device=device).unsqueeze(0)),mode="localize")
                bp=loc["bboxes_pred"].squeeze(0).cpu().numpy();bp[np.isnan(bp)]=-1e6;best=bp[:,4].argmax();bcbox=bp[best,:4]
                if torch.max(loc["mask_pred"].sigmoid())<cfg.missing_threshold:boxes.append(get_offset_box(boxes[-1],last,use_z=d.eval_cfg.use_z,is_training=False))
                else:boxes.append(get_offset_box(boxes[-1],bcbox,use_z=d.eval_cfg.use_z,is_training=False));last=bcbox
                torch.cuda.synchronize() if device.startswith("cuda") else None;net=(time.perf_counter()-t1)*1000
            pred=boxes[-1];gt=frame["bbox"];g=pack(gt);p=pack(pred);res["gt"].append(g);res["pred"].append(p);res["iou"].append(iou3d(g,p));res["ce"].append(float(np.linalg.norm(g[0]-p[0])));res["frame_id"].append(frame["frame_id"]);res["pre_ms"].append(pre);res["network_decode_ms"].append(net);res["total_ms"].append((time.perf_counter()-t0)*1000)
    np.savez(out,**{k:np.array(v,dtype=object) for k,v in res.items()});iou=np.asarray(res["iou"],float);ce=np.asarray(res["ce"],float)
    return {"frames":n,"success":float(np.mean([np.mean(iou>=t) for t in np.linspace(0,1,21)]))*100,"precision":float(np.mean([np.mean(ce<=x) for x in np.linspace(0,2,21)]))*100,"mean_iou":float(iou.mean()),"mean_ce":float(ce.mean()),"failure_iou_lt_0_1":int((iou<.1).sum()),"identity_risk_ce_gt_1m":int((ce>1).sum()),"mean_pre_ms_excluding_initial":float(np.mean(res["pre_ms"][1:])) if n>1 else 0,"mean_network_decode_ms_excluding_initial":float(np.mean(res["network_decode_ms"][1:])) if n>1 else 0,"mean_total_ms_excluding_initial":float(np.mean(res["total_ms"][1:])) if n>1 else 0}
def load_with_retry(loader,*args,attempts=90):
    for attempt in range(attempts):
        try:return loader(*args)
        except OSError as exc:
            print('DATA_RETRY',attempt+1,str(exc),flush=True);time.sleep(5)
    raise RuntimeError('Dataset remained unavailable after retries')

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--dataset",choices=["kitti","nuscenes"],required=True);ap.add_argument("--category",default="");ap.add_argument("--device",default="cuda:1");ap.add_argument("--max-tracklets",type=int);ap.add_argument("--max-frames",type=int);ap.add_argument("--original-cuda",action="store_true");args=ap.parse_args()
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    if args.original_cuda:
        import original_cuda_runtime
        original_cuda_runtime.enable_pointnet_ops()
    repo=EXTERNAL_DIR/"/TrackAny3D-master";cfgname="trackany_kitti_all_cfg.yaml" if args.dataset=="kitti" else "trackany_nuscenes_kitti_all_cfg.yaml";cfg=base.wrap(yaml.safe_load((repo/"configs"/cfgname).read_text(encoding="utf-8")));model=TrackAny(cfg.model_cfg,None)
    ckpt=EXTERNAL_DIR/"/trackany_ckpt"/("kitti.ckpt" if args.dataset=="kitti" else "nuscenes.ckpt");sd=torch.load(ckpt,map_location="cpu",weights_only=False);sd=sd.get("state_dict",sd);sd={k[6:] if k.startswith("model.") else k:v for k,v in sd.items()};missing,unexpected=model.load_state_dict(sd,strict=False);print("CKPT",ckpt,"missing",len(missing),"unexpected",len(unexpected),flush=True);assert not missing
    model.to(args.device);model.eval();manifest=pd.read_csv(DATA_DIR/"manifest_enriched.csv");dsname="KITTI" if args.dataset=="kitti" else "nuScenes";rows=manifest[manifest.dataset==dsname]
    if args.category:rows=rows[rows.category==args.category]
    if args.max_tracklets:rows=rows.iloc[:args.max_tracklets]
    backend="original_cuda" if args.original_cuda else "pytorch_fallback"
    outdir=RESULTS_DIR/f"trackany_{args.dataset}_all_{backend}";outdir.mkdir(parents=True,exist_ok=True)
    token_index={}
    if args.dataset=="nuscenes":
        js=lambda n:json.loads((NUSCENES_METADATA/f"{n}.json").read_text());amap={a["token"]:a for a in js("sample_annotation")};cmap={c["token"]:c["name"] for c in js("category")}
        idx=0
        for inst in js("instance"):
            if cmap[inst["category_token"]]!="vehicle.car":continue
            n=0;t=inst["first_annotation_token"]
            while t:n+=1;t=amap[t]["next"]
            if n>=5:token_index[inst["token"]]=idx;idx+=1
    for _,row in rows.iterrows():
        key=row.tracklet_key;out=outdir/f"{row.category}_{key}.npz"
        if out.exists():print("SKIP",key,flush=True);continue
        if args.dataset=="kitti":
            seq=load_with_retry(base.load_kitti_sequence_camera,str(KITTI_ROOT),row.scene,int(row.track_id),row.category);seq=[f for f in seq if f["frame_id"]>=int(row.start_frame)][:int(row.length)];pack=base.pack_cam
        else:seq=load_with_retry(base.load_nusc_sequence,str(NUSCENES_ROOT),token_index[row.instance_token]);pack=base.pack_zup
        torch.manual_seed(1);np.random.seed(1);print("START TrackAny",row.category,key,len(seq),args.device,flush=True)
        met=evaluate(model,cfg,seq,out,args.device,pack,args.max_frames);rec={"method":"trackany","operator_backend":backend,"dataset":dsname,"category":row.category,"tracklet_key":key,"scene":row.scene,"length":int(row.length),"initial_distance_m":float(row.initial_distance_m),"mean_displacement_m":float(row.mean_displacement_m),"max_occlusion_label":int(row.max_occlusion_label),**met}
        with (outdir/"summary.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(rec)+"\n")
        print("DONE",json.dumps(rec),flush=True)
if __name__=="__main__":main()
