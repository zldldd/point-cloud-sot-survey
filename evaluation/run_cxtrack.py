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
import run_cxtrack as base
from models.CXTrack.model import CXTrack
from datasets.utils.pcd_utils import resample_pcd,crop_and_center_pcd,get_point_to_box_distance,get_pcd_in_box_mask,get_offset_box
from metrics3d import iou3d

def tensors(batch,device):return {k:torch.tensor(v,dtype=torch.float32,device=device).unsqueeze(0) for k,v in batch.items()}
def evaluate(model,cfg,seq,out,device,max_frames=None):
    n=len(seq) if max_frames is None else min(len(seq),max_frames);d=cfg.dataset_cfg;boxes=[]
    res={k:[] for k in ["gt","pred","iou","ce","frame_id","pre_ms","network_decode_ms","total_ms"]}
    with torch.no_grad():
        for i in range(n):
            frame=seq[i];gt=frame["bbox"];t0=time.perf_counter()
            if i==0:boxes.append(gt);pre=net=0.0
            else:
                prev=seq[i-1];ref=boxes[-1]
                search=crop_and_center_pcd(frame["pcd"],ref,offset=d.search_offset,offset2=d.search_offset2,scale=d.search_scale)
                templ,tbox=crop_and_center_pcd(prev["pcd"],ref,offset=d.template_offset,offset2=d.template_offset2,scale=d.template_scale,return_box=True)
                search=resample_pcd(search,d.search_npts,is_training=False);templ=resample_pcd(templ,d.template_npts,is_training=False)
                tbc=get_point_to_box_distance(templ,tbox);tmask=get_pcd_in_box_mask(templ,tbox,scale=1.25).astype("float32")
                if i!=1:tmask[tmask==0]=.2;tmask[tmask==1]=.8
                batch=dict(search_pcd=search.points.T,template_pcd=templ.points.T,template_bc_ref=tbc,search_bc_ref=np.zeros([search.points.shape[1],9]),template_mask_ref=tmask,search_mask_ref=np.ones([search.points.shape[1]])*.5)
                batch=tensors(batch,device);torch.cuda.synchronize() if device.startswith("cuda") else None;t1=time.perf_counter();pre=(t1-t0)*1000
                pred=model(batch);estboxes=pred["refined_bboxes"];estboxes[:,:,4]=torch.sigmoid(estboxes[:,:,4]);est=estboxes.squeeze(0).cpu().numpy();est[np.isnan(est)]=-1e6;best=est[:,4].argmax();boxes.append(get_offset_box(ref,est[best,:4],use_z=d.eval_cfg.use_z,is_training=False))
                torch.cuda.synchronize() if device.startswith("cuda") else None;net=(time.perf_counter()-t1)*1000
            pred=boxes[-1];g=base.pack_cam(gt);p=base.pack_cam(pred);res["gt"].append(g);res["pred"].append(p);res["iou"].append(iou3d(g,p));res["ce"].append(float(np.linalg.norm(g[0]-p[0])));res["frame_id"].append(frame["frame_id"]);res["pre_ms"].append(pre);res["network_decode_ms"].append(net);res["total_ms"].append((time.perf_counter()-t0)*1000)
    np.savez(out,**{k:np.array(v,dtype=object) for k,v in res.items()});iou=np.asarray(res["iou"],float);ce=np.asarray(res["ce"],float)
    return {"frames":n,"success":float(np.mean([np.mean(iou>=t) for t in np.linspace(0,1,21)]))*100,"precision":float(np.mean([np.mean(ce<=x) for x in np.linspace(0,2,21)]))*100,"mean_iou":float(iou.mean()),"mean_ce":float(ce.mean()),"failure_iou_lt_0_1":int((iou<.1).sum()),"identity_risk_ce_gt_1m":int((ce>1).sum()),"mean_pre_ms_excluding_initial":float(np.mean(res["pre_ms"][1:])) if n>1 else 0,"mean_network_decode_ms_excluding_initial":float(np.mean(res["network_decode_ms"][1:])) if n>1 else 0,"mean_total_ms_excluding_initial":float(np.mean(res["total_ms"][1:])) if n>1 else 0}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--category",required=True);ap.add_argument("--device",default="cuda:0");ap.add_argument("--max-tracklets",type=int);ap.add_argument("--max-frames",type=int);ap.add_argument("--only",default="");ap.add_argument("--original-cuda",action="store_true");args=ap.parse_args()
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    if args.original_cuda:
        import original_cuda_runtime
        original_cuda_runtime.enable_pointnet_ops()
    repo=EXTERNAL_DIR/"/cxtrack3d-main";cfg=base.wrap(yaml.safe_load((repo/"configs"/f"cxtrack_kitti_{args.category.lower()}_cfg.yaml").read_text(encoding="utf-8")));model=CXTrack(cfg.model_cfg,None)
    ckpt=next((repo/"pretrained").glob(f"cxtrack_kitti_{args.category.lower()}_*.ckpt"));sd=torch.load(ckpt,map_location="cpu",weights_only=False);sd=sd.get("state_dict",sd);sd={k[6:] if k.startswith("model.") else k:v for k,v in sd.items()};missing,unexpected=model.load_state_dict(sd,strict=False);print("CKPT",ckpt,"missing",len(missing),"unexpected",len(unexpected),flush=True);assert not missing
    model.to(args.device);model.eval();manifest=pd.read_csv(DATA_DIR/"manifest_enriched.csv");rows=manifest[(manifest.dataset=="KITTI")&(manifest.category==args.category)]
    if args.only:rows=rows[rows.tracklet_key==args.only]
    if args.max_tracklets:rows=rows.iloc[:args.max_tracklets]
    backend="original_cuda" if args.original_cuda else "pytorch_fallback"
    outdir=RESULTS_DIR/f"cxtrack_kitti_{args.category}_{backend}";outdir.mkdir(parents=True,exist_ok=True)
    for _,row in rows.iterrows():
        key=row.tracklet_key;out=outdir/f"{key}.npz"
        if out.exists():print("SKIP",key,flush=True);continue
        seq=base.load_kitti_sequence_camera(str(KITTI_ROOT),row.scene,int(row.track_id),args.category);seq=[f for f in seq if f["frame_id"]>=int(row.start_frame)][:int(row.length)]
        torch.manual_seed(1);np.random.seed(1);print("START CXTrack",key,len(seq),args.device,flush=True)
        met=evaluate(model,cfg,seq,out,args.device,args.max_frames);rec={"method":"cxtrack","operator_backend":backend,"dataset":"KITTI","category":args.category,"tracklet_key":key,"scene":row.scene,"length":int(row.length),"initial_distance_m":float(row.initial_distance_m),"mean_displacement_m":float(row.mean_displacement_m),"max_occlusion_label":int(row.max_occlusion_label),**met}
        with (outdir/"summary.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(rec)+"\n")
        print("DONE",json.dumps(rec),flush=True)
if __name__=="__main__":main()
