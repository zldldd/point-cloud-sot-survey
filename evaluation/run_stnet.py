from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import torch

from project_paths import ROOT, EXTERNAL_DIR, QUALITATIVE_DIR, DATA_DIR, RESULTS_DIR, KITTI_ROOT, NUSCENES_ROOT, NUSCENES_METADATA
sys.path.insert(0, str(QUALITATIVE_DIR))
import run_stnet as base
from modules.stnet import STNet_Tracking
from utils import kitti_utils
from utils.decode import mot_decode
from metrics3d import iou3d


def evaluate(model,opts,seq,out,device,category,max_frames=None):
    n=len(seq) if max_frames is None else min(len(seq),max_frames);boxes=[]
    res={k:[] for k in ["gt","pred","iou","ce","frame_id","pre_ms","network_decode_ms","total_ms"]}
    extents=np.array([-5.6,5.6,-3.6,3.6,-2.4,2.4]).reshape(3,2)
    with torch.no_grad():
        for i in range(n):
            frame=seq[i];gt=frame["3d_bbox"];t0=time.perf_counter()
            if i==0:boxes.append(gt);pre=net=0.0
            else:
                prev=boxes[-1]
                target=kitti_utils.cropAndCenterPC(frame["pc"],prev,offset=np.array([2,2,1]),scale=1.25,limit_area=extents)
                template=kitti_utils.getModel([seq[0]["pc"],seq[i-1]["pc"]],[boxes[0],boxes[i-1]],scale=1.25)
                tp=kitti_utils.subsamplePC(target.points,1024).unsqueeze(0).to(device)
                mp=kitti_utils.subsamplePC(np.array(template.points,dtype=np.float32),512).unsqueeze(0).to(device)
                torch.cuda.synchronize() if device.startswith("cuda") else None;t1=time.perf_counter();pre=(t1-t0)*1000
                hm,loc,z=model(mp,tp);dec=mot_decode(hm.sigmoid_(),loc,z,K=1).squeeze(0).cpu().numpy();dec[:,:2]=(dec[:,:2]+opts.min_img_coord)*opts.xy_size
                boxes.append(kitti_utils.getOffsetBBtest(prev,dec[0][:4],category=category))
                torch.cuda.synchronize() if device.startswith("cuda") else None;net=(time.perf_counter()-t1)*1000
            pred=boxes[-1];g=(gt.center.copy(),gt.wlh.copy(),base.yaw_of(gt));p=(pred.center.copy(),pred.wlh.copy(),base.yaw_of(pred))
            res["gt"].append(g);res["pred"].append(p);res["iou"].append(iou3d(g,p));res["ce"].append(float(np.linalg.norm(g[0]-p[0])));res["frame_id"].append(frame["frame_id"]);res["pre_ms"].append(pre);res["network_decode_ms"].append(net);res["total_ms"].append((time.perf_counter()-t0)*1000)
    np.savez(out,**{k:np.array(v,dtype=object) for k,v in res.items()});ious=np.asarray(res["iou"],float);ces=np.asarray(res["ce"],float)
    return {"frames":n,"success":float(np.mean([np.mean(ious>=t) for t in np.linspace(0,1,21)]))*100,"precision":float(np.mean([np.mean(ces<=d) for d in np.linspace(0,2,21)]))*100,"mean_iou":float(ious.mean()),"mean_ce":float(ces.mean()),"failure_iou_lt_0_1":int((ious<.1).sum()),"identity_risk_ce_gt_1m":int((ces>1).sum()),"mean_pre_ms_excluding_initial":float(np.mean(res["pre_ms"][1:])) if n>1 else 0,"mean_network_decode_ms_excluding_initial":float(np.mean(res["network_decode_ms"][1:])) if n>1 else 0,"mean_total_ms_excluding_initial":float(np.mean(res["total_ms"][1:])) if n>1 else 0}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--category",required=True);ap.add_argument("--device",default="cuda:1");ap.add_argument("--max-tracklets",type=int);ap.add_argument("--max-frames",type=int);ap.add_argument("--only",default="");ap.add_argument("--original-cuda",action="store_true");args=ap.parse_args()
    if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
    if args.original_cuda:
        import original_cuda_runtime
        original_cuda_runtime.enable_stnet_voxel()
    opts=base.build_opts();opts.voxel_size=opts.voxel_size.to(args.device);opts.scene_ground=opts.scene_ground.to(args.device)
    model=STNet_Tracking(opts);ckpt=EXTERNAL_DIR/"/STNet-main/results"/f"kitti_{args.category.lower()}"/"netR_30.pth";sd=torch.load(ckpt,map_location="cpu",weights_only=True);sd={k[7:] if k.startswith("module.") else k:v for k,v in sd.items()};missing,unexpected=model.load_state_dict(sd,strict=False);print("CKPT",ckpt,"missing",len(missing),"unexpected",len(unexpected),flush=True);assert not missing
    model.to(args.device);model.eval()
    manifest=pd.read_csv(DATA_DIR/"manifest_enriched.csv");rows=manifest[(manifest.dataset=="KITTI")&(manifest.category==args.category)]
    if args.only:rows=rows[rows.tracklet_key==args.only]
    if args.max_tracklets:rows=rows.iloc[:args.max_tracklets]
    backend="original_cuda" if args.original_cuda else "pytorch_fallback"
    outdir=RESULTS_DIR/f"stnet_kitti_{args.category}_{backend}";outdir.mkdir(parents=True,exist_ok=True)
    for _,row in rows.iterrows():
        key=row.tracklet_key;out=outdir/f"{key}.npz"
        if out.exists():print("SKIP",key,flush=True);continue
        seq=base.load_kitti_sequence(str(KITTI_ROOT),row.scene,int(row.track_id),args.category);seq=[f for f in seq if f["frame_id"]>=int(row.start_frame)][:int(row.length)]
        torch.manual_seed(1);np.random.seed(1);print("START STNet",key,len(seq),args.device,flush=True)
        met=evaluate(model,opts,seq,out,args.device,args.category,args.max_frames)
        rec={"method":"stnet","operator_backend":backend,"dataset":"KITTI","category":args.category,"tracklet_key":key,"scene":row.scene,"length":int(row.length),"initial_distance_m":float(row.initial_distance_m),"mean_displacement_m":float(row.mean_displacement_m),"max_occlusion_label":int(row.max_occlusion_label),**met}
        with (outdir/"summary.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(rec)+"\n")
        print("DONE",json.dumps(rec),flush=True)
if __name__=="__main__":main()
