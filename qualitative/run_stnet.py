# -*- coding: utf-8 -*-
"""run_stnet: STNet(ECCV2022) 官方权重在真实 KITTI 序列上的 CPU 推理 (完全自包含)"""
import os
import sys
import types
import time
import argparse
import numpy as np
import pandas as pd
import paths

ROOT = str(paths.ROOT)
STNET_DIR = str(paths.STNET_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch


def favg_voxelize(features, voxel_indices, X, Y, Z):
    B, C, N = features.shape
    vi = voxel_indices.long()
    device = features.device
    out = torch.zeros(B, C, X, Y, Z, device=device, dtype=features.dtype)
    cnt = torch.zeros(B, 1, X, Y, Z, device=device, dtype=features.dtype)
    valid = (vi[:, 0] >= 0) & (vi[:, 0] < X) & (vi[:, 1] >= 0) & (vi[:, 1] < Y) & (vi[:, 2] >= 0) & (vi[:, 2] < Z)
    flat = (vi[:, 0] * (Y * Z) + vi[:, 1] * Z + vi[:, 2]).clamp(min=0)
    fmask = valid.unsqueeze(1).float()
    out.view(B, C, -1).scatter_add_(2, flat.unsqueeze(1).expand(-1, C, -1), features * fmask)
    cnt.view(B, 1, -1).scatter_add_(2, flat.unsqueeze(1), fmask)
    return out / cnt.clamp(min=1.0)


sys.modules["modules.voxel_utils.functional.backend"] = types.ModuleType("modules.voxel_utils.functional.backend")
fake_fvox = types.ModuleType("modules.voxel_utils.functional.voxelization")
fake_fvox.avg_voxelize = favg_voxelize
fake_fvox.favg_voxelize = favg_voxelize
sys.modules["modules.voxel_utils.functional.voxelization"] = fake_fvox
sys.path.insert(0, STNET_DIR)

from pyquaternion import Quaternion
from modules.stnet import STNet_Tracking
from utils import kitti_utils
from utils.decode import mot_decode
from utils.data_classes import PointCloud as SPointCloud, BoundingBox as SBox
from metrics3d import iou3d


def yaw_of(box):
    R = box.rotation_matrix
    return float(np.arctan2(R[1, 0], R[0, 0]))


# ---------------- KITTI 序列加载(与官方协议一致的框构造) ----------------
def read_calib(filepath):
    data = {}
    with open(filepath, "r") as f:
        for line in f.readlines():
            values = line.split()
            try:
                data[values[0]] = np.array([float(x) for x in values[1:]]).reshape(3, 4)
            except ValueError:
                pass
    return data


def load_kitti_sequence(root, scene, track_id, category, max_frames=None):
    velo_dir = os.path.join(root, "data_tracking_velodyne", "training", "velodyne")
    label_dir = os.path.join(root, "data_tracking_label_2", "training", "label_02")
    calib_dir = os.path.join(root, "data_tracking_calib", "training", "calib")
    calib = read_calib(os.path.join(calib_dir, scene + ".txt"))
    velo_to_cam = np.vstack((calib["Tr_velo_cam"], np.array([0, 0, 0, 1])))
    df = pd.read_csv(os.path.join(label_dir, scene + ".txt"), sep=" ",
                     names=["frame", "track_id", "type", "truncated", "occluded", "alpha",
                            "bbox_left", "bbox_top", "bbox_right", "bbox_bottom",
                            "height", "width", "length", "x", "y", "z", "rotation_y"])
    df = df[(df["type"] == category) & (df["track_id"] == track_id)].sort_values("frame")
    frames = []
    for _, anno in df.iterrows():
        c_cam = np.array([anno["x"], anno["y"] - anno["height"] / 2, anno["z"], 1])
        c_velo = np.dot(np.linalg.inv(velo_to_cam), c_cam)[:3]
        orient = Quaternion(axis=[0, 0, -1], radians=anno["rotation_y"]) * Quaternion(axis=[0, 0, -1], degrees=90)
        bb = SBox(c_velo, [anno["width"], anno["length"], anno["height"]], orient)
        bin_path = os.path.join(velo_dir, scene, "%06d.bin" % int(anno["frame"]))
        pc = SPointCloud(np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).T)
        frames.append({"pc": pc, "3d_bbox": bb, "frame_id": int(anno["frame"])})
        if max_frames and len(frames) >= max_frames:
            break
    return frames


def find_tracklet(root, category, scenes=("0019", "0020")):
    label_dir = os.path.join(root, "data_tracking_label_2", "training", "label_02")
    items = []
    for scene in scenes:
        df = pd.read_csv(os.path.join(label_dir, scene + ".txt"), sep=" ",
                         names=["frame", "track_id", "type", "truncated", "occluded", "alpha",
                                "bbox_left", "bbox_top", "bbox_right", "bbox_bottom",
                                "height", "width", "length", "x", "y", "z", "rotation_y"])
        df = df[df["type"] == category]
        for tid in df.track_id.unique():
            n = len(df[df["track_id"] == tid])
            items.append((scene, int(tid), n))
    items.sort(key=lambda x: -x[2])
    return items


class Opts:
    pass


def build_opts():
    o = Opts()
    o.n_input_feats = 0
    o.use_xyz = True
    o.feat_emb = 32
    o.iters = 2
    o.knn_num = 48
    o.mode = True
    o.voxel_size = torch.tensor([0.3, 0.3, 0.3])
    o.voxel_area = [38, 24, 16]
    o.scene_ground = torch.tensor([-5.6, -3.6, -2.4])
    o.min_img_coord = np.floor(np.array([-5.6, -3.6]) / 0.3)
    o.xy_size = np.array([0.3, 0.3])
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--category", default="Car")
    ap.add_argument("--tracklet", type=int, default=25)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    opts = build_opts()
    torch.manual_seed(1)
    np.random.seed(1)
    model = STNet_Tracking(opts)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd2 = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd2, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    if missing: print("  ", missing[:6])
    if unexpected: print("  ", unexpected[:6])
    model.eval()

    tk = find_tracklet(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), args.category)[args.tracklet]
    print("tracklet:", tk)
    sequence = load_kitti_sequence(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), tk[0], tk[1], args.category, args.max_frames)
    print(f"evaluating: scene={tk[0]} tid={tk[1]}, {len(sequence)} frames")

    area_extents = np.array([-5.6, 5.6, -3.6, 3.6, -2.4, 2.4]).reshape(3, 2)
    results = {"gt": [], "pred": [], "iou": [], "ce": [], "frame_id": []}
    results_bbs = []
    t0 = time.time()
    with torch.no_grad():
        for i, frame in enumerate(sequence):
            this_bb = frame["3d_bbox"]
            if i == 0:
                results_bbs.append(this_bb)
            else:
                pre_bb = results_bbs[-1]
                target_pc = kitti_utils.cropAndCenterPC(frame["pc"], pre_bb,
                                                        offset=np.array([2, 2, 1]), scale=1.25,
                                                        limit_area=area_extents)
                model_pc = kitti_utils.getModel([sequence[0]["pc"], sequence[i - 1]["pc"]],
                                                [results_bbs[0], results_bbs[i - 1]], scale=1.25)
                target_pts = kitti_utils.subsamplePC(target_pc.points, 1024)
                model_pts = kitti_utils.subsamplePC(np.array(model_pc.points, dtype=np.float32), 512)
                pred_hm, pred_loc, pred_z = model(model_pts.unsqueeze(0), target_pts.unsqueeze(0))
                hm = pred_hm.sigmoid_()
                dec = mot_decode(hm, pred_loc, pred_z, K=1).squeeze(0).cpu().numpy()
                dec[:, :2] = (dec[:, :2] + opts.min_img_coord) * opts.xy_size
                box = kitti_utils.getOffsetBBtest(pre_bb, dec[0][:4], category=args.category)
                results_bbs.append(box)
            pred_bb = results_bbs[-1]
            g = (this_bb.center.copy(), this_bb.wlh.copy(), yaw_of(this_bb))
            p = (pred_bb.center.copy(), pred_bb.wlh.copy(), yaw_of(pred_bb))
            results["gt"].append(g)
            results["pred"].append(p)
            results["iou"].append(iou3d(g, p))
            results["ce"].append(float(np.linalg.norm(g[0] - p[0])))
            results["frame_id"].append(frame["frame_id"])
            if (i + 1) % 10 == 0 or i == len(sequence) - 1:
                np.savez(args.out, **{k: np.array(v, dtype=object) for k, v in results.items()})
            if time.time() - t0 > 250:
                np.savez(args.out, **{k: np.array(v, dtype=object) for k, v in results.items()})
                print(f"[pause] {i+1}/{len(sequence)}")
                return
    ious = np.array(results["iou"], dtype=float)
    ces = np.array(results["ce"], dtype=float)
    succ = float(np.mean([np.mean(ious >= t) for t in np.linspace(0, 1, 21)])) * 100
    prec = float(np.mean([np.mean(ces <= d) for d in np.linspace(0, 2, 21)])) * 100
    print(f"[done] stnet-kitti-{args.category}-tk{args.tracklet}: {len(sequence)}f | Success={succ:.1f} Precision={prec:.1f} | meanIoU={ious.mean():.3f} meanCE={ces.mean():.3f}")


if __name__ == "__main__":
    main()
