# -*- coding: utf-8 -*-
"""run_cxtrack: CXTrack(CVPR2023) 官方权重在真实 KITTI 序列上的 CPU 推理 (完全自包含)"""
import os
import sys
import types
import time
import argparse
import numpy as np
import pandas as pd
import paths

ROOT = str(paths.ROOT)
CX_DIR = str(paths.CXTRACK_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# ---------------- 纯 torch _ext 实现 ----------------
def _fps(xyz, npoint):
    B, N, _ = xyz.shape
    device = xyz.device
    idxs = torch.zeros(B, npoint, dtype=torch.int32, device=device)
    dist = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    for i in range(npoint):
        idxs[:, i] = farthest.int()
        new_xyz = xyz.gather(1, farthest.view(B, 1, 1).expand(-1, -1, 3))
        d = torch.sum((xyz - new_xyz) ** 2, dim=-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(dim=1)
    return idxs


def _gather_points(features, idx):
    B, C, N = features.shape
    M = idx.shape[1]
    return features.gather(2, idx.view(B, 1, M).expand(-1, C, -1).long())


def _group_points(features, idx):
    B, C, N = features.shape
    M, S = idx.shape[1], idx.shape[2]
    return features.gather(2, idx.view(B, 1, M * S).expand(-1, C, -1).long()).view(B, C, M, S)


def _three_nn(unknown, known):
    dist = torch.cdist(unknown, known)
    d, idx = dist.topk(3, dim=2, largest=False)
    return d ** 2, idx.int()


def _three_interpolate(features, idx, weight):
    g = _group_points(features, idx.long())
    return (g * weight.unsqueeze(1)).sum(dim=3)


def _ball_query(new_xyz, xyz, radius, nsample):
    """_ext.ball_query(new_xyz, xyz, radius, nsample): 为每个new_xyz在xyz中找半径内nsample个近邻"""
    dist = torch.cdist(new_xyz, xyz)
    dist_sorted, idx_sorted = dist.sort(dim=2)
    B, M, N = dist.shape
    out = torch.zeros(B, M, nsample, dtype=torch.int32, device=xyz.device)
    for_take = torch.minimum((dist_sorted <= radius).sum(dim=2), torch.tensor(nsample, device=xyz.device)).clamp(min=1)
    ar = torch.arange(nsample, device=xyz.device).view(1, 1, -1)
    real = ar < for_take.unsqueeze(-1)
    src = idx_sorted[:, :, :nsample]
    if src.shape[2] < nsample:
        src = torch.cat([src, idx_sorted[:, :, :1].expand(-1, -1, nsample - src.shape[2])], dim=2)
    rep = idx_sorted[:, :, :1].expand(-1, -1, nsample)
    out = torch.where(real, src, rep)
    return out.int()


_ext = types.ModuleType("pointnet2_ops._ext")
_ext.furthest_point_sampling = _fps
_ext.gather_points = _gather_points
_ext.group_points = _group_points
_ext.three_nn = _three_nn
_ext.three_interpolate = _three_interpolate
_ext.ball_query = _ball_query
_ops = types.ModuleType("pointnet2_ops")
_ops._ext = _ext
sys.modules["pointnet2_ops"] = _ops
sys.modules["pointnet2_ops._ext"] = _ext

# ---------------- 纯 torch pytorch3d.ops ----------------
def knn_points(p1, p2, K=1, return_nn=False, **kw):
    dist = torch.cdist(p1, p2)
    d, idx = dist.topk(K, dim=2, largest=False)
    nn_ = _group_points(p2.permute(0, 2, 1).contiguous(), idx.long()).permute(0, 2, 3, 1).contiguous()
    if return_nn:
        return d, idx.long(), nn_
    return d, idx.long(), None


def knn_gather(x, idx, **kw):
    # x: (B, N, C), idx: (B, M, K) -> (B, M, K, C)
    B, N, C = x.shape
    M, K = idx.shape[1], idx.shape[2]
    return x.gather(1, idx.view(B, M * K, 1).expand(-1, -1, C).long()).view(B, M, K, C)


p3d = types.ModuleType("pytorch3d")
p3d.__path__ = []
p3d_ops = types.ModuleType("pytorch3d.ops")
p3d_ops.knn_points = knn_points
p3d_ops.knn_gather = knn_gather
p3d.ops = p3d_ops
sys.modules["pytorch3d"] = p3d
sys.modules["pytorch3d.ops"] = p3d_ops

# ---------------- addict / PL / torchmetrics shim ----------------
class AttrDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)
    def __setattr__(self, k, v):
        self[k] = v


def wrap(d):
    if isinstance(d, dict):
        return AttrDict({k: wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [wrap(v) for v in d]
    return d


addict = types.ModuleType("addict")
addict.Dict = AttrDict
sys.modules["addict"] = addict

pl = types.ModuleType("pytorch_lightning")


class LightningModule(torch.nn.Module):
    def __init__(self, *a, **k):
        super().__init__()
    def save_hyperparameters(self, *a, **k):
        pass
    def log(self, *a, **k):
        pass
    @property
    def device(self):
        return torch.device("cpu")


pl.LightningModule = LightningModule
pl.seed_everything = lambda *a, **k: None
sys.modules["pytorch_lightning"] = pl
sys.modules["pytorch_lightning.callbacks"] = types.ModuleType("pytorch_lightning.callbacks")
sys.modules["pytorch_lightning.loggers"] = types.ModuleType("pytorch_lightning.loggers")
sys.modules["pytorch_lightning.loggers.tensorboard"] = types.ModuleType("pytorch_lightning.loggers.tensorboard")
sys.modules["pytorch_lightning.utilities"] = types.ModuleType("pytorch_lightning.utilities")

tm = types.ModuleType("torchmetrics")


class Metric:
    def __init__(self, *a, **k):
        pass
    def add_state(self, name, default=None, **k):
        setattr(self, name, default)


tm.Metric = Metric
tm.Accuracy = lambda *a, **k: (lambda *x, **y: torch.zeros(2))
sys.modules["torchmetrics"] = tm

pgm = types.ModuleType("pomegranate")
pgm.MultivariateGaussianDistribution = type("MultivariateGaussianDistribution", (), {})
pgm.GeneralMixtureModel = type("GeneralMixtureModel", (), {})
sys.modules["pomegranate"] = pgm

# backbone device 补丁
_bb = os.path.join(CX_DIR, "models", "CXTrack", "backbone.py")
_s = open(_bb, encoding="utf-8").read()
if "device = torch.device('cuda')" in _s:
    open(_bb, "w", encoding="utf-8").write(_s.replace("device = torch.device('cuda')", "device = xyz.device"))
    print("[patch] backbone.py cuda->xyz.device")

sys.path.insert(0, CX_DIR)

import yaml
from pyquaternion import Quaternion
from models.CXTrack.model import CXTrack
from datasets.utils.pcd_utils import (resample_pcd, crop_and_center_pcd,
                                      get_point_to_box_distance, get_pcd_in_box_mask,
                                      get_offset_box)
from datasets.utils.bounding_box import BoundingBox
from datasets.utils.point_cloud import PointCloud
from metrics3d import iou3d


def yaw_of(box):
    R = box.rotation_matrix
    return float(np.arctan2(R[1, 0], R[0, 0]))


def pack_cam(box):
    """camera(rect)坐标框 -> 评估用规范形: BEV=(x,z)平面, 竖直轴=y, 航向绕y轴
    与官方 estimateOverlap(up_axis=[0,-1,0]) 的几何约定一致"""
    R = box.rotation_matrix
    yaw = float(np.arctan2(R[2, 0], R[0, 0]))  # 局部x轴(长边)在(x,z)平面内的方向角
    c = np.array([box.center[0], box.center[2], box.center[1]])  # (x, z, y)
    return (c, np.array(box.wlh), yaw)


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


def load_kitti_sequence_camera(root, scene, track_id, category, max_frames=None):
    """camera(rect)坐标系: 与 KITTIFull(coordinate_mode=camera) 一致"""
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
        center = [anno["x"], anno["y"] - anno["height"] / 2, anno["z"]]
        size = [anno["width"], anno["length"], anno["height"]]
        orient = Quaternion(axis=[0, 1, 0], radians=anno["rotation_y"]) * \
                 Quaternion(axis=[1, 0, 0], radians=np.pi / 2)
        bb = BoundingBox(center, size, orient)
        bin_path = os.path.join(velo_dir, scene, "%06d.bin" % int(anno["frame"]))
        pc = PointCloud(np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).T)
        pc.transform(velo_to_cam)
        frames.append({"pcd": pc, "bbox": bb, "frame_id": int(anno["frame"])})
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


def to_float_tensor(batch):
    out = {}
    for k, v in batch.items():
        t = torch.tensor(v, dtype=torch.float32)
        out[k] = t.unsqueeze(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--category", default="Car")
    ap.add_argument("--tracklet", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.cfg, encoding="utf-8") as f:
        cfg = wrap(yaml.safe_load(f))
    dcfg = cfg.dataset_cfg
    model = CXTrack(cfg.model_cfg, None)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    if missing: print("  ", missing[:6])
    if unexpected: print("  ", unexpected[:6])
    model.eval()

    tk = find_tracklet(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), args.category)[args.tracklet]
    print("tracklet:", tk)
    tracklet = load_kitti_sequence_camera(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), tk[0], tk[1], args.category, args.max_frames)
    print(f"evaluating: {len(tracklet)} frames")

    results = {"gt": [], "pred": [], "iou": [], "ce": [], "frame_id": []}
    pred_bboxes = []
    t0 = time.time()
    with torch.no_grad():
        for frame_id, frame in enumerate(tracklet):
            if frame_id == 0:
                pred_bboxes.append(frame["bbox"])
            else:
                prev_frame = tracklet[frame_id - 1]
                ref_bbox = pred_bboxes[-1]
                search_pcd = crop_and_center_pcd(frame["pcd"], ref_bbox,
                                                 offset=dcfg.search_offset, offset2=dcfg.search_offset2,
                                                 scale=dcfg.search_scale)
                template_pcd, template_bbox_ref = crop_and_center_pcd(
                    prev_frame["pcd"], ref_bbox, offset=dcfg.template_offset,
                    offset2=dcfg.template_offset2, scale=dcfg.template_scale, return_box=True)
                search_pcd = resample_pcd(search_pcd, dcfg.search_npts, is_training=False)
                template_pcd = resample_pcd(template_pcd, dcfg.template_npts, is_training=False)
                template_bc_ref = get_point_to_box_distance(template_pcd, template_bbox_ref)
                template_mask_ref = get_pcd_in_box_mask(template_pcd, template_bbox_ref, scale=1.25).astype("float32")
                if frame_id != 1:
                    template_mask_ref[template_mask_ref == 0] = 0.2
                    template_mask_ref[template_mask_ref == 1] = 0.8
                search_mask_ref = np.ones([search_pcd.points.shape[1], ]) * 0.5
                search_bc_ref = np.zeros([search_pcd.points.shape[1], 9])
                batch = dict(search_pcd=search_pcd.points.T, template_pcd=template_pcd.points.T,
                             template_bc_ref=template_bc_ref, search_bc_ref=search_bc_ref,
                             template_mask_ref=template_mask_ref, search_mask_ref=search_mask_ref)
                pred = model(to_float_tensor(batch))
                estimation_bbox = pred["refined_bboxes"]
                estimation_bbox[:, :, 4] = torch.sigmoid(estimation_bbox[:, :, 4])
                est = estimation_bbox.squeeze(0).cpu().numpy()
                est[np.isnan(est)] = -1e6
                best = est[:, 4].argmax()
                bbox = get_offset_box(ref_bbox, est[best, 0:4],
                                      use_z=dcfg.eval_cfg.use_z, is_training=False)
                pred_bboxes.append(bbox)
            this_bb = frame["bbox"]
            pred_bb = pred_bboxes[-1]
            g = pack_cam(this_bb)
            p = pack_cam(pred_bb)
            results["gt"].append(g)
            results["pred"].append(p)
            results["iou"].append(iou3d(g, p))
            results["ce"].append(float(np.linalg.norm(g[0] - p[0])))
            results["frame_id"].append(frame["frame_id"])
            if (frame_id + 1) % 10 == 0 or frame_id == len(tracklet) - 1:
                np.savez(args.out, **{k: np.array(v, dtype=object) for k, v in results.items()})
            if time.time() - t0 > 250:
                np.savez(args.out, **{k: np.array(v, dtype=object) for k, v in results.items()})
                print(f"[pause] {frame_id+1}/{len(tracklet)}")
                return
    ious = np.array(results["iou"], dtype=float)
    ces = np.array(results["ce"], dtype=float)
    succ = float(np.mean([np.mean(ious >= t) for t in np.linspace(0, 1, 21)])) * 100
    prec = float(np.mean([np.mean(ces <= d) for d in np.linspace(0, 2, 21)])) * 100
    print(f"[done] cxtrack-kitti-{args.category}-tk{args.tracklet}: {len(tracklet)}f | Success={succ:.1f} Precision={prec:.1f} | meanIoU={ious.mean():.3f} meanCE={ces.mean():.3f}")


if __name__ == "__main__":
    main()
