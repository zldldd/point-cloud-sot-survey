# -*- coding: utf-8 -*-
"""run_trackany: TrackAny3D(ICCV2025) 官方权重在真实 KITTI 序列上的 CPU 推理 (完全自包含)"""
import os
import sys
import types
import time
import argparse
import numpy as np
import pandas as pd
import paths

ROOT = str(paths.ROOT)
TA_DIR = str(paths.TRACKANY3D_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# ---------------- pointnet2_ops.pointnet2_utils (erikwijmans API) ----------------
def furthest_point_sample(xyz, npoint):
    B, N, _ = xyz.shape
    device = xyz.device
    idxs = torch.zeros(B, npoint, dtype=torch.long, device=device)
    dist = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    for i in range(npoint):
        idxs[:, i] = farthest
        new_xyz = xyz.gather(1, farthest.view(B, 1, 1).expand(-1, -1, 3))
        d = torch.sum((xyz - new_xyz) ** 2, dim=-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(dim=1)
    return idxs


def gather_operation(features, idx):
    B, C, N = features.shape
    M = idx.shape[1]
    return features.gather(2, idx.view(B, 1, M).expand(-1, C, -1).long())


def grouping_operation(features, idx):
    B, C, N = features.shape
    M, S = idx.shape[1], idx.shape[2]
    return features.gather(2, idx.view(B, 1, M * S).expand(-1, C, -1).long()).view(B, C, M, S)


def ball_query(radius, nsample, xyz, new_xyz):
    dist = torch.cdist(new_xyz, xyz)
    dist_sorted, idx_sorted = dist.sort(dim=2)
    B, M, N = dist.shape
    nsample = min(nsample, N)
    for_take = torch.minimum((dist_sorted <= radius).sum(dim=2),
                             torch.tensor(nsample, device=xyz.device)).clamp(min=1)
    ar = torch.arange(nsample, device=xyz.device).view(1, 1, -1)
    real = ar < for_take.unsqueeze(-1)
    src = idx_sorted[:, :, :nsample]
    rep = idx_sorted[:, :, :1].expand(-1, -1, nsample)
    return torch.where(real, src, rep).long()


p2u = types.ModuleType("pointnet2_ops.pointnet2_utils")
p2u.furthest_point_sample = furthest_point_sample
p2u.gather_operation = gather_operation
p2u.grouping_operation = grouping_operation
p2u.ball_query = ball_query
p2pkg = types.ModuleType("pointnet2_ops")
p2pkg.pointnet2_utils = p2u
p2pkg.__path__ = []
sys.modules["pointnet2_ops"] = p2pkg
sys.modules["pointnet2_ops.pointnet2_utils"] = p2u

# ---------------- pytorch3d.ops ----------------
def knn_points(p1, p2, K=1, return_nn=False, **kw):
    dist = torch.cdist(p1, p2)
    d, idx = dist.topk(K, dim=2, largest=False)
    nn_ = grouping_operation(p2.permute(0, 2, 1).contiguous(), idx.long()).permute(0, 2, 3, 1).contiguous()
    if return_nn:
        return d, idx.long(), nn_
    return d, idx.long(), None


def knn_gather(x, idx, **kw):
    B, N, C = x.shape
    M, K = idx.shape[1], idx.shape[2]
    return x.gather(1, idx.view(B, M * K, 1).expand(-1, -1, C).long()).view(B, M, K, C)


def sample_farthest_points(points, K, **kw):
    idx = furthest_point_sample(points, K)
    B, N, C = points.shape
    sampled = points.gather(1, idx.view(B, K, 1).expand(-1, -1, C).long())
    return sampled, idx


p3d = types.ModuleType("pytorch3d")
p3d.__path__ = []
p3d_ops = types.ModuleType("pytorch3d.ops")
p3d_ops.knn_points = knn_points
p3d_ops.knn_gather = knn_gather
p3d_ops.sample_farthest_points = sample_farthest_points
p3d.ops = p3d_ops
sys.modules["pytorch3d"] = p3d
sys.modules["pytorch3d.ops"] = p3d_ops

# ---------------- timm shim ----------------
timm = types.ModuleType("timm")
timm.__path__ = []
timm_models = types.ModuleType("timm.models")
timm_models.__path__ = []
timm_layers = types.ModuleType("timm.models.layers")


class DropPath(torch.nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
    def forward(self, x):
        return x


def trunc_normal_(tensor, mean=0.0, std=0.02, a=-2.0, b=2.0):
    with torch.no_grad():
        return tensor.normal_(mean, std).clamp_(a, b)


timm_layers.DropPath = DropPath
timm_layers.trunc_normal_ = trunc_normal_
timm_models.layers = timm_layers
timm.models = timm_models
sys.modules["timm"] = timm
sys.modules["timm.models"] = timm_models
sys.modules["timm.models.layers"] = timm_layers

# ---------------- addict / pomegranate / PL shim ----------------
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

pgm = types.ModuleType("pomegranate")
pgm.MultivariateGaussianDistribution = type("MultivariateGaussianDistribution", (), {})
pgm.GeneralMixtureModel = type("GeneralMixtureModel", (), {})
sys.modules["pomegranate"] = pgm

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

tm = types.ModuleType("torchmetrics")
tm.__path__ = []


class Metric:
    def __init__(self, *a, **k):
        pass
    def add_state(self, name, default=None, **k):
        setattr(self, name, default)


def _dim_zero_cat(x):
    if isinstance(x, (list, tuple)):
        return torch.cat([torch.as_tensor(v).flatten() for v in x])
    return torch.as_tensor(x)


tm.Metric = Metric
tm.Accuracy = lambda *a, **k: (lambda *x, **y: torch.zeros(2))
tmu = types.ModuleType("torchmetrics.utilities")
tmu.__path__ = []
tmud = types.ModuleType("torchmetrics.utilities.data")
tmud.dim_zero_cat = _dim_zero_cat
tmu.data = tmud
tm.utilities = tmu
sys.modules["torchmetrics"] = tm
sys.modules["torchmetrics.utilities"] = tmu
sys.modules["torchmetrics.utilities.data"] = tmud

sys.path.insert(0, TA_DIR)

import yaml
from pyquaternion import Quaternion
from models.TrackAny.model import TrackAny
from models.TrackAny.RECON import PointTransformer_DAPT

# 跳过对缺失 RECON 预训练文件 'pretrained/base.pth' 的加载(kitti.ckpt 含全部权重)
PointTransformer_DAPT.load_model_from_ckpt = lambda self, path: print("[skip] base.pth 由 kitti.ckpt 全量覆盖")

from datasets.utils.pcd_utils import (resample_pcd, crop_and_center_pcd,
                                      get_point_to_box_distance, get_pcd_in_box_mask,
                                      get_offset_box)
from datasets.utils.bounding_box import BoundingBox
from datasets.utils.point_cloud import PointCloud
from metrics3d import iou3d


def yaw_of(box):
    R = box.rotation_matrix
    return float(np.arctan2(R[1, 0], R[0, 0]))


def pack_zup(box):
    R = box.rotation_matrix
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return (np.array(box.center), np.array(box.wlh), yaw)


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


def load_nusc_sequence(root, tracklet_idx, max_frames=None):
    """nuScenes mini 全局坐标系(与官方 NuscenesKITTI 一致, up_axis=z)"""
    import json
    js = lambda name: json.load(open(os.path.join(root, "v1.0-mini", name + ".json")))
    sample = {s["token"]: s for s in js("sample")}
    sample_data = js("sample_data")
    ann_by_token = {a["token"]: a for a in js("sample_annotation")}
    instances = js("instance")
    cats = {r["token"]: r["name"] for r in js("category")}
    cs_map = {r["token"]: r for r in js("calibrated_sensor")}
    ep_map = {r["token"]: r for r in js("ego_pose")}
    lidar_by_sample = {}
    for s in sample_data:
        if "LIDAR_TOP" in s["filename"]:
            lidar_by_sample[s["sample_token"]] = s
    inst = [i for i in instances if cats[i["category_token"]] == "vehicle.car"]
    tracklets = []
    for i in inst:
        annos = []
        tok = i["first_annotation_token"]
        while tok:
            ann = ann_by_token[tok]
            annos.append(ann)
            tok = ann["next"]
        if len(annos) >= 5:
            tracklets.append((i["token"], annos))
    # 保持 JSON 原始顺序, 与 BAT/M2 的 instance 索引一致
    token, annos = tracklets[tracklet_idx]
    frames = []
    for ann in annos[:max_frames] if max_frames else annos:
        bb = BoundingBox(ann["translation"], ann["size"], Quaternion(ann["rotation"]))
        sd = lidar_by_sample[ann["sample_token"]]
        pts = np.fromfile(os.path.join(root, sd["filename"]), dtype=np.float32).reshape(-1, 5)[:, :4].T
        cs = cs_map[sd["calibrated_sensor_token"]]
        pts[:3, :] = Quaternion(cs["rotation"]).rotation_matrix @ pts[:3, :] + np.array(cs["translation"]).reshape(3, 1)
        ep = ep_map[sd["ego_pose_token"]]
        pts[:3, :] = Quaternion(ep["rotation"]).rotation_matrix @ pts[:3, :] + np.array(ep["translation"]).reshape(3, 1)
        frames.append({"pcd": PointCloud(pts), "bbox": bb, "frame_id": sd["timestamp"]})
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--category", default="Car")
    ap.add_argument("--tracklet", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="kitti", choices=["kitti", "nuscenes"])
    args = ap.parse_args()

    with open(args.cfg, encoding="utf-8") as f:
        cfg = wrap(yaml.safe_load(f))
    dcfg = cfg.dataset_cfg
    model = TrackAny(cfg.model_cfg, None)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    if missing: print("  ", missing[:6])
    if unexpected: print("  ", unexpected[:6])
    model.eval()

    if args.dataset == "nuscenes":
        tracklet = load_nusc_sequence(paths.require("PCSOT_NUSCENES_ROOT", paths.NUSCENES_ROOT), args.tracklet, args.max_frames)
        print(f"nuScenes tracklet {args.tracklet}: {len(tracklet)} frames")
    else:
        tk = find_tracklet(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), args.category)[args.tracklet]
        print("tracklet:", tk)
        tracklet = load_kitti_sequence_camera(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), tk[0], tk[1], args.category, args.max_frames)
        print(f"evaluating: {len(tracklet)} frames")

    pack = pack_cam if args.dataset == "kitti" else pack_zup
    results = {"gt": [], "pred": [], "iou": [], "ce": [], "frame_id": []}
    pred_bboxes = []
    lwh = whl = None
    last_bbox_cpu = np.array([0.0, 0.0, 0.0, 0.0])
    t0 = time.time()
    with torch.no_grad():
        for frame_id, frame in enumerate(tracklet):
            prev_id = max(frame_id - 1, 0)
            if frame_id == 0:
                base_bbox = frame["bbox"]
                lwh = np.array([base_bbox.wlh[1], base_bbox.wlh[0], base_bbox.wlh[2]])
                whl = np.array([base_bbox.wlh[0], base_bbox.wlh[2], base_bbox.wlh[1]])
            else:
                base_bbox = pred_bboxes[-1]

            pcd = crop_and_center_pcd(frame["pcd"], base_bbox, offset=dcfg.frame_offset,
                                      offset2=dcfg.frame_offset2, scale=dcfg.frame_scale)
            template_pcd, template_bbox_ref = crop_and_center_pcd(
                tracklet[prev_id]["pcd"], base_bbox, offset=dcfg.frame_offset,
                offset2=dcfg.frame_offset2, scale=dcfg.frame_scale, return_box=True)

            if frame_id == 0:
                pred_bboxes.append(frame["bbox"])
            else:
                if pcd.nbr_points() <= 1:
                    bbox = get_offset_box(pred_bboxes[-1], last_bbox_cpu,
                                          use_z=dcfg.eval_cfg.use_z, is_training=False)
                    pred_bboxes.append(bbox)
                    this_bb = frame["bbox"]
                    g = pack(this_bb)
                    p = pack(bbox)
                    results["gt"].append(g); results["pred"].append(p)
                    results["iou"].append(iou3d(g, p))
                    results["ce"].append(float(np.linalg.norm(g[0] - p[0])))
                    results["frame_id"].append(frame["frame_id"])
                    continue

                pcd, idx = resample_pcd(pcd, dcfg.frame_npts, return_idx=True, is_training=False)
                search_mask_ref = np.ones([pcd.points.shape[1], ]) * 0.5
                search_bc_ref = np.zeros([pcd.points.shape[1], 9])
                template_pcd, template_idx = resample_pcd(template_pcd, dcfg.frame_npts,
                                                          return_idx=True, is_training=False)
                template_mask_ref = get_pcd_in_box_mask(template_pcd, template_bbox_ref, scale=1.25).astype("float32")
                template_bc_ref = get_point_to_box_distance(template_pcd, template_bbox_ref)
                if frame_id != 1:
                    template_mask_ref[template_mask_ref == 0] = 0.2
                    template_mask_ref[template_mask_ref == 1] = 0.8

                template_mask_ref = torch.tensor(template_mask_ref).unsqueeze(0).unsqueeze(1)
                search_mask_ref = torch.tensor(search_mask_ref).unsqueeze(0).unsqueeze(1)
                template_bc_ref = torch.tensor(template_bc_ref).unsqueeze(0).unsqueeze(1)
                search_bc_ref = torch.tensor(search_bc_ref).unsqueeze(0).unsqueeze(1)
                mask_refs = torch.cat([template_mask_ref, search_mask_ref], dim=1)
                bc_refs = torch.cat([template_bc_ref, search_bc_ref], dim=1)
                pcd_t = torch.tensor(pcd.points.T, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                template_t = torch.tensor(template_pcd.points.T, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                pcds = torch.cat((template_t, pcd_t), dim=1)

                embed_output = model(dict(pcds=pcds, mask_refs=mask_refs,
                                          bc_refs=bc_refs.float(), cls_token=None), mode="embed")
                xyzs = embed_output["xyzs"]
                geo_feat = embed_output["feats"]
                mask_feat = embed_output["mask_feat"]

                localize_output = model(dict(
                    geo_feat=geo_feat, mask_feat=mask_feat, xyz=xyzs[:, 1, :, :],
                    lwh=torch.tensor(lwh, dtype=torch.float32).unsqueeze(0),
                    whl=torch.tensor(whl, dtype=torch.float32).unsqueeze(0),
                ), mode="localize")
                mask_pred = localize_output["mask_pred"]
                bboxes_pred_cpu = localize_output["bboxes_pred"].squeeze(0).cpu().numpy()
                bboxes_pred_cpu[np.isnan(bboxes_pred_cpu)] = -1e6
                best_box_idx = bboxes_pred_cpu[:, 4].argmax()
                bbox_cpu = bboxes_pred_cpu[best_box_idx, 0:4]
                if torch.max(mask_pred.sigmoid()) < cfg.missing_threshold:
                    bbox = get_offset_box(pred_bboxes[-1], last_bbox_cpu,
                                          use_z=dcfg.eval_cfg.use_z, is_training=False)
                else:
                    bbox = get_offset_box(pred_bboxes[-1], bbox_cpu,
                                          use_z=dcfg.eval_cfg.use_z, is_training=False)
                    last_bbox_cpu = bbox_cpu
                pred_bboxes.append(bbox)

            this_bb = frame["bbox"]
            pred_bb = pred_bboxes[-1]
            g = pack(this_bb)
            p = pack(pred_bb)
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
    print(f"[done] trackany-kitti-{args.category}-tk{args.tracklet}: {len(tracklet)}f | Success={succ:.1f} Precision={prec:.1f} | meanIoU={ious.mean():.3f} meanCE={ces.mean():.3f}")


if __name__ == "__main__":
    main()
