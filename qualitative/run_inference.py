# -*- coding: utf-8 -*-
"""run_inference: 用官方权重在真实 KITTI/nuScenes 序列上逐帧评估 BAT / M2-Track
支持断点续跑(逐帧保存), 供多次 300s 调用直至完成。
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import paths

REPO = str(paths.OPEN3DSOT_DIR)
ROOT = str(paths.ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_setup
env_setup.install(REPO)

import torch
import yaml
from easydict import EasyDict
from models.bat import BAT
from models.m2track import M2TRACK
from data_loader import KittiTracking, NuScenesTracking
import pickle
import types


def load_ckpt(path):
    """用自定义 pickle_module 让 torch.load 跳过训练期依赖(pytorch_lightning 等)"""
    STUB = ("pytorch_lightning", "torchmetrics", "nuscenes")

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith(STUB):
                return type(name, (), {"__setstate__": lambda self, s: None,
                                       "__init__": lambda self, *a, **k: None})
            return super().find_class(module, name)

    fake_mod = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load,
                                     loads=pickle.loads, __name__="pickle")
    return torch.load(path, map_location="cpu", weights_only=False,
                      pickle_module=fake_mod)


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return EasyDict.wrap(yaml.safe_load(f))


def build_model(name, cfg, ckpt_path):
    model = BAT(cfg) if name == "bat" else M2TRACK(cfg)
    ckpt = load_ckpt(ckpt_path)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing:", missing[:8])
    if unexpected:
        print("  unexpected:", unexpected[:8])
    model.eval()
    return model


def box_yaw(box):
    """从旋转矩阵取 z 轴航向角"""
    R = box.rotation_matrix
    return float(np.arctan2(R[1, 0], R[0, 0]))


def bev_corners(center, wlh, yaw):
    """逆时针(CCW)角点: x前 y左, 长l沿x 宽w沿y"""
    c, s = np.cos(yaw), np.sin(yaw)
    l, w = float(wlh[1]), float(wlh[0])
    dx, dy = l / 2, w / 2
    pts = np.array([[dx, -dy], [dx, dy], [-dx, dy], [-dx, -dy]])  # CCW
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T + np.array([center[0], center[1]])


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def poly_clip(subject, clip):
    def inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= -1e-12
    def inter(p1, p2, a, b):
        d1 = (b[0]-a[0])*(p1[1]-a[1]) - (b[1]-a[1])*(p1[0]-a[0])
        d2 = (b[0]-a[0])*(p2[1]-a[1]) - (b[1]-a[1])*(p2[0]-a[0])
        t = d1 / (d1 - d2 + 1e-12)
        return p1 + t * (p2 - p1)
    out = subject.copy()
    for i in range(len(clip)):
        a, b = clip[i], clip[(i+1) % len(clip)]
        inp = out
        out = []
        if len(inp) == 0:
            break
        prev = inp[-1]
        for cur in inp:
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    out.append(inter(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b):
                out.append(inter(prev, cur, a, b))
            prev = cur
        out = np.array(out) if out else np.zeros((0, 2))
    return out


def iou3d(gt, pred):
    """与 utils.metrics.estimateOverlap(dim=3, up_axis=z) 同公式"""
    c1, w1, y1 = gt
    c2, w2, y2 = pred
    p1 = bev_corners(c1, w1, y1)
    p2 = bev_corners(c2, w2, y2)
    inter = poly_clip(p1, p2)
    ai = poly_area(inter) if len(inter) >= 3 else 0.0
    up_max = min(c1[2], c2[2])
    up_min = max(c1[2] - w1[2], c2[2] - w2[2])
    inter_vol = ai * max(0.0, up_max - up_min)
    v1 = float(np.prod(w1))
    v2 = float(np.prod(w2))
    return inter_vol / (v1 + v2 - inter_vol + 1e-12)


def evaluate(model, cfg, sequence, out_path, max_frames=None, tag=""):
    n = len(sequence) if max_frames is None else min(len(sequence), max_frames)
    # 断点恢复
    done = 0
    results = {"gt": [], "pred": [], "iou": [], "ce": [], "frame_id": []}
    if os.path.exists(out_path):
        z = np.load(out_path, allow_pickle=True)
        results = {k: list(z[k]) for k in ["gt", "pred", "iou", "ce", "frame_id"]}
        done = len(results["iou"])
        print(f"[resume] {tag}: {done} frames done")
    results_bbs = []
    # 重建已有预测框序列
    from datasets.data_classes import Box as _Box
    from pyquaternion import Quaternion as _Q
    for i in range(done):
        c, w, y = results["pred"][i]
        bb = _Box(np.array(c), np.array(w), _Q(axis=[0, 0, 1], radians=y))
        results_bbs.append(bb)
    t0 = time.time()
    with torch.no_grad():
        for frame_id in range(done, n):
            this_bb = sequence[frame_id]["3d_bbox"]
            if frame_id == 0:
                results_bbs.append(this_bb)
            else:
                data_dict, ref_bb = model.build_input_dict(sequence, frame_id, results_bbs)
                candidate_box = model.evaluate_one_sample(data_dict, ref_box=ref_bb)
                results_bbs.append(candidate_box)
            pred_bb = results_bbs[-1]
            g = (this_bb.center.copy(), this_bb.wlh.copy(), box_yaw(this_bb))
            p = (pred_bb.center.copy(), pred_bb.wlh.copy(), box_yaw(pred_bb))
            results["gt"].append(g)
            results["pred"].append(p)
            results["iou"].append(iou3d(g, p))
            results["ce"].append(float(np.linalg.norm(g[0] - p[0])))
            results["frame_id"].append(sequence[frame_id]["frame_id"])
            if (frame_id + 1) % 5 == 0 or frame_id == n - 1:
                np.savez(out_path, **{k: np.array(v, dtype=object) for k, v in results.items()})
            dt = time.time() - t0
            if dt > 250:  # 留给调用方的安全余量
                np.savez(out_path, **{k: np.array(v, dtype=object) for k, v in results.items()})
                print(f"[pause] {tag}: {frame_id+1}/{n} frames in {dt:.0f}s -> resume next call")
                return results, False
    np.savez(out_path, **{k: np.array(v, dtype=object) for k, v in results.items()})
    ious = np.array(results["iou"], dtype=float)
    ces = np.array(results["ce"], dtype=float)
    succ = float(np.mean([np.mean(ious >= t) for t in np.linspace(0, 1, 21)])) * 100
    prec = float(np.mean([np.mean(ces <= d) for d in np.linspace(0, 2, 21)])) * 100
    print(f"[done] {tag}: {n} frames | Success={succ:.1f} Precision={prec:.1f} | meanIoU={ious.mean():.3f} meanCE={ces.mean():.3f}")
    return results, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bat", "m2track"])
    ap.add_argument("--dataset", required=True, choices=["kitti", "nuscenes"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--tracklet", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    cfg.category_name = args.category
    model = build_model(args.model, cfg, args.ckpt)

    if args.dataset == "kitti":
        ds = KittiTracking(paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT), category=args.category)
    else:
        cat = "vehicle.car" if args.category.lower() == "car" else "vehicle.pedestrian"
        ds = NuScenesTracking(paths.require("PCSOT_NUSCENES_ROOT", paths.NUSCENES_ROOT), category=cat)
    print(f"tracklets found: {len(ds.tracklets)}")
    for i, tk in enumerate(ds.tracklets[:12]):
        print(f"  [{i}] len={len(tk['annos'])}")
    sequence, tk = ds.get_sequence(args.tracklet, args.max_frames)
    print(f"evaluating tracklet {args.tracklet}: {len(sequence)} frames")
    evaluate(model, cfg, sequence, args.out, tag=f"{args.model}-{args.dataset}-{args.category}-tk{args.tracklet}")


if __name__ == "__main__":
    main()
