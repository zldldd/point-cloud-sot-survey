# -*- coding: utf-8 -*-
"""render_qual2_en: English qualitative figures (fig08-fig11). Chinese originals untouched. No CSV output."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MPath


class Quaternion:
    """Minimal shim for pyquaternion (nuScenes convention: [w, x, y, z])."""

    def __init__(self, q):
        self.q = np.asarray(q, dtype=np.float64)

    @property
    def rotation_matrix(self):
        w, x, y, z = self.q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])

# repo-root config provides a self-contained, CJK-capable setup_plot()
import paths
sys.path.insert(0, str(paths.ROOT))
from config import setup_plot
setup_plot()

from metrics3d import bev_corners

ROOT = str(paths.ROOT)
RES = str(paths.RESULTS_DIR)
FIG = str(paths.ROOT / "output" / "figures")

METHODS = [
    ("bat", "BAT (ICCV21)", "#1f77b4", "velo"),
    ("m2", "M2-Track (CVPR22)", "#d62728", "velo"),
    ("stnet", "STNet (ECCV22)", "#9467bd", "velo"),
    ("cxtrack", "CXTrack (CVPR23)", "#ff7f0e", "cam"),
    ("trackany", "TrackAny3D (ICCV25)", "#2ca02c", "cam"),
]
MC = {m[0]: m[2] for m in METHODS}
MN = {m[0]: m[1] for m in METHODS}


def load_res(name):
    z = np.load(os.path.join(RES, name), allow_pickle=True)
    return {k: list(z[k]) for k in ["gt", "pred", "iou", "ce", "frame_id"]}


def read_calib(fp):
    data = {}
    with open(fp) as f:
        for line in f:
            v = line.split()
            try:
                data[v[0]] = np.array([float(x) for x in v[1:]]).reshape(3, 4)
            except ValueError:
                pass
    return data


def kitti_frame_points(root, scene, frame_id, coord):
    calib = read_calib(os.path.join(root, "data_tracking_calib", "training", "calib", scene + ".txt"))
    pts = np.fromfile(os.path.join(root, "data_tracking_velodyne", "training", "velodyne", scene,
                                   "%06d.bin" % frame_id), dtype=np.float32).reshape(-1, 4)[:, :3].T
    if coord == "cam":
        velo_to_cam = np.vstack((calib["Tr_velo_cam"], np.array([0, 0, 0, 1])))
        pts = (velo_to_cam @ np.vstack([pts, np.ones(pts.shape[1])]))[:3]
    return pts


def nusc_frame_points(root, sd_file, cs, ep):
    pts = np.fromfile(os.path.join(root, sd_file), dtype=np.float32).reshape(-1, 5)[:, :4].T
    pts[:3, :] = Quaternion(cs["rotation"]).rotation_matrix @ pts[:3, :] + np.array(cs["translation"]).reshape(3, 1)
    pts[:3, :] = Quaternion(ep["rotation"]).rotation_matrix @ pts[:3, :] + np.array(ep["translation"]).reshape(3, 1)
    return pts[:3]


def draw_frame(ax, pts, gt, pred, color, win, coord):
    if coord == "cam":
        hx, hy = pts[0], pts[2]
    else:
        hx, hy = pts[0], pts[1]
    gx, gy = gt[0][0], gt[0][1]
    xlim = (gx - win, gx + win)
    ylim = (gy - win * 0.8, gy + win * 0.8)
    m = (hx > xlim[0]) & (hx < xlim[1]) & (hy > ylim[0]) & (hy < ylim[1])
    xs, ys = hx[m], hy[m]
    if len(xs) > 5000:
        idx = np.random.RandomState(0).choice(len(xs), 5000, replace=False)
        xs, ys = xs[idx], ys[idx]
    ax.scatter(xs, ys, s=0.6, c="#c8c8c8", linewidths=0)
    gpoly = bev_corners(gt[0], gt[1], gt[2])
    inb = MPath(gpoly).contains_points(np.stack([xs, ys], 1))
    ax.scatter(xs[inb], ys[inb], s=2.2, c="#333333", linewidths=0)
    ax.add_patch(MplPolygon(gpoly, fill=False, ec="#00aa00", lw=1.8))
    pbox = bev_corners(pred[0], pred[1], pred[2])
    ax.add_patch(MplPolygon(pbox, fill=False, ec=color, lw=1.6, ls="--"))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


def render_kitti(tk_scene, res_map, frames_idx, win, fname):
    keys = [k for k, _, _, _ in METHODS]
    nM, nF = len(keys), len(frames_idx)
    fig, axes = plt.subplots(nM, nF, figsize=(2.55 * nF, 2.35 * nM + 0.7))
    root = paths.require("PCSOT_KITTI_ROOT", paths.KITTI_TRACKING_ROOT)
    coord_of = {m[0]: m[3] for m in METHODS}
    pts_cache = {}
    for row, key in enumerate(keys):
        res = res_map[key]
        for col, fi in enumerate(frames_idx):
            ax = axes[row, col]
            gt = res["gt"][fi]
            pred = res["pred"][fi]
            fid = res["frame_id"][fi]
            ck = (fid, coord_of[key])
            if ck not in pts_cache:
                pts_cache[ck] = kitti_frame_points(root, tk_scene, fid, coord_of[key])
            draw_frame(ax, pts_cache[ck], gt, pred, MC[key], win, coord_of[key])
            ax.text(0.03, 0.03, f"CE={res['ce'][fi]:.2f} IoU={res['iou'][fi]:.2f}",
                    transform=ax.transAxes, fontsize=7, color=MC[key], va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
            ax.set_xlabel(f"frame {fi}", fontsize=9)
            if col == 0:
                ax.set_ylabel(MN[key], fontsize=8.5, color=MC[key])
    handles = [plt.Line2D([], [], c="#00aa00", lw=1.8, label="GT")] + \
              [plt.Line2D([], [], c=MC[k], lw=1.5, ls="--", label=MN[k]) for k in keys]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=6, framealpha=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, fname), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)


def main():
    keys = [m[0] for m in METHODS]
    # ---------- KITTI Car ----------
    res_car = {
        "bat": load_res("bat_kitti_car_tk25.npz"),
        "m2": load_res("m2_kitti_car_tk25.npz"),
        "stnet": load_res("stnet_kitti_car_tk25.npz"),
        "cxtrack": load_res("cxtrack_kitti_car_tk25.npz"),
        "trackany": load_res("trackany_kitti_car_tk25.npz"),
    }
    render_kitti("0020", res_car, [0, 20, 40, 60, 80, 99], 8.0, "fig08_en.png")
    # ---------- KITTI Ped ----------
    res_ped = {
        "bat": load_res("bat_kitti_ped_tk35.npz"),
        "m2": load_res("m2_kitti_ped_tk35.npz"),
        "stnet": load_res("stnet_kitti_ped_tk35.npz"),
        "cxtrack": load_res("cxtrack_kitti_ped_tk35.npz"),
        "trackany": load_res("trackany_kitti_ped_tk35.npz"),
    }
    render_kitti("0019", res_ped, [0, 16, 32, 48, 64, 79], 5.0, "fig09_en.png")
    # ---------- nuScenes Car ----------
    import json
    nroot = paths.require("PCSOT_NUSCENES_ROOT", paths.NUSCENES_ROOT)
    js = lambda n: json.load(open(os.path.join(paths.nuscenes_metadata(nroot), n + ".json")))
    sd_all = js("sample_data")
    cs_map = {r["token"]: r for r in js("calibrated_sensor")}
    ep_map = {r["token"]: r for r in js("ego_pose")}
    res_nusc = {
        "bat": load_res("bat_nusc_car_tk65.npz"),
        "m2": load_res("m2_nusc_car_tk65.npz"),
        "trackany": load_res("trackany_nusc_car_tk65.npz"),
    }
    keys3 = ["bat", "m2", "trackany"]
    frames_idx = [0, 8, 16, 24, 32, 40]
    fig, axes = plt.subplots(3, 6, figsize=(2.55 * 6, 2.35 * 3 + 0.7))
    for row, key in enumerate(keys3):
        res = res_nusc[key]
        for col, fi in enumerate(frames_idx):
            ax = axes[row, col]
            gt, pred = res["gt"][fi], res["pred"][fi]
            ts = res["frame_id"][fi]
            sd = next(s for s in sd_all if "LIDAR_TOP" in s["filename"] and s["timestamp"] == ts)
            pts = nusc_frame_points(nroot, sd["filename"], cs_map[sd["calibrated_sensor_token"]],
                                    ep_map[sd["ego_pose_token"]])
            draw_frame(ax, pts, gt, pred, MC[key], 9.0, "zup")
            ax.text(0.03, 0.03, f"CE={res['ce'][fi]:.2f} IoU={res['iou'][fi]:.2f}",
                    transform=ax.transAxes, fontsize=7, color=MC[key], va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
            ax.set_xlabel(f"frame {fi}", fontsize=9)
            if col == 0:
                ax.set_ylabel(MN[key], fontsize=8.5, color=MC[key])
    handles = [plt.Line2D([], [], c="#00aa00", lw=1.8, label="GT")] + \
              [plt.Line2D([], [], c=MC[k], lw=1.5, ls="--", label=MN[k]) for k in keys3]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=4, framealpha=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, "fig10_en.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig10_en")

    # ---------- error curves ----------
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.8))
    scen_list = [
        ("KITTI Car (100 frames)", res_car, keys),
        ("KITTI Pedestrian (80 frames)", res_ped, keys),
        ("nuScenes Car (41 frames)", res_nusc, keys3),
    ]
    for col, (name, rmap, ks) in enumerate(scen_list):
        for key in ks:
            axes[0, col].plot(range(len(rmap[key]["ce"])), rmap[key]["ce"],
                              c=MC[key], lw=1.6, label=MN[key])
            axes[1, col].plot(range(len(rmap[key]["iou"])), rmap[key]["iou"],
                              c=MC[key], lw=1.6, label=MN[key])
        axes[0, col].set_xlabel(f"{name}\nFrame", fontsize=10); axes[0, col].set_ylabel("CE (m)"); axes[0, col].grid(alpha=0.3)
        axes[1, col].set_xlabel(f"{name}\nFrame", fontsize=10); axes[1, col].set_ylabel("IoU")
        axes[1, col].set_ylim(0, 1.02); axes[1, col].grid(alpha=0.3)
        axes[1, col].legend(fontsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, "fig11_en.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig11_en")


if __name__ == "__main__":
    main()
