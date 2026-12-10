# -*- coding: utf-8 -*-
"""data_loader: 真实 KITTI tracking / nuScenes 序列构建 (复刻 Open3DSOT 官方管线)"""
import os
import json
import numpy as np
import pandas as pd
from pyquaternion import Quaternion
from datasets.data_classes import PointCloud, Box
import paths


# ---------------- KITTI ----------------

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


class KittiTracking:
    def __init__(self, root, category="Car", scenes=("0019", "0020")):
        self.root = root
        self.category = category
        self.scenes = list(scenes)
        self.velo_dir = os.path.join(root, "data_tracking_velodyne", "training", "velodyne")
        self.label_dir = os.path.join(root, "data_tracking_label_2", "training", "label_02")
        self.calib_dir = os.path.join(root, "data_tracking_calib", "training", "calib")
        self._calib_cache = {}
        self.tracklets = self._build_tracklets()

    def _build_tracklets(self):
        tracklets = []
        for scene in self.scenes:
            df = pd.read_csv(
                os.path.join(self.label_dir, scene + ".txt"),
                sep=" ",
                names=["frame", "track_id", "type", "truncated", "occluded", "alpha",
                       "bbox_left", "bbox_top", "bbox_right", "bbox_bottom",
                       "height", "width", "length", "x", "y", "z", "rotation_y"])
            df = df[df["type"] == self.category]
            for tid in df.track_id.unique():
                dft = df[df["track_id"] == tid].sort_values(by=["frame"]).reset_index(drop=True)
                tracklets.append({"scene": scene, "track_id": int(tid),
                                  "annos": [a for _, a in dft.iterrows()]})
        return tracklets

    def _calib(self, scene):
        if scene not in self._calib_cache:
            self._calib_cache[scene] = read_calib(os.path.join(self.calib_dir, scene + ".txt"))
        return self._calib_cache[scene]

    def get_frame(self, scene, anno):
        calib = self._calib(scene)
        velo_to_cam = np.vstack((calib["Tr_velo_cam"], np.array([0, 0, 0, 1])))
        box_center_cam = np.array([anno["x"], anno["y"] - anno["height"] / 2, anno["z"], 1])
        box_center_velo = np.dot(np.linalg.inv(velo_to_cam), box_center_cam)[:3]
        size = [anno["width"], anno["length"], anno["height"]]
        orientation = Quaternion(axis=[0, 0, -1], radians=anno["rotation_y"]) * \
                      Quaternion(axis=[0, 0, -1], degrees=90)
        bb = Box(box_center_velo, size, orientation)
        frame_id = int(anno["frame"])
        bin_path = os.path.join(self.velo_dir, scene, "%06d.bin" % frame_id)
        pc = PointCloud(np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).T)
        return {"pc": pc, "3d_bbox": bb, "frame_id": frame_id}

    def get_sequence(self, tracklet_idx, max_frames=None):
        tk = self.tracklets[tracklet_idx]
        annos = tk["annos"][:max_frames] if max_frames else tk["annos"]
        seq = [self.get_frame(tk["scene"], a) for a in annos]
        return seq, tk


# ---------------- nuScenes ----------------

class NuScenesTracking:
    def __init__(self, root, category="vehicle.car"):
        self.root = root
        self.category = category
        metadata_root = paths.nuscenes_metadata(root)
        js = lambda name: json.load(open(os.path.join(metadata_root, name + ".json")))
        self.scene = js("scene")
        self.sample = js("sample")
        self.sample_data = js("sample_data")
        self.sample_annotation = js("sample_annotation")
        self.instance = js("instance")
        self.calibrated_sensor = {r["token"]: r for r in js("calibrated_sensor")}
        self.ego_pose = {r["token"]: r for r in js("ego_pose")}
        self.category_map = {r["token"]: r["name"] for r in js("category")}
        self.sample_by_token = {s["token"]: s for s in self.sample}
        self.sd_by_token = {s["token"]: s for s in self.sample_data}
        # 元数据 JSON 无 data/channel 字段, 按文件名推断 LIDAR_TOP
        self.lidar_by_sample = {}
        for s in self.sample_data:
            if "LIDAR_TOP" in s["filename"]:
                self.lidar_by_sample[s["sample_token"]] = s
        self.tracklets = self._build_tracklets()

    def _build_tracklets(self):
        tracklets = []
        for inst in self.instance:
            if self.category_map[inst["category_token"]] != self.category:
                continue
            annos = []
            tok = inst["first_annotation_token"]
            ann_by_token = {a["token"]: a for a in self.sample_annotation}
            while tok:
                ann = ann_by_token[tok]
                sample = self.sample_by_token[ann["sample_token"]]
                sd = self.lidar_by_sample[ann["sample_token"]]
                annos.append({"sd": sd, "ann": ann})
                tok = ann["next"]
            if len(annos) >= 5:
                tracklets.append({"instance_token": inst["token"], "annos": annos})
        return tracklets

    def get_frame(self, item):
        ann, sd = item["ann"], item["sd"]
        bb = Box(ann["translation"], ann["size"], Quaternion(ann["rotation"]), name=self.category)
        pcl_path = os.path.join(self.root, sd["filename"])
        pts = np.fromfile(pcl_path, dtype=np.float32).reshape(-1, 5)[:, :4].T  # 4, N
        cs = self.calibrated_sensor[sd["calibrated_sensor_token"]]
        pts[:3, :] = Quaternion(cs["rotation"]).rotation_matrix @ pts[:3, :]
        pts[:3, :] += np.array(cs["translation"]).reshape(3, 1)
        ep = self.ego_pose[sd["ego_pose_token"]]
        pts[:3, :] = Quaternion(ep["rotation"]).rotation_matrix @ pts[:3, :]
        pts[:3, :] += np.array(ep["translation"]).reshape(3, 1)
        pc = PointCloud(pts)
        return {"pc": pc, "3d_bbox": bb, "frame_id": sd["timestamp"]}

    def get_sequence(self, tracklet_idx, max_frames=None):
        tk = self.tracklets[tracklet_idx]
        annos = tk["annos"][:max_frames] if max_frames else tk["annos"]
        return [self.get_frame(a) for a in annos], tk
