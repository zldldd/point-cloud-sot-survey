# -*- coding: utf-8 -*-
"""env_setup: 在 CPU + 无CUDA扩展环境下运行 Open3DSOT (BAT/M2-Track) 官方模型
用法: 在导入任何 repo 模块之前, 先 `import env_setup; env_setup.install(REPO_DIR)`
"""
import sys
import types
import numpy as np
import torch
import torch.nn as nn


def _make_easydict():
    class EasyDict(dict):
        def __getattr__(self, k):
            try:
                v = self[k]
            except KeyError:
                raise AttributeError(k)
            return v
        def __setattr__(self, k, v):
            self[k] = v
        @staticmethod
        def wrap(d):
            if isinstance(d, dict):
                ed = EasyDict()
                for k, v in d.items():
                    ed[k] = EasyDict.wrap(v)
                return ed
            return d
    mod = types.ModuleType("easydict")
    mod.EasyDict = EasyDict
    return mod


def _make_pl():
    mod = types.ModuleType("pytorch_lightning")

    class LightningModule(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

        def save_hyperparameters(self, *a, **k):
            pass

        def log(self, *a, **k):
            pass

        @property
        def device(self):
            return torch.device("cpu")

    mod.LightningModule = LightningModule
    return mod


def _make_torchmetrics():
    mod = types.ModuleType("torchmetrics")
    mod.__path__ = []

    class Metric:
        def __init__(self, *a, **k):
            pass

        def add_state(self, name, default=None, **k):
            setattr(self, name, default)

    def Accuracy(*a, **k):
        class _Acc:
            def __call__(self, *x, **y):
                return torch.zeros(2)
        return _Acc()

    mod.Metric = Metric
    mod.Accuracy = Accuracy
    # torchmetrics.utilities.data.dim_zero_cat 打桩
    utilities = types.ModuleType("torchmetrics.utilities")
    utilities.__path__ = []
    data = types.ModuleType("torchmetrics.utilities.data")
    def dim_zero_cat(x):
        import torch as _t
        if isinstance(x, (list, tuple)):
            return _t.cat([_t.as_tensor(v).flatten() for v in x])
        return _t.as_tensor(x)
    data.dim_zero_cat = dim_zero_cat
    utilities.data = data
    mod.utilities = utilities
    sys.modules["torchmetrics.utilities"] = utilities
    sys.modules["torchmetrics.utilities.data"] = data
    return mod


def _make_nuscenes():
    pkg = types.ModuleType("nuscenes")
    pkg.__path__ = []  # 标记为包
    utils = types.ModuleType("nuscenes.utils")
    geo = types.ModuleType("nuscenes.utils.geometry_utils")

    def points_in_box(box, points, wlh_factor=1.0):
        """points: (3, N) 或 (N, 3)? 统一按 (3, N) 处理(与官方调用一致)"""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[0] != 3 and pts.shape[1] == 3:
            pts = pts.T
        R = box.rotation_matrix.T
        local = R @ (pts[:3, :] - box.center.reshape(3, 1))
        w, l, h = box.wlh.astype(np.float64) * wlh_factor
        mask = (np.abs(local[0]) <= l / 2) & (np.abs(local[1]) <= w / 2) & (np.abs(local[2]) <= h / 2)
        return mask

    geo.points_in_box = points_in_box
    utils.geometry_utils = geo
    pkg.utils = utils
    # nuscenes.nuscenes.NuScenes 打桩(推理不使用 devkit 类)
    inner = types.ModuleType("nuscenes.nuscenes")
    inner.NuScenes = type("NuScenes", (), {"__init__": lambda self, *a, **k: None})
    pkg.nuscenes = inner
    splits = types.ModuleType("nuscenes.utils.splits")
    splits.create_splits_scenes = lambda: {}
    utils.splits = splits
    # nuscenes.utils.data_classes 打桩(推理使用自有加载器, 运行时不会调用)
    dc = types.ModuleType("nuscenes.utils.data_classes")
    dc.LidarPointCloud = type("LidarPointCloud", (), {})
    dc.Box = type("Box", (), {})
    utils.data_classes = dc
    return pkg, utils, geo


# ---------------- 纯 torch 的 pointnet2 算子 ----------------

def furthest_point_sample(xyz, npoint):
    """xyz: (B, N, 3) -> idx (B, npoint) long"""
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
    """features: (B, C, N), idx: (B, M) -> (B, C, M)"""
    B, C, N = features.shape
    M = idx.shape[1]
    return features.gather(2, idx.view(B, 1, M).expand(-1, C, -1).long())


def grouping_operation(features, idx):
    """features: (B, C, N), idx: (B, M, S) -> (B, C, M, S)"""
    B, C, N = features.shape
    M, S = idx.shape[1], idx.shape[2]
    return features.gather(2, idx.view(B, 1, M * S).expand(-1, C, -1).long()).view(B, C, M, S)


def ball_query(radius, nsample, xyz, new_xyz):
    """xyz: (B,N,3), new_xyz: (B,M,3) -> idx (B,M,nsample) 近者优先, 不足则重复最近点"""
    B, N, _ = xyz.shape
    M = new_xyz.shape[1]
    dist = torch.cdist(new_xyz, xyz)  # B,M,N
    dist_sorted, idx_sorted = dist.sort(dim=2)
    within = dist_sorted <= radius
    counts = within.sum(dim=2)  # B,M
    out = idx_sorted[:, :, :nsample].clone()
    if dist_sorted.shape[2] < nsample:
        pad = idx_sorted[:, :, :1].expand(-1, -1, nsample - dist_sorted.shape[2])
        out = torch.cat([out, pad], dim=2)
    # 对邻域不足 nsample 的, 用最近邻补齐
    need_pad = counts < nsample
    if need_pad.any():
        rep = idx_sorted[:, :, :1].expand(-1, -1, nsample)
        out = torch.where(need_pad.unsqueeze(-1).expand(-1, -1, nsample), rep, out)
        # 更精确: 取前 count 个真实邻域 + 最近邻填充
        out2 = idx_sorted[:, :, :1].expand(-1, -1, nsample).clone()
        take = torch.minimum(counts, torch.tensor(nsample, device=xyz.device)).clamp(min=1)
        ar = torch.arange(nsample, device=xyz.device).view(1, 1, -1)
        real_mask = ar < take.unsqueeze(-1)
        src = idx_sorted[:, :, :nsample]
        if src.shape[2] < nsample:
            src = torch.cat([src, idx_sorted[:, :, :1].expand(-1, -1, nsample - src.shape[2])], dim=2)
        out2 = torch.where(real_mask, src, out2)
        out = torch.where(need_pad.unsqueeze(-1).expand(-1, -1, nsample), out2, out)
    return out.long()


def knn_point(k, points1, points2):
    """points1: (B,N,3) 查询点, points2: (B,M,3) 被查询 -> (B,N,k) points2中的索引"""
    dist = torch.cdist(points1, points2)
    return dist.topk(k, dim=2, largest=False).indices.long()


def three_nn(unknown, known):
    dist = torch.cdist(unknown, known)
    d, idx = dist.topk(3, dim=2, largest=False)
    return d, idx.long()


def three_interpolate(features, idx, weight):
    """features: (B,C,M), idx/weight: (B,N,3) -> (B,C,N)"""
    gathered = grouping_operation(features, idx)  # B,C,N,3
    return (gathered * weight.unsqueeze(1)).sum(dim=3)


class QueryAndGroup(nn.Module):
    def __init__(self, radius, nsample, use_xyz=True, return_idx=False, normalize_xyz=False):
        super().__init__()
        self.radius, self.nsample = radius, nsample
        self.use_xyz = use_xyz
        self.return_idx = return_idx
        self.normalize_xyz = normalize_xyz

    def forward(self, xyz, new_xyz, features=None):
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)
        xyz_t = xyz.permute(0, 2, 1).contiguous()
        new_xyz_t = new_xyz.permute(0, 2, 1).contiguous()
        grouped_xyz = grouping_operation(xyz_t, idx)  # B,3,M,S
        grouped_xyz = grouped_xyz - new_xyz_t.unsqueeze(-1)
        if self.normalize_xyz:
            grouped_xyz = grouped_xyz / self.radius
        if features is not None:
            grouped_features = grouping_operation(features, idx)
            if self.use_xyz:
                new_features = torch.cat([grouped_xyz, grouped_features], dim=1)
            else:
                new_features = grouped_features
        else:
            new_features = grouped_xyz
        if self.return_idx:
            return new_features, idx
        return new_features


def _sa_forward(self, xyz, features, npoint, return_idx=False):
    """替换 _PointnetSAModuleBase.forward, 去掉 .cuda()"""
    self.npoint = npoint
    new_features_list = []
    xyz_flipped = xyz.transpose(1, 2).contiguous()
    if self.use_fps:
        sample_idxs = furthest_point_sample(xyz, self.npoint)
    else:
        sample_idxs = torch.arange(self.npoint, device=xyz.device).repeat(xyz.size(0), 1).int()
    new_xyz = gather_operation(xyz_flipped, sample_idxs).transpose(1, 2).contiguous()
    for i in range(len(self.groupers)):
        new_features = self.groupers[i](xyz, new_xyz, features)
        new_features = self.mlps[i](new_features)
        new_features = torch.nn.functional.max_pool2d(new_features, kernel_size=[1, new_features.size(3)])
        new_features = new_features.squeeze(-1)
        new_features_list.append(new_features)
    if return_idx:
        return new_xyz, torch.cat(new_features_list, dim=1), sample_idxs
    return new_xyz, torch.cat(new_features_list, dim=1)


def install(repo_dir):
    """注入所有 shim, 打补丁, 返回 repo_dir"""
    # fake external packages
    p2ops = types.ModuleType("pointnet2_ops")
    p2ops_ext = types.ModuleType("pointnet2_ops._ext")
    p2ops._ext = p2ops_ext
    sys.modules["pointnet2_ops"] = p2ops
    sys.modules["pointnet2_ops._ext"] = p2ops_ext

    sys.modules["easydict"] = _make_easydict()
    sys.modules["pytorch_lightning"] = _make_pl()
    sys.modules["torchmetrics"] = _make_torchmetrics()
    # pomegranate 仅 sampler 训练采样用, 推理不需要 —— 打桩
    pgm = types.ModuleType("pomegranate")
    pgm.MultivariateGaussianDistribution = type("MultivariateGaussianDistribution", (), {})
    pgm.GeneralMixtureModel = type("GeneralMixtureModel", (), {})
    sys.modules["pomegranate"] = pgm
    pkg, utils, geo = _make_nuscenes()
    sys.modules["nuscenes"] = pkg
    sys.modules["nuscenes.utils"] = utils
    sys.modules["nuscenes.utils.geometry_utils"] = geo
    sys.modules["nuscenes.nuscenes"] = pkg.nuscenes
    sys.modules["nuscenes.utils.splits"] = utils.splits
    sys.modules["nuscenes.utils.data_classes"] = utils.data_classes

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    # 先让 repo 的 pointnet2_utils 完成导入(此时 _ext 已是假模块), 再打补丁
    import pointnet2.utils.pointnet2_utils as p2u
    p2u.furthest_point_sample = furthest_point_sample
    p2u.gather_operation = gather_operation
    p2u.grouping_operation = grouping_operation
    p2u.ball_query = ball_query
    p2u.knn_point = knn_point
    p2u.three_nn = three_nn
    p2u.three_interpolate = three_interpolate
    p2u.QueryAndGroup = QueryAndGroup

    import pointnet2.utils.pointnet2_modules as p2m
    p2m._PointnetSAModuleBase.forward = _sa_forward
    return repo_dir
