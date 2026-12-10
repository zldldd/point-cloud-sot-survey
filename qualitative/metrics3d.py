# -*- coding: utf-8 -*-
"""metrics3d: 独立的几何/指标函数(不依赖任何repo包)"""
import numpy as np


def box_yaw(box):
    R = box.rotation_matrix
    return float(np.arctan2(R[1, 0], R[0, 0]))


def bev_corners(center, wlh, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    l, w = float(wlh[1]), float(wlh[0])
    dx, dy = l / 2, w / 2
    pts = np.array([[dx, -dy], [dx, dy], [-dx, dy], [-dx, -dy]])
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
