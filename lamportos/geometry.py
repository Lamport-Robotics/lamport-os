"""Rigid motion helpers: fit, align, and read a joint out of a transform."""
import numpy as np
from scipy.spatial import cKDTree


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def inverse(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def fit(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least squares rigid transform taking src onto dst (Kabsch)."""
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = b - r @ a
    return T


def normals(cloud: np.ndarray, tree: cKDTree, idx: np.ndarray) -> np.ndarray:
    """Surface direction at the given points, from their nearest neighbours."""
    near = cloud[tree.query(cloud[idx], k=min(30, len(cloud)))[1]]
    near = near - near.mean(1, keepdims=True)
    return np.linalg.eigh(near.transpose(0, 2, 1) @ near)[1][:, :, 0]


def align(src, dst, tree: cKDTree, T, reach, iters=60, keep=0.9, only_shift=False):
    """Trimmed point-to-plane ICP.

    Matching against the surface instead of single points lets a part slide
    along itself for free, which is what a link turning about its own length
    does. Returns the transform and the median miss distance.
    """
    T, miss = T.copy(), np.inf
    if len(src) > 3000:  # plenty to pin six numbers down
        src = src[np.random.default_rng(0).choice(len(src), 3000, replace=False)]
    known, have = np.zeros_like(dst), np.zeros(len(dst), bool)
    for _ in range(iters):
        p = apply(T, src)
        dist, idx = tree.query(p, distance_upper_bound=reach)
        ok = np.isfinite(dist)
        if ok.sum() < 12:
            return T, np.inf
        ok &= dist <= np.quantile(dist[ok], keep)
        p, idx = p[ok], idx[ok]
        need = np.unique(idx[~have[idx]])
        if len(need):
            known[need], have[need] = normals(dst, tree, need), True
        n = known[idx]
        miss = float(np.median(dist[ok]))
        centre = p.mean(0)
        gap = ((p - dst[idx]) * n).sum(1)
        J = n if only_shift else np.hstack([np.cross(p - centre, n), n])
        A = J.T @ J
        x = np.linalg.solve(A + 1e-6 * np.diag(np.diag(A)) + 1e-12 * np.eye(len(A)), -J.T @ gap)
        step = np.eye(4)
        if only_shift:
            step[:3, 3] = x
        else:
            w = np.linalg.norm(x[:3])
            if w > 1e-12:
                step = turn(x[:3] / w, centre, w)
            step[:3, 3] += x[3:]
        T = step @ T
        if np.abs(x).max() < 1e-7:
            break
    return T, miss


def screw(T: np.ndarray):
    """Rotation angle, unit axis, a point on the axis, and slide along it."""
    r, t = T[:3, :3], T[:3, 3]
    angle = float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    if angle < 1e-9:
        n = np.linalg.norm(t)
        return 0.0, (t / n if n else np.array([0, 0, 1.0])), np.zeros(3), float(n)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    axis = w / np.linalg.norm(w)
    along = float(axis @ t)
    point = np.linalg.lstsq(np.eye(3) - r, t - along * axis, rcond=None)[0]
    point -= axis * (axis @ point)
    return angle, axis, point, along


def turn(axis, point, angle) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = point - r @ point
    return T


def slide(axis, amount) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = np.asarray(axis) * amount
    return T
