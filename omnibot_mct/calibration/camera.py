"""相机内参标定: 棋盘格 + Zhang 闭式解 + 径向畸变线性初值 + Levenberg-Marquardt 精化 (纯 numpy)。"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import check, finalize, param
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth

COLS, ROWS, SQUARE = 9, 6, 0.04  # 内角点 9x6, 方格 40 mm


# ------------------------------------------------------------------ 几何工具
def rodrigues(r: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def rodrigues_inv(rot: np.ndarray) -> np.ndarray:
    cos_t = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    theta = math.acos(cos_t)
    if theta < 1e-12:
        return np.zeros(3)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]) / (
        2.0 * math.sin(theta)
    )
    return axis * theta


def project(obj: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, g: np.ndarray) -> np.ndarray:
    """针孔 + 两参数径向畸变投影。g = [fx, fy, cx, cy, k1, k2]。"""
    fx, fy, cx, cy, k1, k2 = g
    pc = obj @ rodrigues(rvec).T + tvec
    xn = pc[:, 0] / pc[:, 2]
    yn = pc[:, 1] / pc[:, 2]
    r2 = xn * xn + yn * yn
    d = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([fx * xn * d + cx, fy * yn * d + cy], axis=1)


def board_points() -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(COLS), np.arange(ROWS))
    pts = np.stack([xs.ravel() * SQUARE, ys.ravel() * SQUARE, np.zeros(COLS * ROWS)], axis=1)
    pts[:, 0] -= (COLS - 1) * SQUARE / 2.0
    pts[:, 1] -= (ROWS - 1) * SQUARE / 2.0
    return pts


def simulate_views(
    truth: SimTruth, rng: np.random.Generator, noise_px: float, n_views: int
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]], list[float]]:
    obj = board_points()
    g_true = np.array([truth.cam_fx, truth.cam_fy, truth.cam_cx, truth.cam_cy, truth.cam_k1, truth.cam_k2])
    views: list[np.ndarray] = []
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    tilts: list[float] = []
    guard = 0
    while len(views) < n_views and guard < 5000:
        guard += 1
        tx, ty, rz = rng.uniform(-38, 38), rng.uniform(-38, 38), rng.uniform(-25, 25)
        if max(abs(tx), abs(ty)) < 12.0:
            continue
        ax, ay, az = np.radians([tx, ty, rz])
        rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        rzm = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        rot = rzm @ ry @ rx
        t = np.array([rng.uniform(-0.20, 0.20), rng.uniform(-0.12, 0.12), rng.uniform(0.50, 0.95)])
        uv = project(obj, rodrigues_inv(rot), t, g_true)
        if (uv[:, 0].min() < 12 or uv[:, 0].max() > truth.image_w - 12
                or uv[:, 1].min() < 12 or uv[:, 1].max() > truth.image_h - 12):
            continue
        views.append(uv + rng.normal(0.0, noise_px, uv.shape))
        poses.append((rodrigues_inv(rot), t))
        tilts.append(max(abs(tx), abs(ty)))
    return views, poses, tilts


# ------------------------------------------------------------------ Zhang 闭式解
def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    s = math.sqrt(2.0) / max(float(np.mean(np.linalg.norm(pts - c, axis=1))), 1e-12)
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    homo = np.hstack([pts, np.ones((len(pts), 1))]) @ t.T
    return homo[:, :2], t


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    s, ts = _normalize(src)
    d, td = _normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / h[2, 2]


def zhang_closed_form(obj: np.ndarray, views: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    hs = [homography(obj[:, :2], uv) for uv in views]

    def v_ij(h: np.ndarray, i: int, j: int) -> list[float]:
        hi, hj = h[:, i], h[:, j]
        return [hi[0] * hj[0], hi[0] * hj[1] + hi[1] * hj[0], hi[1] * hj[1],
                hi[2] * hj[0] + hi[0] * hj[2], hi[2] * hj[1] + hi[1] * hj[2], hi[2] * hj[2]]

    rows = []
    for h in hs:
        rows.append(v_ij(h, 0, 1))
        rows.append(np.subtract(v_ij(h, 0, 0), v_ij(h, 1, 1)))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    b = vt[-1]
    if b[0] < 0:
        b = -b
    b11, b12, b22, b13, b23, b33 = b
    den = b11 * b22 - b12 * b12
    v0 = (b12 * b13 - b11 * b23) / den
    lam = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11
    alpha = math.sqrt(abs(lam / b11))
    beta = math.sqrt(abs(lam * b11 / den))
    u0 = -b13 * alpha * alpha / lam  # gamma = 0
    k = np.array([[alpha, 0.0, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])
    k_inv = np.linalg.inv(k)

    poses = []
    for h in hs:
        scale = 1.0 / np.linalg.norm(k_inv @ h[:, 0])
        r1, r2, t = scale * (k_inv @ h[:, 0]), scale * (k_inv @ h[:, 1]), scale * (k_inv @ h[:, 2])
        if t[2] < 0:
            r1, r2, t = -r1, -r2, -t
        rot = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
        u, _, vt2 = np.linalg.svd(rot)
        rot = u @ vt2
        poses.append(np.concatenate([rodrigues_inv(rot), t]))
    return k, poses


def init_distortion(obj: np.ndarray, views: list[np.ndarray], k: np.ndarray, poses: list[np.ndarray]) -> tuple[float, float]:
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    a_rows, b_rows = [], []
    for uv, p in zip(views, poses):
        pc = obj @ rodrigues(p[:3]).T + p[3:]
        xn, yn = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
        r2 = xn * xn + yn * yn
        u_id, v_id = fx * xn + cx, fy * yn + cy
        a_rows.append(np.stack([(u_id - cx) * r2, (u_id - cx) * r2 * r2], axis=1))
        b_rows.append(uv[:, 0] - u_id)
        a_rows.append(np.stack([(v_id - cy) * r2, (v_id - cy) * r2 * r2], axis=1))
        b_rows.append(uv[:, 1] - v_id)
    sol, *_ = np.linalg.lstsq(np.vstack(a_rows), np.concatenate(b_rows), rcond=None)
    return float(sol[0]), float(sol[1])


# ------------------------------------------------------------------ LM 精化
def _view_res(g: np.ndarray, pose: np.ndarray, obj: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return (project(obj, pose[:3], pose[3:], g) - uv).ravel()


def refine(
    obj: np.ndarray, views: list[np.ndarray], g0: np.ndarray, poses0: list[np.ndarray], iters: int = 40
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    n = len(views)
    m = 2 * len(obj)
    g = g0.copy()
    poses = [p.copy() for p in poses0]

    def residual(gv: np.ndarray, ps: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([_view_res(gv, ps[i], obj, views[i]) for i in range(n)])

    r = residual(g, poses)
    cost = float(r @ r)
    lam = 1e-3
    jac = np.zeros((m * n, 6 + 6 * n))
    for _ in range(iters):
        eps_g = np.maximum(np.abs(g), 1.0) * 1e-7
        for j in range(6):
            gp = g.copy()
            gp[j] += eps_g[j]
            jac[:, j] = (residual(gp, poses) - r) / eps_g[j]
        for i in range(n):
            base = _view_res(g, poses[i], obj, views[i])
            for k in range(6):
                pp = poses[i].copy()
                pp[k] += 1e-7
                col = 6 + 6 * i + k
                jac[:, col] = 0.0
                jac[i * m : (i + 1) * m, col] = (_view_res(g, pp, obj, views[i]) - base) / 1e-7
        h = jac.T @ jac
        grad = jac.T @ r
        improved = False
        for _try in range(8):
            step = np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-9), -grad)
            g_new = g + step[:6]
            poses_new = [poses[i] + step[6 + 6 * i : 12 + 6 * i] for i in range(n)]
            r_new = residual(g_new, poses_new)
            cost_new = float(r_new @ r_new)
            if cost_new < cost:
                rel = (cost - cost_new) / max(cost, 1e-18)
                g, poses, r, cost = g_new, poses_new, r_new, cost_new
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 4.0
        if not improved or rel < 1e-10:
            break

    npts = n * len(obj)
    dof = max(2 * npts - (6 + 6 * n), 1)
    sigma2 = cost / dof
    cov = sigma2 * np.linalg.inv(jac.T @ jac + 1e-12 * np.eye(jac.shape[1]))
    return g, poses, np.sqrt(np.diag(cov)[:6]), math.sqrt(cost / npts)


def _rms(g: np.ndarray, poses: list[np.ndarray], obj: np.ndarray, views: list[np.ndarray]) -> tuple[float, list[float]]:
    per_view = []
    total = 0.0
    for p, uv in zip(poses, views):
        e = project(obj, p[:3], p[3:], g) - uv
        sq = np.sum(e * e, axis=1)
        total += float(sq.sum())
        per_view.append(math.sqrt(float(sq.mean())))
    return math.sqrt(total / (len(views) * len(obj))), per_view


def run(
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    n_views: int = 20,
    **_: Any,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    noise_px = 0.30 * noise_scale
    obj = board_points()
    views, _true_poses, tilts = simulate_views(truth, rng, noise_px, n_views)

    k0, poses0 = zhang_closed_form(obj, views)
    k1, k2 = init_distortion(obj, views, k0, poses0)
    g0 = np.array([k0[0, 0], k0[1, 1], k0[0, 2], k0[1, 2], k1, k2])
    rms_init, _ = _rms(g0, poses0, obj, views)

    g, poses, stds, _rms_lm = refine(obj, views, g0, poses0)
    rms_final, per_view = _rms(g, poses, obj, views)

    g_true = [truth.cam_fx, truth.cam_fy, truth.cam_cx, truth.cam_cy, truth.cam_k1, truth.cam_k2]
    labels = [
        ("fx", "焦距 fx", "px", 3),
        ("fy", "焦距 fy", "px", 3),
        ("cx", "主点 cx", "px", 3),
        ("cy", "主点 cy", "px", 3),
        ("k1", "径向畸变 k1", "", 5),
        ("k2", "径向畸变 k2", "", 5),
    ]
    params = [
        param(key, label, g[i], unit, g_true[i], stds[i], digits)
        for i, (key, label, unit, digits) in enumerate(labels)
    ]

    # 覆盖率: 8x6 网格中被角点命中的单元比例
    cells = np.zeros((6, 8), dtype=bool)
    for uv in views:
        cx = np.clip((uv[:, 0] / truth.image_w * 8).astype(int), 0, 7)
        cy = np.clip((uv[:, 1] / truth.image_h * 6).astype(int), 0, 5)
        cells[cy, cx] = True
    coverage = float(cells.mean())

    focal_err = max(abs(g[0] - truth.cam_fx) / truth.cam_fx, abs(g[1] - truth.cam_fy) / truth.cam_fy) * 100.0
    checks = [
        check("重投影误差 RMS", rms_final, 0.50, "px"),
        check("单视图最大误差", max(per_view), 1.00, "px"),
        check("有效视图数不足 (需≥15)", max(0, 15 - len(views)), 0, "张"),
        check("最大倾角不足 (需≥20°)", max(0.0, 20.0 - max(tilts)), 0.0, "°"),
        check("图像覆盖率不足 (需≥35%)", max(0.0, 0.35 - coverage) * 100.0, 0.0, "%"),
        check("焦距与仿真真值偏差", focal_err, 0.50, "%", sim_only=True),
    ]

    # 图表数据
    corner_ids = [0, COLS - 1, COLS * ROWS - 1, (ROWS - 1) * COLS]
    outlines = [uv[corner_ids].tolist() for uv in views]
    resid_pts = []
    for p, uv in zip(poses, views):
        resid_pts.extend((project(obj, p[:3], p[3:], g) - uv).tolist())
    stride = max(len(resid_pts) // 700, 1)
    charts = {
        "image_size": [truth.image_w, truth.image_h],
        "outlines": outlines,
        "residuals": resid_pts[::stride],
        "per_view_rms": per_view,
        "rms_stages": {"closed_form": rms_init, "refined": rms_final},
    }
    summary = (
        f"{len(views)} 张棋盘格 ({COLS}x{ROWS}, {SQUARE * 1000:.0f}mm): "
        f"Zhang 闭式解重投影 {rms_init:.3f}px -> LM 精化后 {rms_final:.3f}px; "
        f"fx={g[0]:.1f}, fy={g[1]:.1f}, 主点=({g[2]:.1f}, {g[3]:.1f}), k1={g[4]:.4f}, k2={g[5]:.4f}。"
    )
    apply = {
        "fx": g[0], "fy": g[1], "cx": g[2], "cy": g[3], "k1": g[4], "k2": g[5],
        "image_w": truth.image_w, "image_h": truth.image_h,
    }
    meta = {"views": len(views), "coverage": coverage, "max_tilt_deg": max(tilts), "noise_px": noise_px}
    return finalize("camera", params, checks, charts, apply, summary, t_start, meta)
