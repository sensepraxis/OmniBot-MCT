"""传感器安装外参标定 (平面手眼 AX = XB): 估计 sensor 相对 base_link 的 (x, y, yaw)。

对每个运动窗口: 底盘相对运动 A=(R_A, t_A), 传感器相对运动 B=(R_B, t_B), 有
    (R_A - I) t_x = R_x t_B - t_A
对给定 yaw 可线性求解 t_x; 对 yaw 做全局网格搜索 + 黄金分割精化, 避免局部极值。
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import check, finalize, param
from omnibot_mct.modeling.kinematics import wrap_angle
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth
from omnibot_mct.sim.robot import CtrlParams, execute_motion, measure_gt
from omnibot_mct.testing.trajectories import build_commands

SENSOR_NOISE = {  # (平移噪声 m, 旋转噪声 deg): 扫描匹配 / 视觉里程计的相对位姿精度
    "lidar": (0.003, 0.10),
    "camera": (0.006, 0.20),
}


def _rot(a: float | np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)


def _relative_motions(poses: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """由位姿序列得到间隔 k 的相对运动 (t_A in frame_i, theta_A)。"""
    i0 = np.arange(0, len(poses) - k, k)
    i1 = i0 + k
    dth = np.asarray(wrap_angle(poses[i1, 2] - poses[i0, 2]))
    dp = poses[i1, :2] - poses[i0, :2]
    c, s = np.cos(poses[i0, 2]), np.sin(poses[i0, 2])
    t_a = np.stack([c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]], axis=1)
    return t_a, dth


def solve_extrinsic(
    t_a: np.ndarray, th_a: np.ndarray, t_b: np.ndarray, grid: int = 1440
) -> dict[str, Any]:
    n = len(th_a)
    # M: 与 yaw 无关, 逐窗口 (R_A - I)
    m = np.zeros((2 * n, 2))
    for i in range(n):
        m[2 * i : 2 * i + 2] = _rot(th_a[i]) - np.eye(2)
    mtm_inv = np.linalg.pinv(m.T @ m)

    def cost_and_t(theta: float) -> tuple[float, np.ndarray]:
        rhs = (t_b @ _rot(theta).T - t_a).reshape(-1)
        t_x = mtm_inv @ (m.T @ rhs)
        res = m @ t_x - rhs
        return float(res @ res), t_x

    thetas = np.linspace(-math.pi, math.pi, grid, endpoint=False)
    costs = np.array([cost_and_t(th)[0] for th in thetas])
    j = int(np.argmin(costs))
    lo, hi = thetas[j] - 2.0 * math.pi / grid, thetas[j] + 2.0 * math.pi / grid
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        c1, c2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
        if cost_and_t(c1)[0] < cost_and_t(c2)[0]:
            hi = c2
        else:
            lo = c1
    theta = (lo + hi) / 2.0
    f0, t_x = cost_and_t(theta)

    h = math.radians(0.5)
    f2 = (cost_and_t(theta + h)[0] - 2.0 * f0 + cost_and_t(theta - h)[0]) / (h * h)
    s2 = f0 / max(2 * n - 3, 1)
    std_theta = math.sqrt(2.0 * s2 / max(f2, 1e-18))
    std_t = np.sqrt(s2 * np.diag(mtm_inv))
    return {
        "theta": theta,
        "t": t_x,
        "rms": math.sqrt(f0 / (2 * n)),
        "std_theta": std_theta,
        "std_t": std_t,
        "curve": (thetas, costs),
    }


def run(
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    sensor: str = "lidar",
    slip_pct: float = 0.3,
    dt: float = 0.02,
    **_: Any,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    mount = next((s for s in spec.sensors if s.kind == sensor), None)
    if mount is None:
        raise ValueError(f"平台未配置 {sensor} 传感器挂载")
    kind = f"extrinsic_{sensor}"
    rng = np.random.default_rng(seed)

    off = truth.mount_offsets.get(mount.id, [0.0, 0.0, 0.0])
    true_x = np.array([mount.x + off[0], mount.y + off[1]])
    true_yaw = math.radians(mount.yaw_deg + off[2])
    r_x_true = _rot(true_yaw)

    # 底盘运动 (GT 测量) -> A
    v_cmd, w_cmd = build_commands("calibration", dt)
    run_ = execute_motion(spec, truth, v_cmd, w_cmd, CtrlParams.nominal(spec), rng, slip_pct, noise_scale, dt)
    gt = measure_gt(run_.gt, rng, noise_scale)
    t_a, th_a = _relative_motions(gt, 25)
    active = (np.linalg.norm(t_a, axis=1) + np.abs(th_a)) > 0.02
    t_a, th_a = t_a[active], th_a[active]

    # 传感器运动 B = X^-1 A X + 噪声 (理想模型下 R_B = R_A)
    t_b = np.zeros_like(t_a)
    for i in range(len(th_a)):
        t_b[i] = r_x_true.T @ (_rot(th_a[i]) @ true_x + t_a[i] - true_x)
    sig_t, sig_r = SENSOR_NOISE[sensor]
    t_b = t_b + rng.normal(0.0, sig_t * noise_scale, t_b.shape)
    th_a_meas = th_a + rng.normal(0.0, math.radians(sig_r) * noise_scale, th_a.shape)

    sol = solve_extrinsic(t_a, th_a_meas, t_b)
    est_yaw = math.degrees(sol["theta"])
    est_t = sol["t"]
    true_yaw_deg = math.degrees(true_yaw)

    params = [
        param("x_m", "安装 x", est_t[0], "m", true_x[0], sol["std_t"][0], 5),
        param("y_m", "安装 y", est_t[1], "m", true_x[1], sol["std_t"][1], 5),
        param("yaw_deg", "安装 yaw", est_yaw, "°", true_yaw_deg, math.degrees(sol["std_theta"]), 4),
    ]
    pos_err_mm = float(np.linalg.norm(est_t - true_x)) * 1000.0
    yaw_err = abs(float(wrap_angle(math.radians(est_yaw - true_yaw_deg))))
    total_rot = float(np.sum(np.abs(th_a)))
    checks = [
        check("残差 RMS", sol["rms"] * 1000.0, 8.0, "mm"),
        check("位置不确定度 (1σ)", float(np.max(sol["std_t"])) * 1000.0, 3.0, "mm"),
        check("朝向不确定度 (1σ)", math.degrees(sol["std_theta"]), 0.20, "°"),
        check("旋转激励不足 (累计转角需≥π)", max(0.0, math.pi - total_rot), 0.0, "rad"),
        check("位置与仿真真值偏差", pos_err_mm, 5.0, "mm", sim_only=True),
        check("朝向与仿真真值偏差", math.degrees(yaw_err), 0.30, "°", sim_only=True),
    ]

    thetas, costs = sol["curve"]
    step = max(len(thetas) // 360, 1)
    charts = {
        "cost_curve": {
            "theta_deg": np.degrees(thetas[::step]).tolist(),
            "cost": costs[::step].tolist(),
            "best_deg": est_yaw,
        },
        "nominal": {"x": mount.x, "y": mount.y, "yaw_deg": mount.yaw_deg},
        "estimated": {"x": float(est_t[0]), "y": float(est_t[1]), "yaw_deg": est_yaw},
        "truth": {"x": float(true_x[0]), "y": float(true_x[1]), "yaw_deg": true_yaw_deg},
    }
    d = est_t - np.array([mount.x, mount.y])
    summary = (
        f"{mount.name}: 相对名义安装位姿偏移 Δx={d[0] * 1000:.1f}mm, Δy={d[1] * 1000:.1f}mm, "
        f"Δyaw={est_yaw - mount.yaw_deg:.2f}°; 使用 {len(th_a)} 个运动窗口, 累计转角 {math.degrees(total_rot):.0f}°。"
    )
    apply = {"mount_id": mount.id, "x_m": float(est_t[0]), "y_m": float(est_t[1]), "yaw_deg": est_yaw}
    return finalize(kind, params, checks, charts, apply, summary, t_start, {"windows": int(len(th_a))})
