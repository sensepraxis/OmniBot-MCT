"""差速底盘轮速里程计标定: 有效左右轮半径与有效轮距 (GT 参考 + 线性最小二乘)。

模型 (每个时间间隔):
    ds     = (rL * dPhiL + rR * dPhiR) / 2
    dTheta = (rR * dPhiR - rL * dPhiL) / b
先对 (rL/2, rR/2) 做线性最小二乘, 再对 1/b 做一维最小二乘; 并给出参数不确定度与激励充分性。
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import check, downsample, finalize, param
from omnibot_mct.modeling.kinematics import wrap_angle
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth
from omnibot_mct.sim.robot import CtrlParams, execute_motion, measure_gt, odometry_from_ticks
from omnibot_mct.testing.trajectories import build_commands


def run(
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    slip_pct: float = 0.3,
    dt: float = 0.02,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    tpr = spec.ticks_per_wheel_rev

    v_cmd, w_cmd = build_commands("calibration", dt)
    nominal = CtrlParams.nominal(spec)
    run_ = execute_motion(spec, truth, v_cmd, w_cmd, nominal, rng, slip_pct, noise_scale, dt)
    gt = measure_gt(run_.gt, rng, noise_scale)

    k = 25
    i0 = np.arange(0, len(gt) - k, k)
    i1 = i0 + k
    dphi_l = (run_.ticks_l[i1] - run_.ticks_l[i0]) * (2.0 * math.pi / tpr)
    dphi_r = (run_.ticks_r[i1] - run_.ticks_r[i0]) * (2.0 * math.pi / tpr)
    dth = np.asarray(wrap_angle(gt[i1, 2] - gt[i0, 2]))
    th_m = gt[i0, 2] + dth / 2.0
    dx = gt[i1, 0] - gt[i0, 0]
    dy = gt[i1, 1] - gt[i0, 1]
    chord = dx * np.cos(th_m) + dy * np.sin(th_m)
    half = dth / 2.0
    sinc = np.where(np.abs(half) < 1e-6, 1.0, np.sin(half) / np.where(np.abs(half) < 1e-6, 1.0, half))
    ds = chord / sinc

    moving = (np.abs(dphi_l) + np.abs(dphi_r)) > 1e-3
    dphi_l, dphi_r, dth, ds = dphi_l[moving], dphi_r[moving], dth[moving], ds[moving]
    t_mid = (i0[moving] + k / 2.0) * dt

    # 步骤 1: 线性最小二乘 -> (rL/2, rR/2)
    a = np.stack([dphi_l, dphi_r], axis=1)
    x1, *_ = np.linalg.lstsq(a, ds, rcond=None)
    res_ds = ds - a @ x1
    n = len(ds)
    sigma2 = float(res_ds @ res_ds) / max(n - 2, 1)
    cov = sigma2 * np.linalg.inv(a.T @ a)
    r_l, r_r = 2.0 * x1[0], 2.0 * x1[1]
    std_rl, std_rr = 2.0 * math.sqrt(cov[0, 0]), 2.0 * math.sqrt(cov[1, 1])
    cond = float(np.linalg.cond(a))

    # 步骤 2: 一维最小二乘 -> 1/b
    xs = r_r * dphi_r - r_l * dphi_l
    inv_b = float(xs @ dth) / float(xs @ xs)
    b = 1.0 / inv_b
    res_th = dth - inv_b * xs
    sigma2_th = float(res_th @ res_th) / max(n - 1, 1)
    std_inv_b = math.sqrt(sigma2_th / float(xs @ xs))
    std_b = b * b * std_inv_b

    truth_rl = spec.wheel_radius_m * truth.wheel_scale_l
    truth_rr = spec.wheel_radius_m * truth.wheel_scale_r
    truth_b = spec.track_width_m * truth.track_scale

    params = [
        param("wheel_radius_left_m", "左轮有效半径", r_l, "m", truth_rl, std_rl, 6),
        param("wheel_radius_right_m", "右轮有效半径", r_r, "m", truth_rr, std_rr, 6),
        param("track_width_m", "有效轮距", b, "m", truth_b, std_b, 6),
    ]

    total_rot = float(np.sum(np.abs(dth)))
    total_path = float(np.sum(np.abs(ds)))
    rel_std = max(std_rl / r_l, std_rr / r_r, std_b / b) * 100.0
    checks = [
        check("参数相对不确定度 (1σ)", rel_std, 0.30, "%"),
        check("线位移残差 RMS", math.sqrt(float(res_ds @ res_ds) / n) * 1000.0, 3.0, "mm"),
        check("航向残差 RMS", math.degrees(math.sqrt(float(res_th @ res_th) / n)), 0.20, "°"),
        check("设计矩阵条件数", cond, 60.0, ""),
        check("激励充分性 (累计转角 < 4π 则不合格)", max(0.0, 4.0 * math.pi - total_rot), 0.0, "rad"),
        check(
            "与仿真真值最大偏差",
            max(abs(r_l - truth_rl) / truth_rl, abs(r_r - truth_rr) / truth_rr, abs(b - truth_b) / truth_b)
            * 100.0,
            0.40,
            "%",
            sim_only=True,
        ),
    ]

    # 图表: 标定前后里程计轨迹对比 + 残差曲线
    calibrated = CtrlParams(r_l, r_r, b)
    odo_cal = odometry_from_ticks(run_.ticks_l, run_.ticks_r, tpr, calibrated, dt)
    charts = {
        "paths": {
            "gt": downsample(run_.gt[:, :2]).tolist(),
            "odo_nominal": downsample(run_.odo[:, :2]).tolist(),
            "odo_calibrated": downsample(odo_cal[:, :2]).tolist(),
        },
        "residual": {
            "t": downsample(t_mid).tolist(),
            "ds_mm": downsample(res_ds * 1000.0).tolist(),
            "dth_deg": downsample(np.degrees(res_th)).tolist(),
        },
    }

    summary = (
        f"左轮半径 {r_l * 1000:.2f} mm (名义 {spec.wheel_radius_m * 1000:.2f}), "
        f"右轮半径 {r_r * 1000:.2f} mm, 有效轮距 {b * 1000:.1f} mm (名义 {spec.track_width_m * 1000:.1f})。"
        f"累计路程 {total_path:.1f} m, 累计转角 {math.degrees(total_rot):.0f}°。"
    )
    apply = {"wheel_radius_left_m": r_l, "wheel_radius_right_m": r_r, "track_width_m": b}
    meta = {"samples": int(n), "path_m": total_path, "rotation_deg": math.degrees(total_rot), "cond": cond}
    return finalize("odometry", params, checks, charts, apply, summary, t_start, meta)
