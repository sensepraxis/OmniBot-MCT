"""IMU 标定: 陀螺静态零偏 + Allan 方差噪声分析 + 加速度计六位置法 (零偏 / 比例因子)。"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import check, finalize, param
from omnibot_mct.modeling.kinematics import G
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth

FS = 100.0  # Hz
STATIC_SECONDS = 600.0
POSE_SECONDS = 10.0


def overlapping_allan(x: np.ndarray, fs: float, n_points: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """重叠 Allan 偏差。x 为速率信号。返回 (tau[s], sigma)。"""
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    m_max = n // 9
    ms = np.unique(np.round(np.logspace(0, math.log10(m_max), n_points)).astype(int))
    taus, sig = [], []
    for m in ms:
        y = (c[m:] - c[:-m]) / m  # 长度 n-m+1 的重叠簇均值
        d = y[m:] - y[:-m]
        if len(d) < 2:
            continue
        taus.append(m / fs)
        sig.append(math.sqrt(0.5 * float(np.mean(d * d))))
    return np.asarray(taus), np.asarray(sig)


def run(
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    dt = 1.0 / FS
    n = int(STATIC_SECONDS * FS)

    # ---- 陀螺静态采集 (3 轴): 常值零偏 + 速率随机游走 + 白噪声 ----
    bias = np.radians(np.asarray(truth.gyro_bias_dps))
    nd = math.radians(truth.gyro_noise_density_dps) * noise_scale
    rw_sigma = math.radians(truth.gyro_rate_walk_dps) * math.sqrt(dt) * noise_scale
    white = rng.normal(0.0, nd * math.sqrt(FS), size=(n, 3))
    walk = np.cumsum(rng.normal(0.0, rw_sigma, size=(n, 3)), axis=0)
    gyro = bias + walk + white  # rad/s

    gyro_bias_est = gyro.mean(axis=0)
    gyro_bias_std = gyro.std(axis=0) / math.sqrt(n)

    allan: dict[str, Any] = {}
    nd_est, bi_est = [], []
    taus = np.zeros(0)
    for i, axis in enumerate("xyz"):
        taus, sig = overlapping_allan(gyro[:, i], FS)
        allan[axis] = np.degrees(sig).tolist()
        sigma_1s = float(np.interp(math.log(1.0), np.log(taus), sig))
        nd_est.append(sigma_1s)  # rad/s/sqrt(Hz): 白噪声段 sigma(tau)=N/sqrt(tau)
        bi_est.append(float(sig.min()) / 0.664)
    nd_est_dps = math.degrees(float(np.mean(nd_est)))
    arw_deg_rthr = nd_est_dps * 60.0
    bi_dph = math.degrees(float(np.max(bi_est))) * 3600.0

    # ---- 加速度计六位置法 ----
    a_bias_t = np.asarray(truth.accel_bias)
    a_scale_t = np.asarray(truth.accel_scale)
    a_nd = truth.accel_noise_density * noise_scale
    m = int(POSE_SECONDS * FS)
    a_bias_est = np.zeros(3)
    a_scale_est = np.zeros(3)
    pos_readings = np.zeros((3, 2))
    for ax in range(3):
        means = []
        for sign in (+1.0, -1.0):
            reading = sign * G * a_scale_t[ax] + a_bias_t[ax] + rng.normal(0.0, a_nd * math.sqrt(FS), m)
            means.append(float(reading.mean()))
        pos_readings[ax] = means
        a_bias_est[ax] = (means[0] + means[1]) / 2.0
        a_scale_est[ax] = (means[0] - means[1]) / (2.0 * G)

    g_bias_dps = np.degrees(gyro_bias_est)
    t_bias_dps = np.asarray(truth.gyro_bias_dps)
    params = []
    for i, axis in enumerate("xyz"):
        params.append(
            param(f"gyro_bias_{axis}_dps", f"陀螺零偏 {axis.upper()}", g_bias_dps[i], "°/s",
                  t_bias_dps[i], math.degrees(gyro_bias_std[i]), 5)
        )
    params.append(param("gyro_noise_density_dps", "陀螺噪声密度 (ARW)", nd_est_dps, "°/s/√Hz",
                        truth.gyro_noise_density_dps * noise_scale, None, 5))
    params.append(param("gyro_bias_instability_dph", "陀螺零偏不稳定性", bi_dph, "°/h", None, None, 2))
    for i, axis in enumerate("xyz"):
        params.append(param(f"accel_bias_{axis}", f"加计零偏 {axis.upper()}", a_bias_est[i], "m/s²",
                            a_bias_t[i], None, 5))
    for i, axis in enumerate("xyz"):
        params.append(param(f"accel_scale_{axis}", f"加计比例因子 {axis.upper()}", a_scale_est[i], "",
                            a_scale_t[i], None, 5))

    checks = [
        check("陀螺零偏幅值", float(np.max(np.abs(g_bias_dps))), 0.5, "°/s"),
        check("角度随机游走 ARW", arw_deg_rthr, 1.5, "°/√h"),
        check("零偏不稳定性", bi_dph, 20.0, "°/h"),
        check("加计零偏幅值", float(np.max(np.abs(a_bias_est))), 0.10, "m/s²"),
        check("加计比例因子偏差", float(np.max(np.abs(a_scale_est - 1.0))) * 100.0, 1.0, "%"),
        check("陀螺零偏估计与真值偏差", float(np.max(np.abs(g_bias_dps - t_bias_dps))), 0.02, "°/s", sim_only=True),
    ]

    # 绘图: 降采样陀螺 z 轴序列 + Allan 曲线
    step = max(n // 600, 1)
    charts = {
        "allan": {"tau": taus.tolist(), "x": allan["x"], "y": allan["y"], "z": allan["z"]},
        "gyro_z": {
            "t": (np.arange(0, n, step) * dt).tolist(),
            "dps": np.degrees(gyro[::step, 2]).tolist(),
            "bias_dps": float(g_bias_dps[2]),
        },
    }
    summary = (
        f"静态 {STATIC_SECONDS:.0f}s @ {FS:.0f}Hz: 陀螺零偏 Z = {g_bias_dps[2]:.3f}°/s, "
        f"ARW = {arw_deg_rthr:.2f}°/√h, 零偏不稳定性 ≈ {bi_dph:.1f}°/h; "
        f"加计六位置法完成零偏与比例因子估计。"
    )
    apply = {
        "gyro_bias_dps": g_bias_dps.tolist(),
        "accel_bias": a_bias_est.tolist(),
        "accel_scale": a_scale_est.tolist(),
        "gyro_noise_density_dps": nd_est_dps,
    }
    return finalize("imu", params, checks, charts, apply, summary, t_start, {"samples": n})
