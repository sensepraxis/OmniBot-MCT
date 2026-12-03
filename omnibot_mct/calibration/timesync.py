"""多传感器时间同步检查: 陀螺 z 轴角速度 与 轮速里程计角速度 的互相关时间偏移 + 抖动 / 丢包统计。"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import check, finalize, param
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth

FS_IMU = 100.0
FS_ODO = 50.0
DURATION = 60.0
UPS = 1000  # 互相关使用的重采样频率 (Hz)


def _omega(t: np.ndarray) -> np.ndarray:
    """宽带激励的角速度 (正弦叠加), 峰值 < 1.5 rad/s, 保证互相关峰尖锐。"""
    return (
        0.50 * np.sin(2 * math.pi * 0.20 * t)
        + 0.40 * np.sin(2 * math.pi * 0.70 * t + 1.0)
        + 0.30 * np.sin(2 * math.pi * 1.30 * t + 2.0)
        + 0.20 * np.sin(2 * math.pi * 2.10 * t + 0.5)
    )


def estimate_lag(ref: np.ndarray, sig: np.ndarray, fs: float, max_lag_s: float = 0.3) -> tuple[float, float, np.ndarray, np.ndarray]:
    """返回 sig 相对 ref 的滞后 (s, 正值=sig 滞后), 归一化峰值, 以及互相关曲线 (lag_s, corr)。"""
    ref = ref - ref.mean()
    sig = sig - sig.mean()
    ml = int(max_lag_s * fs)
    lags = np.arange(-ml, ml + 1)
    n = len(ref)
    norm = math.sqrt(float(ref @ ref) * float(sig @ sig)) + 1e-18
    corr = np.zeros(len(lags))
    for idx, k in enumerate(lags):
        if k >= 0:
            corr[idx] = float(ref[: n - k] @ sig[k:])
        else:
            corr[idx] = float(ref[-k:] @ sig[: n + k])
    corr /= norm
    j = int(np.argmax(corr))
    if 0 < j < len(corr) - 1:
        y0, y1, y2 = corr[j - 1], corr[j], corr[j + 1]
        denom = y0 - 2.0 * y1 + y2
        frac = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
    else:
        frac = 0.0
    return (lags[j] + frac) / fs, float(corr[j]), lags / fs, corr


def run(
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    delta = truth.imu_odom_offset_ms / 1000.0
    jitter_s = truth.timestamp_jitter_ms / 1000.0 * noise_scale

    # IMU 流 (100 Hz)
    t_imu = np.arange(0.0, DURATION, 1.0 / FS_IMU)
    nd = math.radians(truth.gyro_noise_density_dps) * noise_scale
    gyro = _omega(t_imu) + math.radians(truth.gyro_bias_dps[2]) + rng.normal(0.0, nd * math.sqrt(FS_IMU), len(t_imu))

    # 里程计流 (50 Hz): 驱动按名义周期打戳, 实际采样含抖动与固定滞后, 且有丢包
    t_nom = np.arange(0.0, DURATION, 1.0 / FS_ODO)
    t_recv = t_nom + rng.normal(0.0, jitter_s, len(t_nom))
    keep = rng.random(len(t_nom)) > truth.drop_rate
    odo_w = _omega(t_recv - delta) + rng.normal(0.0, 0.005 * noise_scale, len(t_nom))
    t_nom_k, odo_w_k, t_recv_k = t_nom[keep], odo_w[keep], t_recv[keep]

    # 统一重采样到 1 kHz 后做互相关
    t_grid = np.arange(0.0, DURATION, 1.0 / UPS)
    ref = np.interp(t_grid, t_imu, gyro)
    sig = np.interp(t_grid, t_nom_k, odo_w_k)
    lag, peak, lag_axis, corr = estimate_lag(ref, sig, UPS)

    # 分段估计 -> 稳定性
    seg = len(t_grid) // 4
    seg_lags = [estimate_lag(ref[i * seg : (i + 1) * seg], sig[i * seg : (i + 1) * seg], UPS)[0] for i in range(4)]
    seg_std_ms = float(np.std(seg_lags)) * 1000.0

    intervals = np.diff(t_recv_k)
    expect = 1.0 / FS_ODO
    n_drop = int(np.sum(intervals > 1.5 * expect + 3 * jitter_s))
    drop_rate = n_drop / max(len(t_nom), 1) * 100.0
    interval_std_ms = float(np.std(intervals[intervals < 1.5 * expect + 3 * jitter_s])) * 1000.0
    rate_hz = 1.0 / float(np.mean(intervals))

    lag_ms = lag * 1000.0
    params = [
        param("imu_odom_offset_ms", "IMU-里程计时间偏移", lag_ms, "ms", truth.imu_odom_offset_ms, seg_std_ms, 3),
        param("odom_rate_hz", "里程计实际频率", rate_hz, "Hz", FS_ODO, None, 3),
        param("interval_jitter_ms", "接收间隔抖动 σ", interval_std_ms, "ms", None, None, 3),
        param("drop_rate_pct", "丢包率", drop_rate, "%", truth.drop_rate * 100.0, None, 3),
    ]
    checks = [
        check("互相关峰值不足 (需≥0.90)", max(0.0, 0.90 - peak), 0.0, ""),
        check("分段偏移估计标准差", seg_std_ms, 1.5, "ms"),
        check("接收间隔抖动", interval_std_ms, 5.0, "ms"),
        check("丢包率", drop_rate, 1.0, "%"),
        check("时间偏移估计与仿真真值偏差", abs(lag_ms - truth.imu_odom_offset_ms), 1.5, "ms", sim_only=True),
    ]

    s = max(len(lag_axis) // 300, 1)
    sd = max(len(t_grid) // 700, 1)
    charts = {
        "xcorr": {"lag_ms": (lag_axis[::s] * 1000.0).tolist(), "corr": corr[::s].tolist(), "peak_ms": lag_ms},
        "signals": {
            "t": t_grid[: 12 * UPS : sd].tolist(),
            "imu": ref[: 12 * UPS : sd].tolist(),
            "odom": sig[: 12 * UPS : sd].tolist(),
        },
    }
    action = "建议在融合前对里程计流做时间补偿" if abs(lag_ms) > 10.0 else "无需补偿"
    summary = (
        f"里程计相对 IMU 滞后 {lag_ms:.1f}ms (分段 σ={seg_std_ms:.2f}ms, 峰值 {peak:.3f}); "
        f"接收间隔抖动 {interval_std_ms:.2f}ms, 丢包 {drop_rate:.2f}%。{action}。"
    )
    apply = {"imu_odom_offset_ms": lag_ms}
    return finalize("timesync", params, checks, charts, apply, summary, t_start, {"corr_peak": peak})
