"""仿真 "真实机器人": 使用隐藏真值 (轮径/轮距误差、滑移) 执行控制指令, 产出编码器 / 陀螺 / GT 轨迹。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from omnibot_mct.modeling.kinematics import integrate_pose, wrap_angle
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth


@dataclass
class CtrlParams:
    """控制器 / 里程计当前使用的底盘参数 (名义值或标定值)。"""

    r_l: float
    r_r: float
    b: float

    @classmethod
    def nominal(cls, spec: PlatformSpec) -> "CtrlParams":
        return cls(spec.wheel_radius_m, spec.wheel_radius_m, spec.track_width_m)

    def as_dict(self) -> dict[str, float]:
        return {"wheel_radius_left_m": self.r_l, "wheel_radius_right_m": self.r_r, "track_width_m": self.b}


@dataclass
class MotionRun:
    dt: float
    v_cmd: np.ndarray
    w_cmd: np.ndarray
    ideal: np.ndarray  # 理想指令积分轨迹 (N+1, 3)
    gt: np.ndarray  # 真实轨迹 (N+1, 3)
    odo: np.ndarray  # 里程计估计轨迹 (N+1, 3)
    ticks_l: np.ndarray  # 编码器累计 tick (N+1,)
    ticks_r: np.ndarray
    gyro_z: np.ndarray  # 陀螺仪 z 轴测量 rad/s (N,)
    ctrl: CtrlParams

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.gt)) * self.dt


def _ar1_noise(rng: np.random.Generator, n: int, sigma_ss: float, tau: float, dt: float) -> np.ndarray:
    phi = math.exp(-dt / tau)
    drive = rng.normal(0.0, sigma_ss * math.sqrt(1.0 - phi * phi), n)
    out = np.zeros(n)
    for k in range(1, n):
        out[k] = phi * out[k - 1] + drive[k]
    return out


def odometry_from_ticks(
    ticks_l: np.ndarray, ticks_r: np.ndarray, tpr: float, ctrl: CtrlParams, dt: float
) -> np.ndarray:
    dphi_l = np.diff(ticks_l) * (2.0 * math.pi / tpr)
    dphi_r = np.diff(ticks_r) * (2.0 * math.pi / tpr)
    v = (ctrl.r_l * dphi_l + ctrl.r_r * dphi_r) / (2.0 * dt)
    w = (ctrl.r_r * dphi_r - ctrl.r_l * dphi_l) / (ctrl.b * dt)
    return integrate_pose(v, w, dt)


def execute_motion(
    spec: PlatformSpec,
    truth: SimTruth,
    v_cmd: np.ndarray,
    w_cmd: np.ndarray,
    ctrl: CtrlParams,
    rng: np.random.Generator,
    slip_pct: float = 0.3,
    noise_scale: float = 1.0,
    dt: float = 0.02,
) -> MotionRun:
    n = len(v_cmd)
    tpr = spec.ticks_per_wheel_rev

    # 控制器: 用 ctrl 参数做逆运动学, 得到期望轮角速度
    wl = (v_cmd - w_cmd * ctrl.b / 2.0) / ctrl.r_l
    wr = (v_cmd + w_cmd * ctrl.b / 2.0) / ctrl.r_r

    # 真实底盘: 轮径 / 轮距带有隐藏误差, 并叠加随机 + 低频滑移
    sigma = max(slip_pct, 0.0) / 100.0
    slip_l = rng.normal(0.0, sigma, n) + _ar1_noise(rng, n, 0.4 * sigma, 1.0, dt)
    slip_r = rng.normal(0.0, sigma, n) + _ar1_noise(rng, n, 0.4 * sigma, 1.0, dt)
    r_l_true = spec.wheel_radius_m * truth.wheel_scale_l * (1.0 + slip_l)
    r_r_true = spec.wheel_radius_m * truth.wheel_scale_r * (1.0 + slip_r)
    b_true = spec.track_width_m * truth.track_scale

    v_true = (r_l_true * wl + r_r_true * wr) / 2.0
    w_true = (r_r_true * wr - r_l_true * wl) / b_true
    gt = integrate_pose(v_true, w_true, dt)

    # 编码器 (量化)
    phi_l = np.concatenate([[0.0], np.cumsum(wl * dt)])
    phi_r = np.concatenate([[0.0], np.cumsum(wr * dt)])
    ticks_l = np.round(phi_l * tpr / (2.0 * math.pi))
    ticks_r = np.round(phi_r * tpr / (2.0 * math.pi))
    odo = odometry_from_ticks(ticks_l, ticks_r, tpr, ctrl, dt)

    # 陀螺 (z 轴)
    fs = 1.0 / dt
    nd = math.radians(truth.gyro_noise_density_dps) * noise_scale
    bias_z = math.radians(truth.gyro_bias_dps[2])
    gyro_z = w_true + bias_z + rng.normal(0.0, nd * math.sqrt(fs), n)

    ideal = integrate_pose(v_cmd, w_cmd, dt)
    return MotionRun(
        dt=dt,
        v_cmd=v_cmd,
        w_cmd=w_cmd,
        ideal=ideal,
        gt=gt,
        odo=odo,
        ticks_l=ticks_l,
        ticks_r=ticks_r,
        gyro_z=gyro_z,
        ctrl=ctrl,
    )


def measure_gt(gt: np.ndarray, rng: np.random.Generator, noise_scale: float = 1.0) -> np.ndarray:
    """模拟外部 GT 测量设备 (动捕 / 全站仪): 位置 1.5 mm, 航向 0.03 deg。"""
    noisy = gt.copy()
    noisy[:, 0:2] += rng.normal(0.0, 0.0015 * noise_scale, size=(len(gt), 2))
    noisy[:, 2] += rng.normal(0.0, math.radians(0.03) * noise_scale, size=len(gt))
    noisy[:, 2] = np.asarray(wrap_angle(noisy[:, 2]))
    return noisy
