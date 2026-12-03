"""标准测试轨迹与标定激励轨迹生成 (梯形速度曲线, 积分后位移/转角精确)。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TEST_CASES: dict[str, dict[str, Any]] = {
    "straight": {
        "id": "straight",
        "name": "直线 5 m",
        "desc": "以 0.5 m/s 直行 5 m, 检验轮径一致性与航向漂移",
    },
    "spin": {
        "id": "spin",
        "name": "原地旋转 360°",
        "desc": "原地旋转一周, 检验有效轮距 (轴距) 误差",
    },
    "square": {
        "id": "square",
        "name": "方形 2 m x 2 m",
        "desc": "UMBmark 风格方形闭环, 检验系统误差累积与闭合误差",
    },
    "figure8": {
        "id": "figure8",
        "name": "8 字轨迹 (R=1 m)",
        "desc": "左右对称圆弧, 检验左右轮不对称与动态跟踪",
    },
}


def _profile(total: float, vmax: float, acc: float, dt: float) -> np.ndarray:
    """梯形(或三角)速度曲线, 返回非负速度序列, 其积分恰为 total。"""
    total = abs(total)
    if total < 1e-9:
        return np.zeros(0)
    t_acc = vmax / acc
    if total >= vmax * t_acc:
        t_cruise = (total - vmax * t_acc) / vmax
        peak = vmax
    else:
        peak = math.sqrt(total * acc)
        t_acc = peak / acc
        t_cruise = 0.0
    horizon = 2.0 * t_acc + t_cruise
    n = max(int(round(horizon / dt)), 2)
    t = (np.arange(n) + 0.5) * dt
    horizon_actual = n * dt
    v = np.minimum(np.minimum(acc * t, peak), acc * (horizon_actual - t))
    v = np.clip(v, 0.0, None)
    return v * (total / (v.sum() * dt))


class CommandBuilder:
    def __init__(self, dt: float) -> None:
        self.dt = dt
        self._v: list[np.ndarray] = []
        self._w: list[np.ndarray] = []

    def _pause(self, seconds: float = 0.2) -> None:
        n = int(round(seconds / self.dt))
        self._v.append(np.zeros(n))
        self._w.append(np.zeros(n))

    def line(self, dist: float, v: float = 0.5, acc: float = 0.8) -> "CommandBuilder":
        p = _profile(dist, v, acc, self.dt) * math.copysign(1.0, dist)
        self._v.append(p)
        self._w.append(np.zeros_like(p))
        self._pause()
        return self

    def turn(self, angle: float, w: float = 0.7, acc: float = 1.6) -> "CommandBuilder":
        p = _profile(angle, w, acc, self.dt) * math.copysign(1.0, angle)
        self._w.append(p)
        self._v.append(np.zeros_like(p))
        self._pause()
        return self

    def arc(self, radius: float, angle: float, v: float = 0.5, acc: float = 0.8) -> "CommandBuilder":
        dist = radius * abs(angle)
        p = _profile(dist, v, acc, self.dt)
        self._v.append(p)
        self._w.append(p / radius * math.copysign(1.0, angle))
        self._pause()
        return self

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate(self._v), np.concatenate(self._w)


def build_commands(case: str, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """返回 (v_cmd, w_cmd) 序列。case: straight / spin / square / figure8 / calibration。"""
    b = CommandBuilder(dt)
    if case == "straight":
        b.line(5.0)
    elif case == "spin":
        b.turn(2.0 * math.pi, w=0.8)
    elif case == "square":
        for _ in range(4):
            b.line(2.0).turn(math.pi / 2.0)
    elif case == "figure8":
        b.arc(1.0, 2.0 * math.pi).arc(1.0, -2.0 * math.pi)
    elif case == "calibration":
        # 轮速里程计标定激励: 直线 / 原地旋转 / 双向圆弧, 保证左右轮角位移充分去相关
        for _ in range(2):
            b.line(2.0).turn(math.pi).line(2.0).turn(-math.pi)
            b.arc(1.0, 1.5 * math.pi).arc(1.0, -1.5 * math.pi)
            b.turn(2.0 * math.pi, w=0.8).turn(-2.0 * math.pi, w=0.8)
            b.line(-1.5).line(1.5)
            b.arc(0.8, -math.pi).arc(0.8, math.pi)
    else:
        raise ValueError(f"unknown case: {case}")
    return b.build()
