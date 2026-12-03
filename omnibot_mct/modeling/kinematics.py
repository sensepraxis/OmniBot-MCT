"""移动平台运动学 / 简化动力学建模: 差速、阿克曼、麦克纳姆全向三类底盘。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from omnibot_mct.schemas.platform import CHASSIS_LABELS, PlatformSpec

G = 9.80665


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def _rpm(omega_rad_s: float) -> float:
    return omega_rad_s * 60.0 / (2.0 * math.pi)


def min_turn_radius(spec: PlatformSpec) -> float:
    if spec.chassis_type == "ackermann":
        return spec.wheelbase_m / math.tan(math.radians(spec.max_steer_deg))
    return 0.0


def derived_metrics(spec: PlatformSpec) -> dict[str, Any]:
    """由名义参数推导出的关键性能指标与敏感度分析。"""
    r = spec.wheel_radius_m
    b = spec.track_width_m
    ticks = spec.ticks_per_wheel_rev
    circumference = 2.0 * math.pi * r
    footprint_radius = math.hypot(spec.length_m / 2.0, spec.width_m / 2.0)
    inertia_z = spec.mass_kg * (spec.length_m**2 + spec.width_m**2) / 12.0
    mu = 0.5
    stop_dist = spec.max_speed_mps**2 / (2.0 * mu * G)

    if spec.chassis_type == "diff":
        wheel_max = (spec.max_speed_mps + spec.max_yaw_rate_rps * b / 2.0) / r
    elif spec.chassis_type == "ackermann":
        wheel_max = (spec.max_speed_mps + spec.max_yaw_rate_rps * b / 2.0) / r
    else:
        k = (spec.wheelbase_m + b) / 2.0
        wheel_max = (spec.max_speed_mps * math.sqrt(2.0) + spec.max_yaw_rate_rps * k) / r

    r_min = min_turn_radius(spec)
    if spec.chassis_type == "ackermann" and r_min > 0:
        yaw_cap = min(spec.max_yaw_rate_rps, spec.max_speed_mps / r_min)
    else:
        yaw_cap = spec.max_yaw_rate_rps

    # 敏感度: 1% 轮径差 -> 5 m 直行航向/横向偏移; 1% 轮距误差 -> 360 deg 原地转角误差
    d = 5.0
    head_err = 0.01 * d / b
    sensitivity = {
        "radius_mismatch_1pct_heading_deg_5m": round(math.degrees(head_err), 2),
        "radius_mismatch_1pct_lateral_m_5m": round(d * head_err / 2.0, 3),
        "track_error_1pct_spin360_deg": 3.6,
        "encoder_resolution_mm": round(circumference / ticks * 1000.0, 5),
    }

    return {
        "chassis_label": CHASSIS_LABELS[spec.chassis_type],
        "ticks_per_wheel_rev": round(ticks, 1),
        "wheel_circumference_m": round(circumference, 4),
        "tick_resolution_mm": round(circumference / ticks * 1000.0, 5),
        "max_wheel_speed_rad_s": round(wheel_max, 2),
        "max_wheel_rpm": round(_rpm(wheel_max), 1),
        "min_turn_radius_m": round(r_min, 3),
        "turn_in_place": spec.chassis_type != "ackermann",
        "omnidirectional": spec.chassis_type == "omni",
        "max_yaw_rate_rps": round(yaw_cap, 3),
        "footprint_radius_m": round(footprint_radius, 3),
        "inertia_z_kgm2": round(inertia_z, 3),
        "stop_distance_m": round(stop_dist, 3),
        "sensitivity": sensitivity,
    }


def wheel_speeds(spec: PlatformSpec, v: float, w: float, vy: float = 0.0) -> dict[str, Any]:
    """逆运动学: 由底盘速度指令 (v, w[, vy]) 求各轮角速度 / 转向角。"""
    r = spec.wheel_radius_m
    b = spec.track_width_m
    out: dict[str, Any] = {"unit": "rad/s", "wheels": [], "steer": [], "feasible": True, "note": "指令可达"}

    def add(name: str, omega: float) -> None:
        out["wheels"].append({"name": name, "rad_s": round(omega, 3), "rpm": round(_rpm(omega), 1)})

    if spec.chassis_type == "diff":
        add("左轮", (v - w * b / 2.0) / r)
        add("右轮", (v + w * b / 2.0) / r)
        if abs(vy) > 1e-9:
            out["feasible"] = False
            out["note"] = "差速底盘不支持横向速度"
    elif spec.chassis_type == "ackermann":
        L = spec.wheelbase_m
        add("后左轮", (v - w * b / 2.0) / r)
        add("后右轮", (v + w * b / 2.0) / r)
        if abs(vy) > 1e-9:
            out["feasible"] = False
            out["note"] = "阿克曼底盘不支持横向速度"
        if abs(v) < 1e-6:
            if abs(w) > 1e-6:
                out["feasible"] = False
                out["note"] = "阿克曼底盘无法原地转向 (v=0)"
            out["steer"] = [{"name": "前左转向", "deg": 0.0}, {"name": "前右转向", "deg": 0.0}]
        else:
            delta = math.atan(w * L / v)
            limit = math.radians(spec.max_steer_deg)
            if abs(delta) > limit:
                out["feasible"] = False
                out["note"] = f"转向角 {math.degrees(delta):.1f}° 超出极限 ±{spec.max_steer_deg:.0f}°"
            if abs(w) < 1e-9:
                dl = dr = 0.0
            else:
                radius = v / w
                dl = math.atan(L / (radius - b / 2.0))
                dr = math.atan(L / (radius + b / 2.0))
            out["steer"] = [
                {"name": "前左转向", "deg": round(math.degrees(dl), 2)},
                {"name": "前右转向", "deg": round(math.degrees(dr), 2)},
            ]
    else:
        k = (spec.wheelbase_m + b) / 2.0
        add("左前轮", (v - vy - k * w) / r)
        add("右前轮", (v + vy + k * w) / r)
        add("左后轮", (v + vy - k * w) / r)
        add("右后轮", (v - vy + k * w) / r)

    if out["feasible"]:
        peak = max(abs(x["rad_s"]) for x in out["wheels"])
        rated = derived_metrics(spec)["max_wheel_speed_rad_s"]
        if peak > rated * 1.0001:
            out["feasible"] = False
            out["note"] = f"轮速 {peak:.1f} rad/s 超出额定 {rated:.1f} rad/s"
    return out


def integrate_pose(v: np.ndarray, w: np.ndarray, dt: float, vy: np.ndarray | None = None) -> np.ndarray:
    """中点法积分机体速度 -> 世界系位姿 (N+1, 3): x, y, yaw。"""
    n = len(v)
    pose = np.zeros((n + 1, 3))
    vy_arr = np.zeros(n) if vy is None else vy
    for k in range(n):
        th_mid = pose[k, 2] + 0.5 * w[k] * dt
        pose[k + 1, 0] = pose[k, 0] + (v[k] * math.cos(th_mid) - vy_arr[k] * math.sin(th_mid)) * dt
        pose[k + 1, 1] = pose[k, 1] + (v[k] * math.sin(th_mid) + vy_arr[k] * math.cos(th_mid)) * dt
        pose[k + 1, 2] = pose[k, 2] + w[k] * dt
    return pose


def check_reachability(spec: PlatformSpec, v: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    """检查一条 (v, w) 指令序列在该底盘下的可达性。"""
    v_over = float(np.mean(np.abs(v) > spec.max_speed_mps * 1.001))
    w_over = float(np.mean(np.abs(w) > spec.max_yaw_rate_rps * 1.001))
    notes: list[str] = []
    ok = True
    if v_over > 0:
        ok = False
        notes.append(f"{v_over * 100:.0f}% 的时间线速度超限")
    if w_over > 0:
        ok = False
        notes.append(f"{w_over * 100:.0f}% 的时间角速度超限")
    if spec.chassis_type == "ackermann":
        r_min = min_turn_radius(spec)
        turning = np.abs(w) > 1e-6
        if np.any(turning):
            vt = np.abs(v[turning])
            need = np.where(vt > 1e-6, vt / np.maximum(np.abs(w[turning]), 1e-9), 0.0)
            bad = float(np.mean(need < r_min * 0.999))
            if bad > 0:
                ok = False
                notes.append(f"{bad * 100:.0f}% 的转向段小于最小转弯半径 {r_min:.2f} m (无法原地转向)")
    return {"reachable": ok, "notes": notes or ["指令序列在该底盘约束内可达"]}
