"""诊断规则库: 由标定结果 / 测试结果推导出可执行的故障定位与整改建议。"""

from __future__ import annotations

import math
from typing import Any

from omnibot_mct.calibration.common import ALL_KINDS, KIND_LABELS
from omnibot_mct.schemas.platform import PlatformSpec
from omnibot_mct.testing.trajectories import TEST_CASES


def _p(result: dict[str, Any], key: str) -> float | None:
    for item in result.get("params", []):
        if item["key"] == key:
            return item["value"]
    return None


def _finding(level: str, source: str, title: str, detail: str, action: str) -> dict[str, str]:
    return {"level": level, "source": source, "title": title, "detail": detail, "action": action}


def diagnose(
    spec: PlatformSpec,
    calibrations: dict[str, dict[str, Any]],
    applied: dict[str, Any],
    tests: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []

    # 1. 里程计
    odo = calibrations.get("odometry")
    if odo:
        r_l, r_r, b = (_p(odo, k) for k in ("wheel_radius_left_m", "wheel_radius_right_m", "track_width_m"))
        if None not in (r_l, r_r, b):
            mean_r = (r_l + r_r) / 2.0
            mismatch = (r_l - r_r) / mean_r * 100.0
            if abs(mismatch) > 0.5:
                drift = math.degrees(abs(mismatch) / 100.0 * 5.0 / b)
                out.append(_finding(
                    "warn", "里程计",
                    f"左右轮有效半径相差 {mismatch:+.2f}%",
                    f"直行 5 m 将产生约 {drift:.1f}° 航向漂移, 横向偏移约 {5.0 * math.radians(drift) / 2.0:.2f} m。",
                    "检查轮胎磨损 / 气压 / 负载分布; 应用里程计标定结果以补偿。",
                ))
            ratio = (spec.track_width_m / b - 1.0) * 360.0
            if abs(b / spec.track_width_m - 1.0) > 0.01:
                out.append(_finding(
                    "warn", "里程计",
                    f"有效轮距比名义值{'大' if b > spec.track_width_m else '小'} {abs(b / spec.track_width_m - 1) * 100:.1f}%",
                    f"原地旋转 360° 实际转角误差约 {ratio:+.1f}° (打滑与轮胎接地宽度导致等效轮距变化)。",
                    "把有效轮距写入控制器与 URDF; 复核轮胎接地宽度与地面摩擦。",
                ))
            if "odometry" not in applied:
                out.append(_finding("info", "里程计", "里程计标定结果尚未应用到平台",
                                    "当前运动控制仍使用名义轮径 / 轮距。", "在「传感器标定」页点击「应用到平台」。"))

    # 2. IMU
    imu = calibrations.get("imu")
    if imu:
        bz = _p(imu, "gyro_bias_z_dps")
        if bz is not None and abs(bz) > 0.1:
            out.append(_finding(
                "warn", "IMU", f"陀螺 Z 轴零偏 {bz:+.3f}°/s",
                f"静止状态下航向每分钟漂移约 {abs(bz) * 60:.1f}°。",
                "上电静置时做零偏估计并补偿; 融合滤波中把零偏作为状态量在线估计。",
            ))
        bi = _p(imu, "gyro_bias_instability_dph")
        if bi is not None and bi > 20:
            out.append(_finding("warn", "IMU", f"零偏不稳定性 {bi:.1f}°/h 偏高",
                                "长时间纯惯性推算不可信。", "更换更高等级 IMU 或加入视觉 / 激光约束。"))
        if imu["verdict"] == "pass":
            out.append(_finding("ok", "IMU", "IMU 噪声与零偏指标合格", imu["summary"], "无需处理。"))

    # 3. 相机
    cam = calibrations.get("camera")
    if cam:
        reproj = cam["charts"].get("rms_stages", {}).get("refined")
        if reproj is not None and reproj > 0.5:
            out.append(_finding("warn", "相机", f"重投影误差 {reproj:.2f}px 偏大",
                                "角点检测噪声或标定板覆盖 / 倾角不足。",
                                "补拍边缘与大倾角视图, 保证棋盘格平整, 重新标定。"))
        elif reproj is not None:
            out.append(_finding("ok", "相机", f"相机内参重投影误差 {reproj:.2f}px", cam["summary"], "无需处理。"))

    # 4. 外参
    for kind in ("extrinsic_lidar", "extrinsic_camera"):
        ext = calibrations.get(kind)
        if not ext:
            continue
        nominal = ext["charts"]["nominal"]
        est = ext["charts"]["estimated"]
        dxy = math.hypot(est["x"] - nominal["x"], est["y"] - nominal["y"]) * 1000.0
        dyaw = est["yaw_deg"] - nominal["yaw_deg"]
        if dxy > 10.0 or abs(dyaw) > 1.0:
            out.append(_finding(
                "warn", KIND_LABELS[kind],
                f"实际安装与名义值偏差 {dxy:.1f} mm / {dyaw:+.2f}°",
                "使用名义外参会让建图 / 定位出现系统性错位 (远距离障碍物尤其明显)。",
                "把标定外参写入 URDF / TF; 复核安装支架的重复定位精度。",
            ))

    # 5. 时间同步
    ts = calibrations.get("timesync")
    if ts:
        off = _p(ts, "imu_odom_offset_ms")
        jit = _p(ts, "interval_jitter_ms")
        if off is not None and abs(off) > 10.0:
            out.append(_finding(
                "warn", "时间同步", f"里程计相对 IMU 滞后 {off:+.1f} ms",
                "不补偿会让 IMU-里程计融合在转弯时产生航向振荡 / 外参估计偏差。",
                "在驱动层使用硬件时间戳, 或在融合前按该偏移做时间补偿。",
            ))
        if jit is not None and jit > 5.0:
            out.append(_finding("warn", "时间同步", f"接收间隔抖动 {jit:.1f} ms",
                                "通信链路或系统调度不稳定。", "提高采集线程优先级 / 使用实时内核。"))

    # 6. 运动测试
    for case in TEST_CASES:
        nom = tests.get(f"{case}:nominal")
        cal = tests.get(f"{case}:calibrated")
        name = TEST_CASES[case]["name"]
        if nom and nom["verdict"] != "pass":
            worst = next((m for m in nom["metrics"] if not m["ok"]), None)
            detail = f"{worst['label']} {worst['value']}{worst['unit']} 超过阈值 {worst['threshold']}{worst['unit']}。" if worst else ""
            out.append(_finding("error", "运动测试", f"{name}: 名义参数下未达标", detail,
                                "运行里程计标定并应用后重测。" if "odometry" not in applied else "复核标定数据质量。"))
        if cal:
            if cal["verdict"] == "pass":
                if nom and nom["verdict"] != "pass":
                    gain = nom["metrics"][0]["value"] / max(cal["metrics"][0]["value"], 1e-6)
                    out.append(_finding("ok", "运动测试", f"{name}: 标定后达标", f"执行终点位置误差改善约 {gain:.0f} 倍。", "纳入回归基线。"))
            else:
                out.append(_finding("error", "运动测试", f"{name}: 标定后仍未达标", "残余误差可能来自滑移 / 地面条件。",
                                    "降低滑移、清洁地面或提高标定数据质量后重测。"))

    # 7. 未完成的标定
    missing = [KIND_LABELS[k] for k in ALL_KINDS if k not in calibrations and not (k == "odometry" and spec.chassis_type != "diff")]
    if missing:
        out.append(_finding("info", "流程完整性", f"尚有 {len(missing)} 项标定未执行", "、".join(missing), "按向导依次完成, 或使用「一键演示」。"))
    if spec.chassis_type != "diff":
        out.append(_finding("info", "平台能力", f"{spec.chassis_type} 底盘的里程计标定与运动测试为二期规划",
                            "当前版本已支持其运动学建模与 IMU / 相机 / 外参 / 时间同步标定。", "可先使用差速底盘预设体验完整流程。"))

    order = {"error": 0, "warn": 1, "info": 2, "ok": 3}
    out.sort(key=lambda f: order[f["level"]])
    return out
