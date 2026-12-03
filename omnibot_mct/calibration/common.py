"""标定结果的统一结构: 参数表 / 质量检查 / 图表数据 / 可应用参数。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

KIND_LABELS: dict[str, str] = {
    "odometry": "轮速里程计标定",
    "imu": "IMU 标定",
    "camera": "相机内参标定",
    "extrinsic_lidar": "激光雷达安装外参",
    "extrinsic_camera": "相机安装外参",
    "timesync": "时间同步检查",
}

ALL_KINDS = list(KIND_LABELS.keys())


def to_py(obj: Any) -> Any:
    """递归把 numpy 类型转换成可 JSON 序列化的 Python 原生类型。"""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_py(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def param(
    key: str,
    label: str,
    value: float,
    unit: str,
    truth: float | None = None,
    std: float | None = None,
    digits: int = 5,
) -> dict[str, Any]:
    err = None if truth is None else float(value) - float(truth)
    err_pct = None
    if truth is not None and abs(truth) > 1e-12:
        err_pct = err / abs(truth) * 100.0
    return {
        "key": key,
        "label": label,
        "value": round(float(value), digits),
        "unit": unit,
        "truth": None if truth is None else round(float(truth), digits),
        "error": None if err is None else round(err, digits),
        "error_pct": None if err_pct is None else round(err_pct, 4),
        "std": None if std is None else round(float(std), digits),
    }


def check(
    name: str,
    value: float,
    threshold: float,
    unit: str,
    sim_only: bool = False,
    digits: int = 4,
) -> dict[str, Any]:
    """质量检查项: 值 <= 阈值 视为合格。sim_only 表示仅在仿真数据源下可用 (需要真值)。"""
    return {
        "name": name,
        "value": round(float(value), digits),
        "threshold": threshold,
        "unit": unit,
        "ok": bool(float(value) <= float(threshold)),
        "sim_only": sim_only,
    }


def finalize(
    kind: str,
    params: list[dict[str, Any]],
    checks: list[dict[str, Any]],
    charts: dict[str, Any],
    apply: dict[str, Any],
    summary: str,
    started: float,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    failed = [c for c in checks if not c["ok"]]
    if not failed:
        verdict = "pass"
    elif len(failed) == 1:
        verdict = "warn"
    else:
        verdict = "fail"
    score = int(round(100.0 * (len(checks) - len(failed)) / max(len(checks), 1)))
    return to_py(
        {
            "kind": kind,
            "title": KIND_LABELS[kind],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "verdict": verdict,
            "score": score,
            "params": params,
            "checks": checks,
            "charts": charts,
            "apply": apply,
            "summary": summary,
            "meta": meta or {},
        }
    )


def downsample(arr: np.ndarray, max_points: int = 400) -> np.ndarray:
    n = len(arr)
    if n <= max_points:
        return arr
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return arr[idx]
