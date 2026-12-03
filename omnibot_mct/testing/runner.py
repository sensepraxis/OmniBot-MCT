"""标准运动测试执行与评估: 执行精度 (GT vs 理想路径) + 里程计精度 (里程计 vs GT)。"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnibot_mct.calibration.common import downsample, to_py
from omnibot_mct.config import DEFAULT_CONFIG
from omnibot_mct.modeling.kinematics import wrap_angle
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth
from omnibot_mct.sim.robot import CtrlParams, MotionRun, execute_motion
from omnibot_mct.testing.trajectories import TEST_CASES, build_commands

METRIC_DEFS = [
    ("exec_pos_err_m", "执行终点位置误差", "m"),
    ("exec_head_err_deg", "执行终点航向误差", "°"),
    ("odo_ate_m", "里程计 ATE RMSE", "m"),
    ("odo_rpe_mm", "里程计 RPE (1s) RMS", "mm"),
    ("odo_end_err_m", "里程计终点误差", "m"),
    ("path_length_m", "实际行驶路程", "m"),
]


def _rpe_rms(gt: np.ndarray, odo: np.ndarray, window: int = 50) -> float:
    if len(gt) <= window:
        return 0.0
    i0 = np.arange(0, len(gt) - window)
    i1 = i0 + window

    def rel(p: np.ndarray) -> np.ndarray:
        c, s = np.cos(p[i0, 2]), np.sin(p[i0, 2])
        dp = p[i1, :2] - p[i0, :2]
        return np.stack([c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1]], axis=1)

    err = rel(gt) - rel(odo)
    return float(np.sqrt(np.mean(np.sum(err * err, axis=1))))


def compute_metrics(run: MotionRun) -> dict[str, float]:
    gt, odo, ideal = run.gt, run.odo, run.ideal
    exec_pos = float(np.linalg.norm(gt[-1, :2] - ideal[-1, :2]))
    exec_head = abs(float(wrap_angle(gt[-1, 2] - ideal[-1, 2])))
    ate = float(np.sqrt(np.mean(np.sum((odo[:, :2] - gt[:, :2]) ** 2, axis=1))))
    odo_end = float(np.linalg.norm(odo[-1, :2] - gt[-1, :2]))
    path = float(np.sum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1)))
    return {
        "exec_pos_err_m": exec_pos,
        "exec_head_err_deg": math.degrees(exec_head),
        "odo_ate_m": ate,
        "odo_rpe_mm": _rpe_rms(gt, odo) * 1000.0,
        "odo_end_err_m": odo_end,
        "path_length_m": path,
    }


def _judge(case: str, m: dict[str, float]) -> list[dict[str, Any]]:
    pos_thr, head_thr, ate_thr = DEFAULT_CONFIG.thresholds[case]
    limits = {"exec_pos_err_m": pos_thr, "exec_head_err_deg": head_thr, "odo_ate_m": ate_thr}
    rows = []
    for key, label, unit in METRIC_DEFS:
        thr = limits.get(key)
        rows.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "value": round(m[key], 4),
                "threshold": thr,
                "ok": True if thr is None else bool(m[key] <= thr),
            }
        )
    return rows


def run_case(
    spec: PlatformSpec,
    truth: SimTruth,
    case: str,
    ctrl: CtrlParams,
    condition: str,
    seed: int,
    noise_scale: float = 1.0,
    slip_pct: float = 0.3,
    repeats: int = 1,
    dt: float = 0.02,
) -> dict[str, Any]:
    if case not in TEST_CASES:
        raise ValueError(f"unknown test case: {case}")
    if spec.chassis_type != "diff":
        raise ValueError("运动测试当前仅支持差速底盘 (阿克曼 / 全向底盘为二期规划)")
    t0 = time.perf_counter()
    v_cmd, w_cmd = build_commands(case, dt)
    repeats = max(1, min(int(repeats), 20))

    runs: list[tuple[MotionRun, dict[str, float]]] = []
    for i in range(repeats):
        rng = np.random.default_rng(seed + i)
        run = execute_motion(spec, truth, v_cmd, w_cmd, ctrl, rng, slip_pct, noise_scale, dt)
        runs.append((run, compute_metrics(run)))

    first_run, first_metrics = runs[0]
    rows = _judge(case, first_metrics)
    passes = [all(r["ok"] for r in _judge(case, m)) for _, m in runs]
    pass_rate = sum(passes) / len(passes)
    if repeats == 1:
        verdict = "pass" if passes[0] else "fail"
    else:
        verdict = "pass" if pass_rate == 1.0 else ("warn" if pass_rate >= 0.6 else "fail")

    stats = None
    if repeats > 1:
        stats = {"n": repeats, "pass_rate": pass_rate, "metrics": {}}
        for key, _, _ in METRIC_DEFS:
            arr = np.array([m[key] for _, m in runs])
            stats["metrics"][key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "max": float(arr.max())}

    paths = {
        "ideal": downsample(first_run.ideal[:, :2], 500).tolist(),
        "gt": downsample(first_run.gt[:, :2], 500).tolist(),
        "odo": downsample(first_run.odo[:, :2], 500).tolist(),
    }
    return to_py(
        {
            "case": case,
            "case_name": TEST_CASES[case]["name"],
            "condition": condition,
            "ctrl": ctrl.as_dict(),
            "verdict": verdict,
            "metrics": rows,
            "stats": stats,
            "paths": paths,
            "duration_s": float(len(v_cmd) * dt),
            "seed": seed,
            "noise_scale": noise_scale,
            "slip_pct": slip_pct,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )
