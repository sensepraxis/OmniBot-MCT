"""传感器标定算法集合。"""

from __future__ import annotations

from typing import Any, Callable

from omnibot_mct.calibration import camera, extrinsic, imu, odometry, timesync
from omnibot_mct.calibration.common import ALL_KINDS, KIND_LABELS
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth


def run_calibration(
    kind: str,
    spec: PlatformSpec,
    truth: SimTruth,
    seed: int,
    noise_scale: float = 1.0,
    slip_pct: float = 0.3,
    dt: float = 0.02,
) -> dict[str, Any]:
    kw = dict(seed=seed, noise_scale=noise_scale, slip_pct=slip_pct, dt=dt)
    if kind == "odometry":
        if spec.chassis_type != "diff":
            raise ValueError("轮速里程计标定当前仅支持差速底盘 (阿克曼 / 全向底盘为二期规划)")
        return odometry.run(spec, truth, **kw)
    if kind == "imu":
        return imu.run(spec, truth, **kw)
    if kind == "camera":
        return camera.run(spec, truth, **kw)
    if kind == "extrinsic_lidar":
        return extrinsic.run(spec, truth, sensor="lidar", **kw)
    if kind == "extrinsic_camera":
        return extrinsic.run(spec, truth, sensor="camera", **kw)
    if kind == "timesync":
        return timesync.run(spec, truth, **kw)
    raise ValueError(f"unknown calibration kind: {kind}")


__all__ = ["ALL_KINDS", "KIND_LABELS", "run_calibration"]
