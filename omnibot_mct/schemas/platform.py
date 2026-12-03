"""平台建模数据契约: 底盘规格、传感器挂载、仿真隐藏真值。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ChassisType = Literal["diff", "ackermann", "omni"]
SensorKind = Literal["imu", "lidar", "camera", "odom"]

CHASSIS_LABELS: dict[str, str] = {
    "diff": "差速底盘",
    "ackermann": "阿克曼底盘",
    "omni": "麦克纳姆全向底盘",
}


class SensorMount(BaseModel):
    """传感器在 base_link 下的名义安装位姿 (平面: x, y, yaw)。"""

    id: str
    kind: SensorKind
    name: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw_deg: float = 0.0


class PlatformSpec(BaseModel):
    """移动平台参数化模型 (名义参数, 即 URDF / 控制器当前使用的参数)。"""

    id: str
    name: str
    chassis_type: ChassisType = "diff"
    wheel_radius_m: float = Field(0.075, gt=0.01, lt=0.5)
    track_width_m: float = Field(0.40, gt=0.1, lt=1.5)
    wheelbase_m: float = Field(0.30, gt=0.1, lt=2.0)
    gear_ratio: float = Field(20.0, gt=1.0, lt=500.0)
    encoder_cpr: int = Field(1024, gt=16, lt=100000)
    mass_kg: float = Field(35.0, gt=1.0, lt=500.0)
    length_m: float = Field(0.55, gt=0.2, lt=2.0)
    width_m: float = Field(0.46, gt=0.2, lt=1.5)
    max_speed_mps: float = Field(1.0, gt=0.1, lt=5.0)
    max_yaw_rate_rps: float = Field(1.5, gt=0.1, lt=6.0)
    max_steer_deg: float = Field(32.0, gt=5.0, lt=60.0)
    sensors: list[SensorMount] = Field(default_factory=list)

    @property
    def ticks_per_wheel_rev(self) -> float:
        """四倍频编码器: 每轮转一圈的 tick 数。"""
        return float(self.encoder_cpr) * 4.0 * float(self.gear_ratio)


class SimTruth(BaseModel):
    """仿真数据源的隐藏真值 (用于验证标定算法估计精度; 实机接入时由 GT 设备替代)。"""

    wheel_scale_l: float = 1.006
    wheel_scale_r: float = 0.995
    track_scale: float = 1.030

    gyro_bias_dps: list[float] = Field(default_factory=lambda: [0.12, -0.07, 0.20])
    gyro_noise_density_dps: float = 0.015  # deg/s/sqrt(Hz)
    gyro_rate_walk_dps: float = 0.00012  # deg/s/sqrt(s)
    accel_bias: list[float] = Field(default_factory=lambda: [0.030, -0.020, 0.050])
    accel_scale: list[float] = Field(default_factory=lambda: [1.004, 0.997, 1.006])
    accel_noise_density: float = 0.0015  # m/s^2/sqrt(Hz)

    cam_fx: float = 918.4
    cam_fy: float = 914.9
    cam_cx: float = 648.2
    cam_cy: float = 352.7
    cam_k1: float = -0.182
    cam_k2: float = 0.046
    image_w: int = 1280
    image_h: int = 720

    # 传感器真实安装位姿相对名义值的偏移: mount_id -> [dx(m), dy(m), dyaw(deg)]
    mount_offsets: dict[str, list[float]] = Field(
        default_factory=lambda: {
            "lidar_front": [0.012, 0.009, 1.8],
            "cam_front": [-0.008, -0.006, -2.1],
        }
    )

    imu_odom_offset_ms: float = 32.0
    timestamp_jitter_ms: float = 1.8
    drop_rate: float = 0.002


class PlatformVersion(BaseModel):
    version: str
    note: str
    created_at: str
    spec: PlatformSpec
