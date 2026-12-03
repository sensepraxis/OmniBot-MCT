"""参数导出: JSON / YAML / URDF (xacro 风格片段)。无第三方 YAML 依赖。"""

from __future__ import annotations

import json
import math
from typing import Any

from omnibot_mct.schemas.platform import PlatformSpec


def _yaml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    s = str(v)
    if s == "" or any(c in s for c in ":#{}[]&*!|>'\"%@`") or s.strip() != s:
        return json.dumps(s, ensure_ascii=False)
    return s


def to_yaml(data: Any, indent: int = 0) -> str:
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{k}:")
                lines.append(to_yaml(v, indent + 1))
            elif isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}: {'{}' if isinstance(v, dict) else '[]'}")
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                first = True
                for k, v in item.items():
                    prefix = f"{pad}- " if first else f"{pad}  "
                    first = False
                    if isinstance(v, (dict, list)) and v:
                        lines.append(f"{prefix}{k}:")
                        lines.append(to_yaml(v, indent + 2))
                    else:
                        lines.append(f"{prefix}{k}: {_yaml_scalar(v)}")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    else:
        lines.append(f"{pad}{_yaml_scalar(data)}")
    return "\n".join(lines)


def to_urdf(spec: PlatformSpec, calibrated: dict[str, Any] | None = None) -> str:
    """生成包含底盘、车轮与传感器 joint 的 URDF 片段。使用标定后参数 (若存在)。"""
    cal = calibrated or {}
    odo = cal.get("odometry", {})
    r_l = odo.get("wheel_radius_left_m", spec.wheel_radius_m)
    r_r = odo.get("wheel_radius_right_m", spec.wheel_radius_m)
    track = odo.get("track_width_m", spec.track_width_m)
    r_mean = (r_l + r_r) / 2.0
    iz = spec.mass_kg * (spec.length_m**2 + spec.width_m**2) / 12.0
    ix = spec.mass_kg * (spec.width_m**2 + 0.2**2) / 12.0
    iy = spec.mass_kg * (spec.length_m**2 + 0.2**2) / 12.0

    out: list[str] = [
        '<?xml version="1.0"?>',
        f'<robot name="{spec.id}" xmlns:xacro="http://www.ros.org/wiki/xacro">',
        f"  <!-- 由 OmniBot-MCT 衡准智测导出 | 底盘类型: {spec.chassis_type} -->",
        '  <link name="base_link">',
        "    <inertial>",
        f'      <mass value="{spec.mass_kg:.3f}"/>',
        f'      <inertia ixx="{ix:.4f}" iyy="{iy:.4f}" izz="{iz:.4f}" ixy="0" ixz="0" iyz="0"/>',
        "    </inertial>",
        "    <visual><geometry>",
        f'      <box size="{spec.length_m:.3f} {spec.width_m:.3f} 0.20"/>',
        "    </geometry></visual>",
        "  </link>",
    ]
    if spec.chassis_type == "ackermann":
        wheel_defs = [
            ("rear_left_wheel", -spec.wheelbase_m / 2.0, track / 2.0, r_l),
            ("rear_right_wheel", -spec.wheelbase_m / 2.0, -track / 2.0, r_r),
            ("front_left_wheel", spec.wheelbase_m / 2.0, track / 2.0, r_mean),
            ("front_right_wheel", spec.wheelbase_m / 2.0, -track / 2.0, r_mean),
        ]
    elif spec.chassis_type == "omni":
        wheel_defs = [
            ("front_left_wheel", spec.wheelbase_m / 2.0, track / 2.0, r_mean),
            ("front_right_wheel", spec.wheelbase_m / 2.0, -track / 2.0, r_mean),
            ("rear_left_wheel", -spec.wheelbase_m / 2.0, track / 2.0, r_mean),
            ("rear_right_wheel", -spec.wheelbase_m / 2.0, -track / 2.0, r_mean),
        ]
    else:
        wheel_defs = [("left_wheel", 0.0, track / 2.0, r_l), ("right_wheel", 0.0, -track / 2.0, r_r)]
    for name, x, y, radius in wheel_defs:
        out += [
            f'  <link name="{name}"><visual><origin rpy="1.5708 0 0"/><geometry>',
            f'    <cylinder radius="{radius:.5f}" length="0.05"/>',
            "  </geometry></visual></link>",
            f'  <joint name="{name}_joint" type="continuous">',
            '    <parent link="base_link"/>',
            f'    <child link="{name}"/>',
            f'    <origin xyz="{x:.4f} {y:.4f} {radius - 0.0:.5f}" rpy="0 0 0"/>',
            '    <axis xyz="0 1 0"/>',
            "  </joint>",
        ]
    for s in spec.sensors:
        if s.kind == "odom":
            continue
        key = {"lidar": "extrinsic_lidar", "camera": "extrinsic_camera"}.get(s.kind)
        ext = cal.get(key or "", {}) if key else {}
        x = ext.get("x_m", s.x)
        y = ext.get("y_m", s.y)
        yaw = math.radians(ext.get("yaw_deg", s.yaw_deg))
        tag = "calibrated" if ext else "nominal"
        out += [
            f"  <!-- {s.name} ({tag}) -->",
            f'  <link name="{s.id}_link"/>',
            f'  <joint name="{s.id}_joint" type="fixed">',
            '    <parent link="base_link"/>',
            f'    <child link="{s.id}_link"/>',
            f'    <origin xyz="{x:.4f} {y:.4f} {s.z:.4f}" rpy="0 0 {yaw:.5f}"/>',
            "  </joint>",
        ]
    out.append("</robot>")
    return "\n".join(out)


def to_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
