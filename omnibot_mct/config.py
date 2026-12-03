"""全局配置管理模块: 支持从环境变量或 .env 文件加载服务参数与验收阈值。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_if_exists(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_exists(PROJECT_ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(slots=True)
class MCTConfig:
    host: str = os.getenv("OMNIBOT_MCT_HOST", "127.0.0.1")
    port: int = int(os.getenv("OMNIBOT_MCT_PORT", "8100"))

    # 仿真扰动默认值
    default_noise_scale: float = _f("OMNIBOT_MCT_NOISE_SCALE", 1.0)
    default_slip_pct: float = _f("OMNIBOT_MCT_SLIP_PCT", 0.2)

    # 仿真时间步长
    dt: float = 0.02

    # 运动测试验收阈值: case -> (执行终点位置误差 m, 执行终点航向误差 deg, 里程计 ATE m)
    thresholds: dict[str, tuple[float, float, float]] = field(
        default_factory=lambda: {
            "straight": (
                _f("OMNIBOT_MCT_STRAIGHT_POS_M", 0.12),
                _f("OMNIBOT_MCT_STRAIGHT_HEAD_DEG", 3.0),
                0.06,
            ),
            "spin": (0.05, _f("OMNIBOT_MCT_SPIN_HEAD_DEG", 3.0), 0.05),
            "square": (_f("OMNIBOT_MCT_SQUARE_POS_M", 0.15), 5.0, 0.08),
            "figure8": (_f("OMNIBOT_MCT_FIGURE8_POS_M", 0.20), 6.0, 0.12),
        }
    )

    # 数据与日志路径
    presets_path: Path = PROJECT_ROOT / "data" / "platform_presets.json"
    history_log_path: Path = PROJECT_ROOT / "logs" / "session_history.jsonl"
    web_dir: Path = PROJECT_ROOT / "web"


DEFAULT_CONFIG = MCTConfig()
