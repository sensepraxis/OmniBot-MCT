"""OmniBot-MCT 一键启动脚本。

用法:
    python run.py
启动后在浏览器访问 http://127.0.0.1:8100 即可打开衡准智测产品首页与工作台。
"""

from __future__ import annotations

import uvicorn

from omnibot_mct.config import DEFAULT_CONFIG


def main() -> None:
    host, port = DEFAULT_CONFIG.host, DEFAULT_CONFIG.port
    print("=" * 70)
    print("  OmniBot-MCT · 衡准智测 —— 移动平台建模与传感器标定测试系统 v0.1.0")
    print(f"  产品首页:          http://{host}:{port}/")
    print(f"  标定测试工作台:    http://{host}:{port}/console")
    print(f"  OpenAPI 接口文档:  http://{host}:{port}/docs")
    print("  数据源模式:        内置仿真底盘 + 仿真传感器 (零硬件依赖)")
    print("=" * 70)

    uvicorn.run("omnibot_mct.server.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
