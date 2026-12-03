"""OmniBot-MCT FastAPI + WebSocket 服务中枢。"""

from __future__ import annotations

import asyncio
import math
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from omnibot_mct import __version__
from omnibot_mct.calibration import ALL_KINDS, KIND_LABELS
from omnibot_mct.calibration.common import to_py
from omnibot_mct.config import DEFAULT_CONFIG, MCTConfig
from omnibot_mct.reports import build_report_html
from omnibot_mct.server.runtime import MCTRuntime, Settings
from omnibot_mct.testing import TEST_CASES


class SettingsIn(BaseModel):
    noise_scale: float | None = Field(None, ge=0.1, le=5.0)
    slip_pct: float | None = Field(None, ge=0.0, le=3.0)
    seed: int | None = Field(None, ge=0, le=1_000_000)


class AnalyzeIn(BaseModel):
    spec: dict[str, Any]
    v: float = 0.5
    w: float = 0.3
    vy: float = 0.0
    case: str = "square"


class TestRunIn(BaseModel):
    case: str = "straight"
    condition: str = "nominal"
    repeats: int = Field(1, ge=1, le=20)
    settings: SettingsIn = Field(default_factory=SettingsIn)


class CompareIn(BaseModel):
    case: str = "straight"
    repeats: int = Field(1, ge=1, le=20)
    settings: SettingsIn = Field(default_factory=SettingsIn)


class VersionIn(BaseModel):
    note: str = ""


class DemoIn(BaseModel):
    repeats: int = Field(1, ge=1, le=20)
    settings: SettingsIn = Field(default_factory=SettingsIn)


def create_app(config: MCTConfig | None = None) -> FastAPI:
    cfg = config or DEFAULT_CONFIG
    app = FastAPI(
        title="OmniBot-MCT 衡准智测 · 移动平台建模与传感器标定测试系统",
        version=__version__,
        description="平台建模 (Modeling) · 传感器标定 (Calibration) · 运动测试 (Testing) 一体化工作流",
    )
    rt = MCTRuntime(cfg)
    app.state.runtime = rt
    lock = threading.RLock()

    def settings_of(s: SettingsIn) -> Settings:
        d = rt.default_settings()
        return Settings(
            noise_scale=s.noise_scale if s.noise_scale is not None else d.noise_scale,
            slip_pct=s.slip_pct if s.slip_pct is not None else d.slip_pct,
            seed=s.seed if s.seed is not None else d.seed,
        )

    web_dir: Path = cfg.web_dir
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    # ---------------------------------------------------------------- 错误映射
    @app.exception_handler(KeyError)
    async def _key_err(_: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"detail": str(exc).strip("'\"")}, status_code=404)

    @app.exception_handler(ValueError)
    async def _val_err(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(PermissionError)
    async def _perm_err(_: Request, exc: PermissionError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(LookupError)
    async def _lookup_err(_: Request, exc: LookupError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ValidationError)
    async def _valid_err(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse({"detail": exc.errors()}, status_code=400)

    # ---------------------------------------------------------------- 页面
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/console")
    async def console_page() -> FileResponse:
        return FileResponse(web_dir / "console.html")

    @app.get("/report/{pid}", response_class=HTMLResponse)
    def report_page(pid: str) -> HTMLResponse:
        with lock:
            return HTMLResponse(build_report_html(rt, pid))

    # ---------------------------------------------------------------- 元数据
    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        d = rt.default_settings()
        return {
            "version": __version__,
            "kinds": [{"kind": k, "label": KIND_LABELS[k]} for k in ALL_KINDS],
            "cases": list(TEST_CASES.values()),
            "thresholds": {k: {"pos_m": v[0], "head_deg": v[1], "ate_m": v[2]} for k, v in cfg.thresholds.items()},
            "defaults": {"noise_scale": d.noise_scale, "slip_pct": d.slip_pct, "seed": d.seed},
        }

    # ---------------------------------------------------------------- 平台建模
    @app.get("/api/platforms")
    def list_platforms() -> list[dict[str, Any]]:
        return rt.list_platforms()

    @app.get("/api/platforms/{pid}")
    def get_platform(pid: str) -> dict[str, Any]:
        return rt.get_platform(pid)

    @app.put("/api/platforms/{pid}")
    def update_platform(pid: str, data: dict[str, Any]) -> dict[str, Any]:
        with lock:
            return rt.update_spec(pid, data)

    @app.post("/api/platforms/{pid}/reset-spec")
    def reset_spec(pid: str) -> dict[str, Any]:
        with lock:
            return rt.reset_spec(pid)

    @app.post("/api/platforms/{pid}/versions")
    def save_version(pid: str, body: VersionIn) -> dict[str, Any]:
        with lock:
            return rt.save_version(pid, body.note)

    @app.post("/api/model/analyze")
    def analyze(body: AnalyzeIn) -> dict[str, Any]:
        return rt.analyze(body.spec, body.v, body.w, body.vy, body.case)

    # ---------------------------------------------------------------- 标定
    @app.get("/api/platforms/{pid}/calibration")
    def all_calibrations(pid: str) -> dict[str, Any]:
        return to_py(rt._rec(pid).calibrations)

    @app.post("/api/platforms/{pid}/calibration/{kind}/run")
    def run_calibration(pid: str, kind: str, body: SettingsIn | None = None) -> dict[str, Any]:
        with lock:
            return rt.run_calibration(pid, kind, settings_of(body or SettingsIn()))

    @app.post("/api/platforms/{pid}/calibration/{kind}/apply")
    def apply_calibration(pid: str, kind: str) -> dict[str, Any]:
        with lock:
            return rt.apply_calibration(pid, kind)

    @app.post("/api/platforms/{pid}/calibration/{kind}/revoke")
    def revoke_calibration(pid: str, kind: str) -> dict[str, Any]:
        with lock:
            return rt.revoke_calibration(pid, kind)

    # ---------------------------------------------------------------- 测试
    @app.get("/api/platforms/{pid}/tests")
    def all_tests(pid: str) -> dict[str, Any]:
        return to_py(rt._rec(pid).tests)

    @app.post("/api/platforms/{pid}/tests/run")
    def run_test(pid: str, body: TestRunIn) -> dict[str, Any]:
        with lock:
            return rt.run_test(pid, body.case, body.condition, settings_of(body.settings), body.repeats)

    @app.post("/api/platforms/{pid}/tests/compare")
    def compare_test(pid: str, body: CompareIn) -> dict[str, Any]:
        with lock:
            return to_py(rt.compare_test(pid, body.case, settings_of(body.settings), body.repeats))

    # ---------------------------------------------------------------- 状态 / 诊断 / 演示 / 导出
    @app.get("/api/platforms/{pid}/status")
    def status(pid: str) -> dict[str, Any]:
        with lock:
            return to_py(rt.status(pid))

    @app.get("/api/platforms/{pid}/diagnosis")
    def diagnosis(pid: str) -> list[dict[str, str]]:
        with lock:
            return rt.diagnosis(pid)

    @app.post("/api/platforms/{pid}/demo")
    def demo(pid: str, body: DemoIn | None = None) -> dict[str, Any]:
        b = body or DemoIn()
        with lock:
            return to_py(rt.demo_full(pid, settings_of(b.settings), b.repeats))

    @app.get("/api/platforms/{pid}/export")
    def export(pid: str, fmt: str = "json", download: bool = False) -> Response:
        with lock:
            content, media, filename = rt.export(pid, fmt)
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'} if download else {}
        return Response(content=content, media_type=f"{media}; charset=utf-8", headers=headers)

    @app.post("/api/reset")
    def reset(pid: str | None = None) -> dict[str, Any]:
        with lock:
            return rt.reset(pid)

    # ---------------------------------------------------------------- WebSocket 实时遥测
    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json({"type": "connected", "version": __version__})
        task: asyncio.Task | None = None

        async def stream(msg: dict[str, Any]) -> None:
            try:
                pid = msg.get("platform_id", "MCT-D1")
                case = msg.get("case", "figure8")
                condition = msg.get("condition", "nominal")
                speed = float(msg.get("speed", 2.0))
                s = settings_of(SettingsIn(**(msg.get("settings") or {})))
                run, metrics = await asyncio.to_thread(rt.live_run, pid, case, condition, s)
                n = len(run.v_cmd)
                stride = 5
                frames = list(range(0, n, stride))
                await ws.send_json({"type": "start", "case": case, "condition": condition, "frames": len(frames),
                                    "ideal": to_py(run.ideal[::stride, :2])})
                for k, i in enumerate(frames):
                    await ws.send_json({
                        "type": "frame", "k": k, "t": round(i * run.dt, 3),
                        "gt": to_py(run.gt[i]), "odo": to_py(run.odo[i]),
                        "gyro_dps": math.degrees(float(run.gyro_z[min(i, n - 1)])),
                        "v": float(run.v_cmd[min(i, n - 1)]), "w": float(run.w_cmd[min(i, n - 1)]),
                    })
                    await asyncio.sleep(run.dt * stride / max(speed, 0.1))
                await ws.send_json({"type": "done", "metrics": to_py(metrics)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await ws.send_json({"type": "error", "detail": str(exc)})

        try:
            while True:
                msg = await ws.receive_json()
                kind = msg.get("type")
                if kind == "start":
                    if task and not task.done():
                        task.cancel()
                    task = asyncio.create_task(stream(msg))
                elif kind == "stop":
                    if task and not task.done():
                        task.cancel()
                    await ws.send_json({"type": "stopped"})
        except WebSocketDisconnect:
            pass
        finally:
            if task and not task.done():
                task.cancel()

    return app


app = create_app()
