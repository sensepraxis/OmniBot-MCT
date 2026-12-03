"""MCT 运行时: 平台注册 / 版本管理 / 标定与测试编排 / 诊断 / 一键演示流程。"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from omnibot_mct.calibration import ALL_KINDS, KIND_LABELS, run_calibration
from omnibot_mct.calibration.common import to_py
from omnibot_mct.config import DEFAULT_CONFIG, MCTConfig
from omnibot_mct.diagnosis import diagnose
from omnibot_mct.modeling.exporter import to_json, to_urdf, to_yaml
from omnibot_mct.modeling.kinematics import (
    check_reachability,
    derived_metrics,
    integrate_pose,
    wheel_speeds,
)
from omnibot_mct.schemas.platform import CHASSIS_LABELS, PlatformSpec, SimTruth
from omnibot_mct.sim.robot import CtrlParams, execute_motion
from omnibot_mct.testing import TEST_CASES, build_commands, run_case
from omnibot_mct.testing.runner import compute_metrics

GEOMETRY_FIELDS = ("chassis_type", "wheel_radius_m", "track_width_m", "wheelbase_m", "gear_ratio", "encoder_cpr")


@dataclass
class Settings:
    noise_scale: float = 1.0
    slip_pct: float = 0.2
    seed: int = 7


@dataclass
class PlatformRecord:
    spec: PlatformSpec
    preset: PlatformSpec
    truth: SimTruth
    versions: list[dict[str, Any]] = field(default_factory=list)
    calibrations: dict[str, dict[str, Any]] = field(default_factory=dict)
    applied: dict[str, dict[str, Any]] = field(default_factory=dict)
    tests: dict[str, dict[str, Any]] = field(default_factory=dict)


class MCTRuntime:
    def __init__(self, config: MCTConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.platforms: dict[str, PlatformRecord] = {}
        self.events: list[dict[str, Any]] = []
        self._load_presets()

    # ------------------------------------------------------------------ 初始化
    def _load_presets(self) -> None:
        raw = json.loads(self.config.presets_path.read_text(encoding="utf-8"))
        for item in raw:
            spec = PlatformSpec(**item["spec"])
            truth = SimTruth(**item.get("truth", {}))
            rec = PlatformRecord(spec=spec, preset=spec.model_copy(deep=True), truth=truth)
            self._commit_version(rec, "预设初始版本")
            self.platforms[spec.id] = rec

    def default_settings(self) -> Settings:
        return Settings(noise_scale=self.config.default_noise_scale, slip_pct=self.config.default_slip_pct)

    # ------------------------------------------------------------------ 工具
    def _rec(self, pid: str) -> PlatformRecord:
        if pid not in self.platforms:
            raise KeyError(f"平台不存在: {pid}")
        return self.platforms[pid]

    def _log(self, etype: str, pid: str, summary: str, **extra: Any) -> None:
        evt = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "type": etype, "platform": pid, "summary": summary, **extra}
        self.events.append(evt)
        self.events = self.events[-200:]
        try:
            self.config.history_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.config.history_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(to_py(evt), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _commit_version(self, rec: PlatformRecord, note: str) -> dict[str, Any]:
        ver = {
            "version": f"v{len(rec.versions) + 1}",
            "note": note,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "spec": rec.spec.model_dump(),
            "calibrated": to_py(rec.applied),
        }
        rec.versions.append(ver)
        return ver

    def _seed(self, kind: str, s: Settings) -> int:
        return int(s.seed) + zlib.crc32(kind.encode()) % 1000

    @staticmethod
    def _ctrl(rec: PlatformRecord, condition: str) -> CtrlParams:
        if condition == "calibrated":
            odo = rec.applied.get("odometry")
            if not odo:
                raise PermissionError("尚未应用里程计标定结果, 无法使用标定后参数。请先标定并应用。")
            return CtrlParams(odo["wheel_radius_left_m"], odo["wheel_radius_right_m"], odo["track_width_m"])
        return CtrlParams.nominal(rec.spec)

    # ------------------------------------------------------------------ 平台
    def list_platforms(self) -> list[dict[str, Any]]:
        return [
            {
                "id": p.spec.id,
                "name": p.spec.name,
                "chassis_type": p.spec.chassis_type,
                "chassis_label": CHASSIS_LABELS[p.spec.chassis_type],
                "calibrated": len(p.applied),
                "versions": len(p.versions),
            }
            for p in self.platforms.values()
        ]

    def get_platform(self, pid: str) -> dict[str, Any]:
        rec = self._rec(pid)
        return {
            "spec": rec.spec.model_dump(),
            "preset": rec.preset.model_dump(),
            "derived": derived_metrics(rec.spec),
            "versions": rec.versions,
            "applied": to_py(rec.applied),
        }

    def update_spec(self, pid: str, data: dict[str, Any]) -> dict[str, Any]:
        rec = self._rec(pid)
        merged = rec.spec.model_dump()
        merged.update({k: v for k, v in data.items() if k != "id"})
        new_spec = PlatformSpec(**merged)
        changed = any(getattr(new_spec, f) != getattr(rec.spec, f) for f in GEOMETRY_FIELDS)
        rec.spec = new_spec
        if changed:
            for r in rec.calibrations.values():
                r["stale"] = True
        return self.get_platform(pid)

    def reset_spec(self, pid: str) -> dict[str, Any]:
        rec = self._rec(pid)
        rec.spec = rec.preset.model_copy(deep=True)
        return self.get_platform(pid)

    def save_version(self, pid: str, note: str) -> dict[str, Any]:
        rec = self._rec(pid)
        ver = self._commit_version(rec, note or "手动保存")
        self._log("version", pid, f"保存模型版本 {ver['version']}: {ver['note']}")
        return ver

    def analyze(self, spec_data: dict[str, Any], v: float, w: float, vy: float, case: str) -> dict[str, Any]:
        spec = PlatformSpec(**spec_data)
        out: dict[str, Any] = {
            "derived": derived_metrics(spec),
            "wheel_speeds": wheel_speeds(spec, v, w, vy),
        }
        vc, wc = build_commands(case, self.config.dt)
        pose = integrate_pose(vc, wc, self.config.dt)
        stride = max(len(pose) // 400, 1)
        out["preview"] = {
            "case": case,
            "path": pose[::stride, :2].tolist(),
            "reach": check_reachability(spec, vc, wc),
            "duration_s": float(len(vc) * self.config.dt),
        }
        return to_py(out)

    # ------------------------------------------------------------------ 标定
    def run_calibration(self, pid: str, kind: str, s: Settings) -> dict[str, Any]:
        rec = self._rec(pid)
        if kind not in ALL_KINDS:
            raise ValueError(f"未知标定类型: {kind}")
        result = run_calibration(
            kind, rec.spec, rec.truth, self._seed(kind, s), s.noise_scale, s.slip_pct, self.config.dt
        )
        result["settings"] = {"noise_scale": s.noise_scale, "slip_pct": s.slip_pct, "seed": s.seed}
        result["stale"] = False
        rec.calibrations[kind] = result
        self._log("calibration", pid, f"{KIND_LABELS[kind]}: {result['verdict'].upper()} ({result['score']}分)", kind=kind)
        return result

    def apply_calibration(self, pid: str, kind: str) -> dict[str, Any]:
        rec = self._rec(pid)
        res = rec.calibrations.get(kind)
        if not res:
            raise LookupError("该项尚无标定结果, 请先运行标定")
        if res["verdict"] == "fail":
            raise PermissionError("标定质量检查未通过 (fail), 禁止应用到平台。请调整数据采集后重新标定。")
        rec.applied[kind] = to_py(res["apply"])
        ver = self._commit_version(rec, f"应用标定: {KIND_LABELS[kind]}")
        self._log("apply", pid, f"应用 {KIND_LABELS[kind]} -> 模型 {ver['version']}", kind=kind)
        return {"applied": to_py(rec.applied), "version": ver}

    def revoke_calibration(self, pid: str, kind: str) -> dict[str, Any]:
        rec = self._rec(pid)
        rec.applied.pop(kind, None)
        self._log("revoke", pid, f"撤销应用: {KIND_LABELS[kind]}", kind=kind)
        return {"applied": to_py(rec.applied)}

    # ------------------------------------------------------------------ 测试
    def run_test(self, pid: str, case: str, condition: str, s: Settings, repeats: int = 1) -> dict[str, Any]:
        rec = self._rec(pid)
        ctrl = self._ctrl(rec, condition)
        res = run_case(
            rec.spec, rec.truth, case, ctrl, condition, int(s.seed) + 1000, s.noise_scale, s.slip_pct, repeats,
            self.config.dt,
        )
        rec.tests[f"{case}:{condition}"] = res
        label = "标定后" if condition == "calibrated" else "名义参数"
        self._log("test", pid, f"{res['case_name']} [{label}]: {res['verdict'].upper()}", case=case, condition=condition)
        return res

    def compare_test(self, pid: str, case: str, s: Settings, repeats: int = 1) -> dict[str, Any]:
        nominal = self.run_test(pid, case, "nominal", s, repeats)
        calibrated = self.run_test(pid, case, "calibrated", s, repeats)
        gain = {}
        for a, b in zip(nominal["metrics"], calibrated["metrics"]):
            if a["threshold"] is not None:
                gain[a["key"]] = a["value"] / max(b["value"], 1e-9)
        return {"nominal": nominal, "calibrated": calibrated, "improvement": gain}

    def live_run(self, pid: str, case: str, condition: str, s: Settings) -> tuple[Any, dict[str, float]]:
        """生成一条用于 WebSocket 实时回放的运动数据 (不写入测试历史)。"""
        rec = self._rec(pid)
        if rec.spec.chassis_type != "diff":
            raise ValueError("实时遥测当前仅支持差速底盘")
        if case not in TEST_CASES:
            raise ValueError(f"未知测试用例: {case}")
        ctrl = self._ctrl(rec, condition)
        v, w = build_commands(case, self.config.dt)
        rng = np.random.default_rng(int(s.seed) + 2000)
        run = execute_motion(rec.spec, rec.truth, v, w, ctrl, rng, s.slip_pct, s.noise_scale, self.config.dt)
        return run, compute_metrics(run)

    # ------------------------------------------------------------------ 状态 / 诊断
    def status(self, pid: str) -> dict[str, Any]:
        rec = self._rec(pid)
        supported = [k for k in ALL_KINDS if not (k == "odometry" and rec.spec.chassis_type != "diff")]
        cal_items = []
        for k in ALL_KINDS:
            r = rec.calibrations.get(k)
            cal_items.append(
                {
                    "kind": k,
                    "label": KIND_LABELS[k],
                    "supported": k in supported,
                    "done": r is not None,
                    "verdict": r["verdict"] if r else None,
                    "score": r["score"] if r else None,
                    "applied": k in rec.applied,
                    "stale": bool(r and r.get("stale")),
                    "timestamp": r["timestamp"] if r else None,
                    "summary": r["summary"] if r else None,
                }
            )
        test_items = []
        for case, meta in TEST_CASES.items():
            nom = rec.tests.get(f"{case}:nominal")
            cal = rec.tests.get(f"{case}:calibrated")
            test_items.append(
                {
                    "case": case,
                    "name": meta["name"],
                    "nominal": None if not nom else {"verdict": nom["verdict"], "pos": nom["metrics"][0]["value"], "head": nom["metrics"][1]["value"]},
                    "calibrated": None if not cal else {"verdict": cal["verdict"], "pos": cal["metrics"][0]["value"], "head": cal["metrics"][1]["value"]},
                }
            )
        done = [c for c in cal_items if c["done"]]
        completeness = len(done) / max(len(supported), 1)
        avg_score = sum(c["score"] for c in done) / len(done) if done else 0.0
        cal_tests = [t for t in test_items if t["calibrated"]]
        test_pass = (sum(1 for t in cal_tests if t["calibrated"]["verdict"] == "pass") / len(TEST_CASES)) if cal_tests else 0.0
        health = round(40.0 * completeness + 30.0 * avg_score / 100.0 + 30.0 * test_pass)
        return {
            "platform": {"id": rec.spec.id, "name": rec.spec.name, "chassis_type": rec.spec.chassis_type,
                         "chassis_label": CHASSIS_LABELS[rec.spec.chassis_type]},
            "calibrations": cal_items,
            "tests": test_items,
            "health": health,
            "completeness": completeness,
            "done_count": len(done),
            "supported_count": len(supported),
            "applied_count": len(rec.applied),
            "versions": len(rec.versions),
            "events": self.events[-12:][::-1],
        }

    def diagnosis(self, pid: str) -> list[dict[str, str]]:
        rec = self._rec(pid)
        return diagnose(rec.spec, rec.calibrations, rec.applied, rec.tests)

    # ------------------------------------------------------------------ 一键演示
    def demo_full(self, pid: str, s: Settings, repeats: int = 1) -> dict[str, Any]:
        rec = self._rec(pid)
        if rec.spec.chassis_type != "diff":
            raise ValueError("一键演示当前仅支持差速底盘预设 (MCT-D1)")
        steps: list[dict[str, str]] = []
        for case in TEST_CASES:  # 先测名义参数 (标定前基线)
            r = self.run_test(pid, case, "nominal", s, repeats)
            steps.append({"step": f"基线测试 · {r['case_name']}", "verdict": r["verdict"]})
        for kind in ALL_KINDS:
            r = self.run_calibration(pid, kind, s)
            steps.append({"step": KIND_LABELS[kind], "verdict": r["verdict"]})
            if r["verdict"] != "fail":
                self.apply_calibration(pid, kind)
        for case in TEST_CASES:  # 标定后复测
            r = self.run_test(pid, case, "calibrated", s, repeats)
            steps.append({"step": f"复测 · {r['case_name']}", "verdict": r["verdict"]})
        self._log("demo", pid, "一键演示全流程完成")
        return {"steps": steps, "status": self.status(pid)}

    def reset(self, pid: str | None = None) -> dict[str, Any]:
        targets = [pid] if pid else list(self.platforms)
        for p in targets:
            rec = self._rec(p)
            rec.spec = rec.preset.model_copy(deep=True)
            rec.calibrations.clear()
            rec.applied.clear()
            rec.tests.clear()
            rec.versions = []
            self._commit_version(rec, "预设初始版本")
        self._log("reset", pid or "*", "重置会话")
        return {"status": "reset_ok"}

    # ------------------------------------------------------------------ 导出
    def export(self, pid: str, fmt: str) -> tuple[str, str, str]:
        """返回 (内容, media_type, 文件名)。"""
        rec = self._rec(pid)
        applied = to_py(rec.applied)
        data = {
            "platform": rec.spec.model_dump(),
            "calibrated": applied,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generator": "OmniBot-MCT 衡准智测 v0.1.0",
        }
        if fmt == "json":
            return to_json(data), "application/json", f"{pid}_params.json"
        if fmt == "yaml":
            return to_yaml(data), "text/yaml", f"{pid}_params.yaml"
        if fmt == "urdf":
            return to_urdf(rec.spec, applied), "application/xml", f"{pid}.urdf"
        raise ValueError("fmt 必须为 json / yaml / urdf")
