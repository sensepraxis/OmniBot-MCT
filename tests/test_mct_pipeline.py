"""OmniBot-MCT 建模 -> 标定 -> 测试 -> 报告 端到端自动化验收测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from omnibot_mct.calibration import ALL_KINDS, run_calibration
from omnibot_mct.calibration.camera import rodrigues, rodrigues_inv
from omnibot_mct.calibration.imu import overlapping_allan
from omnibot_mct.config import DEFAULT_CONFIG
from omnibot_mct.modeling.kinematics import check_reachability, derived_metrics, wheel_speeds
from omnibot_mct.schemas.platform import PlatformSpec, SimTruth
from omnibot_mct.server.app import create_app
from omnibot_mct.testing import build_commands

PRESETS = json.loads(Path(DEFAULT_CONFIG.presets_path).read_text(encoding="utf-8"))


def _load(idx: int) -> tuple[PlatformSpec, SimTruth]:
    return PlatformSpec(**PRESETS[idx]["spec"]), SimTruth(**PRESETS[idx].get("truth", {}))


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


# ------------------------------------------------------------------ 建模
def test_diff_kinematics_roundtrip_and_metrics() -> None:
    spec, _ = _load(0)
    ws = wheel_speeds(spec, 0.5, 0.0)
    assert ws["feasible"] and abs(ws["wheels"][0]["rad_s"] - 0.5 / spec.wheel_radius_m) < 1e-2
    spin = wheel_speeds(spec, 0.0, 1.0)
    assert spin["wheels"][0]["rad_s"] == -spin["wheels"][1]["rad_s"]
    d = derived_metrics(spec)
    assert d["turn_in_place"] and d["min_turn_radius_m"] == 0.0


def test_ackermann_cannot_spin_in_place() -> None:
    spec, _ = _load(1)
    assert derived_metrics(spec)["min_turn_radius_m"] > 1.0
    assert not wheel_speeds(spec, 0.0, 0.5)["feasible"]
    v, w = build_commands("spin")
    assert not check_reachability(spec, v, w)["reachable"]


def test_omni_has_four_wheels_with_lateral_motion() -> None:
    spec, _ = _load(2)
    ws = wheel_speeds(spec, 0.0, 0.0, vy=0.4)
    assert len(ws["wheels"]) == 4 and ws["feasible"]


def test_command_profiles_integrate_exactly() -> None:
    from omnibot_mct.modeling.kinematics import integrate_pose

    v, w = build_commands("straight")
    pose = integrate_pose(v, w, 0.02)
    assert abs(pose[-1, 0] - 5.0) < 1e-6 and abs(pose[-1, 1]) < 1e-9
    v, w = build_commands("square")
    pose = integrate_pose(v, w, 0.02)
    assert np.linalg.norm(pose[-1, :2]) < 0.02


def test_rodrigues_roundtrip() -> None:
    r = np.array([0.2, -0.4, 0.1])
    assert np.allclose(rodrigues_inv(rodrigues(r)), r, atol=1e-9)


# ------------------------------------------------------------------ 标定算法
def test_allan_white_noise_slope() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 0.01, 200_000)
    tau, sig = overlapping_allan(x, 100.0)
    slope = np.polyfit(np.log(tau[:8]), np.log(sig[:8]), 1)[0]
    assert -0.62 < slope < -0.38


@pytest.mark.parametrize("seed", [3, 7, 11])
def test_odometry_calibration_recovers_hidden_errors(seed: int) -> None:
    spec, truth = _load(0)
    res = run_calibration("odometry", spec, truth, seed=seed)
    for p in res["params"]:
        assert abs(p["error_pct"]) < 0.4, p
    assert res["verdict"] in ("pass", "warn")


def test_all_calibrations_estimate_close_to_truth() -> None:
    spec, truth = _load(0)
    for kind in ALL_KINDS:
        res = run_calibration(kind, spec, truth, seed=7)
        assert res["verdict"] != "fail", (kind, res["checks"])
        sim_checks = [c for c in res["checks"] if c["sim_only"]]
        assert all(c["ok"] for c in sim_checks), (kind, sim_checks)


def test_camera_calibration_reprojection_and_focal() -> None:
    spec, truth = _load(0)
    res = run_calibration("camera", spec, truth, seed=5)
    rms = res["charts"]["rms_stages"]
    assert rms["refined"] < 0.6 and rms["refined"] < rms["closed_form"]
    fx = next(p for p in res["params"] if p["key"] == "fx")
    assert abs(fx["error_pct"]) < 0.6


def test_extrinsic_requires_rotation_excitation_and_matches_truth() -> None:
    spec, truth = _load(0)
    res = run_calibration("extrinsic_lidar", spec, truth, seed=9)
    yaw = next(p for p in res["params"] if p["key"] == "yaw_deg")
    assert abs(yaw["value"] - yaw["truth"]) < 0.3


# ------------------------------------------------------------------ API 全流程
def test_api_full_workflow_nominal_fails_calibrated_passes(client: TestClient) -> None:
    pid = "MCT-D1"
    assert client.get("/api/platforms").status_code == 200

    # 未标定时不得使用标定后参数
    r = client.post(f"/api/platforms/{pid}/tests/run", json={"case": "straight", "condition": "calibrated"})
    assert r.status_code == 409

    # 标定前: 名义参数全部不达标
    for case in ("straight", "spin", "square", "figure8"):
        r = client.post(f"/api/platforms/{pid}/tests/run", json={"case": case, "condition": "nominal"})
        assert r.status_code == 200 and r.json()["verdict"] == "fail", case

    r = client.post(f"/api/platforms/{pid}/calibration/odometry/run", json={})
    assert r.status_code == 200 and r.json()["verdict"] in ("pass", "warn")
    assert client.post(f"/api/platforms/{pid}/calibration/odometry/apply").status_code == 200

    # 标定后: 全部达标
    for case in ("straight", "spin", "square", "figure8"):
        r = client.post(f"/api/platforms/{pid}/tests/run", json={"case": case, "condition": "calibrated"})
        assert r.status_code == 200 and r.json()["verdict"] == "pass", (case, r.json()["metrics"])

    st = client.get(f"/api/platforms/{pid}/status").json()
    assert st["applied_count"] == 1 and st["health"] > 0


def test_api_demo_report_and_exports(client: TestClient) -> None:
    pid = "MCT-D1"
    r = client.post(f"/api/platforms/{pid}/demo", json={})
    assert r.status_code == 200
    status = r.json()["status"]
    assert status["done_count"] == status["supported_count"] == 6
    assert status["health"] >= 80

    rep = client.get(f"/report/{pid}")
    assert rep.status_code == 200 and "衡准智测" in rep.text and "<svg" in rep.text

    urdf = client.get(f"/api/platforms/{pid}/export", params={"fmt": "urdf"})
    assert urdf.status_code == 200 and "<robot" in urdf.text and "calibrated" in urdf.text
    assert "wheel_radius_left_m" in client.get(f"/api/platforms/{pid}/export", params={"fmt": "yaml"}).text
    assert client.get(f"/api/platforms/{pid}/export", params={"fmt": "json"}).json()["calibrated"]
    assert client.get(f"/api/platforms/{pid}/export", params={"fmt": "bad"}).status_code == 400

    diag = client.get(f"/api/platforms/{pid}/diagnosis").json()
    assert any(f["level"] == "ok" for f in diag)
    versions = client.get(f"/api/platforms/{pid}").json()["versions"]
    assert len(versions) >= 7  # 初始版本 + 6 次应用


def test_api_model_edit_marks_calibration_stale_and_validation(client: TestClient) -> None:
    pid = "MCT-D1"
    client.post(f"/api/platforms/{pid}/calibration/imu/run", json={})
    assert client.put(f"/api/platforms/{pid}", json={"track_width_m": 0.0}).status_code == 400
    r = client.put(f"/api/platforms/{pid}", json={"track_width_m": 0.42})
    assert r.status_code == 200 and r.json()["spec"]["track_width_m"] == 0.42
    st = client.get(f"/api/platforms/{pid}/status").json()
    assert next(c for c in st["calibrations"] if c["kind"] == "imu")["stale"] is True
    assert client.post(f"/api/platforms/{pid}/reset-spec").json()["spec"]["track_width_m"] == 0.40


def test_api_non_diff_platform_limits(client: TestClient) -> None:
    r = client.post("/api/platforms/MCT-A1/calibration/odometry/run", json={})
    assert r.status_code == 400
    r = client.post("/api/platforms/MCT-A1/calibration/imu/run", json={})
    assert r.status_code == 200
    r = client.post("/api/model/analyze", json={"spec": PRESETS[1]["spec"], "v": 1.0, "w": 0.4, "case": "spin"})
    assert r.status_code == 200 and r.json()["preview"]["reach"]["reachable"] is False
    assert client.get("/api/platforms/NOPE").status_code == 404


def test_websocket_streams_frames(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"type": "start", "platform_id": "MCT-D1", "case": "straight", "condition": "nominal", "speed": 200})
        first = ws.receive_json()
        assert first["type"] == "start" and first["frames"] > 10
        seen_frame = False
        for _ in range(first["frames"] + 2):
            msg = ws.receive_json()
            if msg["type"] == "frame":
                seen_frame = True
            if msg["type"] == "done":
                assert "exec_pos_err_m" in msg["metrics"]
                break
        assert seen_frame
