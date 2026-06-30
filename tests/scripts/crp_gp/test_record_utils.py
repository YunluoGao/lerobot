from __future__ import annotations

from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import CRPArmDualConfig
from lerobot.scripts.crp_gp.config import CrpDualDatasetRecordConfig, OBS_UI_KEYS, _default_cameras
from lerobot.scripts.crp_gp.record_utils import (
    UI_OBS_READ_SPEC,
    format_deploy_gripper_log_line,
    resolve_orbbec_top_camera,
)
import pytest


def test_default_cameras_use_orbbec_sdk_for_top() -> None:
    top = _default_cameras()["top"]
    assert isinstance(top, OrbbecCameraConfig)
    assert top.serial_number == ""
    assert top.width == 640 and top.height == 480 and top.fps == 30


def test_resolve_orbbec_top_camera_applies_orbbec_serial_env(monkeypatch) -> None:
    monkeypatch.setenv("ORBBEC_SERIAL", "CP0T263000CW")

    top = OrbbecCameraConfig(serial_number="", width=640, height=480, fps=30)
    robot_cfg = CRPArmDualConfig(ip1="127.0.0.1", ip2="127.0.0.1", cameras={"top": top})

    resolve_orbbec_top_camera(robot_cfg)

    assert top.serial_number == "CP0T263000CW"


def test_obs_ui_keys_match_ui_obs_read_spec() -> None:
    spec_keys = tuple(obs_key for *_rest, obs_key in UI_OBS_READ_SPEC)
    assert spec_keys == OBS_UI_KEYS
    assert "left_ui50" in OBS_UI_KEYS
    assert "left_ui56" not in OBS_UI_KEYS


def test_crp_dual_dataset_record_config_requires_single_task() -> None:
    with pytest.raises(ValueError, match="single_task"):
        CrpDualDatasetRecordConfig()

    cfg = CrpDualDatasetRecordConfig(single_task="assemble")
    assert cfg.single_task == "assemble"


def test_format_deploy_gripper_log_line() -> None:
    line = format_deploy_gripper_log_line(
        tick=3,
        sent={"left_ui50": 0.0, "right_ui50": 200.0},
        feedback={"left_ui56": 5.0, "left_ui58": 42.0, "right_ui56": 180.0, "right_ui58": 88.0},
    )
    assert line == (
        "tick=3 L_ui50_sent=0 R_ui50_sent=200 | "
        "obs L_ui56=5 L_ui58=42 | R_ui56=180 R_ui58=88"
    )
