from __future__ import annotations

from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import CRPArmDualConfig
from lerobot.scripts.crp_gp.config import (
    CrpDualDatasetRecordConfig,
    OBS_UI_KEYS,
    RIGHT_UI58_NOISE_FLOOR,
    _default_cameras,
)
from lerobot.scripts.crp_gp.record_utils import (
    UI_OBS_READ_SPEC,
    finalize_obs_ui,
    floor_right_ui58,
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


def test_obs_ui_keys_match_finalize_and_read_spec() -> None:
    assert OBS_UI_KEYS == (
        "left_ui50",
        "left_ui57",
        "left_ui58",
        "right_ui50",
        "right_ui57",
        "right_ui58",
    )
    spec_keys = tuple(obs_key for *_rest, obs_key in UI_OBS_READ_SPEC)
    assert spec_keys == ("left_ui57", "left_ui58", "right_ui57", "right_ui58")


def test_finalize_obs_ui_record_keeps_raw_right_ui58() -> None:
    obs = finalize_obs_ui(
        {"left_ui50": 200.0, "right_ui50": 10.0},
        {
            "left_ui57": 12.0,
            "left_ui58": 80.0,
            "right_ui57": 8.0,
            "right_ui58": 11.0,
        },
        apply_right_ui58_floor=False,
    )
    assert obs["left_ui50"] == 200.0
    assert obs["left_ui57"] == 12.0
    assert obs["right_ui57"] == 8.0
    assert obs["left_ui58"] == 80.0
    assert obs["right_ui58"] == 11.0


def test_finalize_obs_ui_deploy_floors_right_ui58() -> None:
    obs = finalize_obs_ui(
        {"left_ui50": 200.0, "right_ui50": 10.0},
        {
            "left_ui57": 12.0,
            "left_ui58": 80.0,
            "right_ui57": 8.0,
            "right_ui58": 11.0,
        },
        apply_right_ui58_floor=True,
    )
    assert obs["right_ui58"] == 0.0
    assert obs["left_ui58"] == 80.0
    assert floor_right_ui58(15.0) == 15.0
    assert floor_right_ui58(14.9) == 0.0
    assert RIGHT_UI58_NOISE_FLOOR == 15.0


def test_crp_dual_dataset_record_config_requires_single_task() -> None:
    with pytest.raises(ValueError, match="single_task"):
        CrpDualDatasetRecordConfig()

    cfg = CrpDualDatasetRecordConfig(single_task="assemble")
    assert cfg.single_task == "assemble"
