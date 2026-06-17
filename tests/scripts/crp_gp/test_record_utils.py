from __future__ import annotations

from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import CRPArmDualConfig
from lerobot.scripts.crp_gp.config import _default_cameras
from lerobot.scripts.crp_gp.record_utils import resolve_orbbec_top_camera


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
