"""Dataset feature helpers and UI reads for dual CRP recording (no heavy dataset imports)."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.robots.crp_arm_dual.crp_arm_dual import CRPArmDual
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import CRPArmDualConfig
from lerobot.robots.crp_arm_dual.crp_ui import (
    GRIPPER_UI_OPEN,
    GRIPPER_UI_POSITION,
    GRIPPER_UI_SPEED_OUT,
    GRIPPER_UI_TORQUE_OUT,
)
from lerobot.scripts.crp_gp.config import (
    ACTION_UI_KEYS,
    ArmTeleopState,
    JOINT_POS_KEYS,
    OBS_UI_KEYS,
    RecordDualCRPConfig,
)
from lerobot.utils.constants import HF_LEROBOT_HOME, OBS_STATE

if TYPE_CHECKING:
    from lerobot.scripts.crp_gp.ui_probe import GripperUiProbeManager

logger = logging.getLogger(__name__)

# Single source: dataset obs key, SDK arm (first/second), UI register index.
# ``config.OBS_UI_KEYS`` must stay in sync (left_ui50 … right_ui58).
UI_OBS_READ_SPEC: tuple[tuple[str, str, int, str], ...] = (
    ("left", "first", GRIPPER_UI_OPEN, "left_ui50"),
    ("left", "first", GRIPPER_UI_SPEED_OUT, "left_ui57"),
    ("left", "first", GRIPPER_UI_TORQUE_OUT, "left_ui58"),
    ("right", "second", GRIPPER_UI_OPEN, "right_ui50"),
    ("right", "second", GRIPPER_UI_SPEED_OUT, "right_ui57"),
    ("right", "second", GRIPPER_UI_TORQUE_OUT, "right_ui58"),
)

# Deploy debug: position (UI56) + torque feedback (UI58), not stored in dataset obs.
UI56_UI58_READ_SPEC: tuple[tuple[str, str, int, str], ...] = (
    ("left", "first", GRIPPER_UI_POSITION, "left_ui56"),
    ("left", "first", GRIPPER_UI_TORQUE_OUT, "left_ui58"),
    ("right", "second", GRIPPER_UI_POSITION, "right_ui56"),
    ("right", "second", GRIPPER_UI_TORQUE_OUT, "right_ui58"),
)


def dataset_root(cfg: RecordDualCRPConfig) -> Path:
    return Path(cfg.dataset.root) if cfg.dataset.root is not None else HF_LEROBOT_HOME / cfg.dataset.repo_id


def assert_local_dataset_for_resume(cfg: RecordDualCRPConfig) -> Path:
    root = dataset_root(cfg)
    info_path = root / "meta" / "info.json"
    if info_path.is_file():
        return root
    raise FileNotFoundError(
        f"Cannot resume: no local dataset at {root} (missing {info_path.name}). "
        "First recording: use --resume=false. After one saved episode, use --resume=true."
    )


def prepare_new_dataset_root(cfg: RecordDualCRPConfig) -> None:
    root = dataset_root(cfg)
    info_path = root / "meta" / "info.json"
    if info_path.is_file():
        raise FileExistsError(
            f"Dataset already exists at {root}. Use --resume=true to append, "
            "or pick another --dataset.repo_id."
        )
    if root.exists():
        logger.warning("Removing incomplete dataset directory from a previous failed run: %s", root)
        shutil.rmtree(root)


def resolve_orbbec_top_camera(robot_cfg: CRPArmDualConfig) -> None:
    """Apply optional ``ORBBEC_SERIAL`` override on top ``OrbbecCameraConfig`` before connect."""
    top = robot_cfg.cameras.get("top")
    if not isinstance(top, OrbbecCameraConfig):
        return

    env_serial = os.environ.get("ORBBEC_SERIAL", "").strip()
    if env_serial and env_serial != top.serial_number:
        logger.debug("Orbbec top: ORBBEC_SERIAL override %r (configured %r)", env_serial, top.serial_number)
        top.serial_number = env_serial
    elif top.serial_number:
        logger.debug("Orbbec top: serial_number=%s", top.serial_number)
    else:
        logger.debug("Orbbec top: first connected Orbbec device (serial_number empty)")


def crp_dual_hw_observation_features(robot: CRPArmDual) -> dict[str, type | tuple]:
    feats: dict[str, type | tuple] = {k: float for k in JOINT_POS_KEYS}
    feats.update({k: float for k in OBS_UI_KEYS})
    feats.update(robot._cameras_ft)
    return feats


def crp_dual_hw_action_features() -> dict[str, type]:
    feats = {k: float for k in JOINT_POS_KEYS}
    feats.update({k: float for k in ACTION_UI_KEYS})
    return feats


def validate_crp_dual_observation_features(
    ds_features: dict[str, dict],
    robot: CRPArmDual,
) -> None:
    """Ensure training observation schema matches CRP dual hardware (joints, UI50/57/58, cameras)."""
    state_feat = ds_features.get(OBS_STATE)
    if state_feat is None:
        raise ValueError(
            f"Training dataset missing {OBS_STATE}; CRP dual deploy/replay expects joint + UI feedback."
        )

    required_state = set(JOINT_POS_KEYS) | set(OBS_UI_KEYS)
    state_names = set(state_feat.get("names") or [])
    missing_state = sorted(required_state - state_names)
    if missing_state:
        raise ValueError(
            f"Training {OBS_STATE} missing CRP dual keys: {missing_state}. "
            "Record with lerobot-crp-record-dual or match its observation schema."
        )

    required_cams = {
        key.removeprefix("observation.images.")
        for key in ds_features
        if key.startswith("observation.images.")
    }
    missing_cams = sorted(required_cams - set(robot.cameras))
    if missing_cams:
        raise ValueError(
            f"Deploy needs camera keys {sorted(required_cams)} on --robot.cameras; "
            f"missing {missing_cams}. Check RealSense / Orbbec serials on --robot.cameras."
        )


def build_record_observation(robot: CRPArmDual, *, max_camera_age_ms: int = 500) -> dict[str, Any]:
    """Joints + latest camera frames without blocking ``cam.read()`` on the GP thread."""
    obs_dict = robot.read_crp_joints()
    for cam_key, cam in robot.cameras.items():
        try:
            obs_dict[cam_key] = cam.read_latest(max_age_ms=max_camera_age_ms)
        except (TimeoutError, RuntimeError):
            obs_dict[cam_key] = cam.read()
    return obs_dict


def read_ui_obs_from_probe_cache(
    ui_probe: GripperUiProbeManager | None,
    *,
    default_on_error: float = 0.0,
) -> dict[str, float]:
    """UI50/57/58 from ``crp_getui_probe`` cache (same source as dataset recording)."""
    obs_ui: dict[str, float] = {}
    for arm_label, _sdk_arm, ui_idx, obs_key in UI_OBS_READ_SPEC:
        latest = ui_probe.latest(arm_label) if ui_probe is not None and ui_probe.enabled else None
        if latest is not None and ui_idx in latest:
            obs_ui[obs_key] = float(latest[ui_idx])
        else:
            obs_ui[obs_key] = default_on_error
    return obs_ui


def read_ui_obs_via_sdk(robot: CRPArmDual, *, default_on_error: float = 0.0) -> dict[str, float]:
    """Fallback: read gripper UI50/57/58 through the main SDK session (contends on ``_sdk_lock``)."""
    obs_ui: dict[str, float] = {}
    for _arm_label, sdk_arm, ui_idx, obs_key in UI_OBS_READ_SPEC:
        try:
            obs_ui[obs_key] = float(robot.get_ui(sdk_arm, ui_idx))
        except Exception as exc:
            logger.debug("read_ui_obs_via_sdk %s: %s", obs_key, exc)
            obs_ui[obs_key] = default_on_error
    return obs_ui


def read_deploy_observation(
    robot: CRPArmDual,
    ui_probe: GripperUiProbeManager | None = None,
) -> dict[str, Any]:
    """Joints + cameras + gripper UI50/57/58 (matches training ``observation.state``)."""
    obs = build_record_observation(robot)
    if ui_probe is not None and ui_probe.enabled:
        obs.update(read_ui_obs_from_probe_cache(ui_probe))
    else:
        logger.warning(
            "UI probe unavailable for deploy; falling back to SDK get_ui for UI50/57/58 "
            "(build: bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh)."
        )
        obs.update(read_ui_obs_via_sdk(robot))
    return obs


def read_gripper_ui56_ui58(
    robot: CRPArmDual,
    ui_probe: GripperUiProbeManager | None = None,
) -> dict[str, float]:
    """Gripper position (UI56) and torque feedback (UI58) for deploy terminal logging."""
    obs_ui: dict[str, float] = {}
    if ui_probe is not None and ui_probe.enabled:
        for arm_label, _sdk_arm, ui_idx, obs_key in UI56_UI58_READ_SPEC:
            latest = ui_probe.latest(arm_label)
            if latest is not None and ui_idx in latest:
                obs_ui[obs_key] = float(latest[ui_idx])
            else:
                obs_ui[obs_key] = float("nan")
        return obs_ui

    for _arm_label, sdk_arm, ui_idx, obs_key in UI56_UI58_READ_SPEC:
        try:
            obs_ui[obs_key] = float(robot.get_ui(sdk_arm, ui_idx))
        except Exception as exc:
            logger.debug("read_gripper_ui56_ui58 %s: %s", obs_key, exc)
            obs_ui[obs_key] = float("nan")
    return obs_ui


def format_deploy_gripper_log_line(
    *,
    tick: int,
    sent: dict[str, float],
    feedback: dict[str, float],
) -> str:
    """One-line summary: sent UI50 vs observed UI56/UI58."""

    def _sent(key: str) -> str:
        if key not in sent:
            return "?"
        return str(int(round(sent[key])))

    def _obs(key: str) -> str:
        val = feedback.get(key)
        if val is None or val != val:  # NaN
            return "?"
        return str(int(round(val)))

    return (
        f"tick={tick} "
        f"L_ui50_sent={_sent('left_ui50')} R_ui50_sent={_sent('right_ui50')} | "
        f"obs L_ui56={_obs('left_ui56')} L_ui58={_obs('left_ui58')} | "
        f"R_ui56={_obs('right_ui56')} R_ui58={_obs('right_ui58')}"
    )


def read_ui_for_dataset(
    arms: tuple[ArmTeleopState, ArmTeleopState],
    ui_probe: GripperUiProbeManager | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Action UI50 from teleop/probe; observation UI50/57/58 from probe cache."""
    obs_ui: dict[str, float] = {}
    action_ui: dict[str, float] = {}
    probe_obs = read_ui_obs_from_probe_cache(ui_probe)

    for label, arm in (("left", arms[0]), ("right", arms[1])):
        latest = ui_probe.latest(label) if ui_probe is not None and ui_probe.enabled else None
        if latest is not None and GRIPPER_UI_OPEN in latest:
            ui50 = float(latest[GRIPPER_UI_OPEN])
        elif arm.last_ui50 is not None:
            ui50 = float(arm.last_ui50)
        else:
            ui50 = 0.0
        action_ui[f"{label}_ui50"] = ui50
        for _arm_label, _sdk_arm, _ui_idx, obs_key in UI_OBS_READ_SPEC:
            if _arm_label != label:
                continue
            obs_ui[obs_key] = probe_obs.get(obs_key, 0.0)

    return obs_ui, action_ui
