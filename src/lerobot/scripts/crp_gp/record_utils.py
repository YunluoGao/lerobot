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
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import (
    GRIPPER_UI_OPEN,
    GRIPPER_UI_SPEED_OUT,
    GRIPPER_UI_TORQUE_OUT,
)
from lerobot.scripts.crp_gp.config import (
    ACTION_UI_KEYS,
    ArmTeleopState,
    JOINT_POS_KEYS,
    OBS_UI_KEYS,
    RIGHT_UI58_NOISE_FLOOR,
    RecordDualCRPConfig,
)
from lerobot.utils.constants import HF_LEROBOT_HOME, OBS_STATE

if TYPE_CHECKING:
    from lerobot.scripts.crp_gp.ui_probe import GripperUiProbeManager

logger = logging.getLogger(__name__)

# Hardware reads for observation UI (speed + torque). ui50 is filled from action via finalize_obs_ui.
# ``config.OBS_UI_KEYS`` must stay in sync with finalize_obs_ui output keys.
UI_OBS_READ_SPEC: tuple[tuple[str, str, int, str], ...] = (
    ("left", "first", GRIPPER_UI_SPEED_OUT, "left_ui57"),
    ("left", "first", GRIPPER_UI_TORQUE_OUT, "left_ui58"),
    ("right", "second", GRIPPER_UI_SPEED_OUT, "right_ui57"),
    ("right", "second", GRIPPER_UI_TORQUE_OUT, "right_ui58"),
)


def floor_right_ui58(value: float, *, floor: float = RIGHT_UI58_NOISE_FLOOR) -> float:
    """Zero right-arm torque feedback below the deploy noise floor."""
    v = float(value)
    return 0.0 if v < floor else v


def finalize_obs_ui(
    action_ui: dict[str, float],
    hw_ui: dict[str, float],
    *,
    apply_right_ui58_floor: bool = False,
    right_ui58_floor: float = RIGHT_UI58_NOISE_FLOOR,
) -> dict[str, float]:
    """Build obs UI: ui50←action; ui57/ui58 from hardware.

    Right-arm ``ui58 < right_ui58_floor → 0`` only when ``apply_right_ui58_floor``
    (deploy). Recording keeps raw torque to match training datasets.
    """
    right_ui58 = float(hw_ui.get("right_ui58", 0.0))
    if apply_right_ui58_floor:
        right_ui58 = floor_right_ui58(right_ui58, floor=right_ui58_floor)
    return {
        "left_ui50": float(action_ui.get("left_ui50", 0.0)),
        "left_ui57": float(hw_ui.get("left_ui57", 0.0)),
        "left_ui58": float(hw_ui.get("left_ui58", 0.0)),
        "right_ui50": float(action_ui.get("right_ui50", 0.0)),
        "right_ui57": float(hw_ui.get("right_ui57", 0.0)),
        "right_ui58": right_ui58,
    }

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
    """Ensure training observation schema matches CRP dual hardware (joints + obs UI, cameras)."""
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
            "Record with current lerobot-crp-record-dual schema "
            f"(expected UI keys: {list(OBS_UI_KEYS)})."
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
    """Speed UI57 + torque UI58 from ``crp_getui_probe`` cache (same source as dataset recording)."""
    obs_ui: dict[str, float] = {}
    for arm_label, _sdk_arm, ui_idx, obs_key in UI_OBS_READ_SPEC:
        latest = ui_probe.latest(arm_label) if ui_probe is not None and ui_probe.enabled else None
        if latest is not None and ui_idx in latest:
            obs_ui[obs_key] = float(latest[ui_idx])
        else:
            obs_ui[obs_key] = default_on_error
    return obs_ui


def read_action_ui50_bootstrap(
    ui_probe: GripperUiProbeManager | None = None,
) -> dict[str, float]:
    """Initial obs ui50 before any policy send: probe OPEN register if available else 0.

    Does not call main-session ``get_ui`` (contends with GJ and can destabilize dual SDK).
    """
    out = {"left_ui50": 0.0, "right_ui50": 0.0}
    for arm_label, key in (("left", "left_ui50"), ("right", "right_ui50")):
        latest = ui_probe.latest(arm_label) if ui_probe is not None and ui_probe.enabled else None
        if latest is not None and GRIPPER_UI_OPEN in latest:
            out[key] = float(latest[GRIPPER_UI_OPEN])
    return out


def read_deploy_observation(
    robot: CRPArmDual,
    ui_probe: GripperUiProbeManager | None = None,
    *,
    last_action_ui50: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Joints + cameras + obs UI (ui50←last action; ui57/ui58 from probe only; floors right ui58)."""
    obs = build_record_observation(robot)
    if ui_probe is not None and ui_probe.enabled:
        hw_ui = read_ui_obs_from_probe_cache(ui_probe)
    else:
        logger.warning(
            "UI probe unavailable for deploy; ui57/ui58 obs will be 0 "
            "(build: bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh). "
            "Main-session get_ui fallback is disabled (dual SDK contention)."
        )
        hw_ui = {obs_key: 0.0 for *_rest, obs_key in UI_OBS_READ_SPEC}
    action_ui = last_action_ui50 or {"left_ui50": 0.0, "right_ui50": 0.0}
    obs.update(finalize_obs_ui(action_ui, hw_ui, apply_right_ui58_floor=True))
    return obs


def read_ui_for_dataset(
    arms: tuple[ArmTeleopState, ArmTeleopState],
    ui_probe: GripperUiProbeManager | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Action UI50 from teleop/probe; obs UI via finalize (ui50←action; raw ui57/ui58, no floor)."""
    action_ui: dict[str, float] = {}
    hw_ui = read_ui_obs_from_probe_cache(ui_probe)

    for label, arm in (("left", arms[0]), ("right", arms[1])):
        latest = ui_probe.latest(label) if ui_probe is not None and ui_probe.enabled else None
        if latest is not None and GRIPPER_UI_OPEN in latest:
            ui50 = float(latest[GRIPPER_UI_OPEN])
        elif arm.last_ui50 is not None:
            ui50 = float(arm.last_ui50)
        else:
            ui50 = 0.0
        action_ui[f"{label}_ui50"] = ui50

    obs_ui = finalize_obs_ui(action_ui, hw_ui, apply_right_ui58_floor=False)
    return obs_ui, action_ui
