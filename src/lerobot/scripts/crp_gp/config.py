from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from lerobot.cameras import CameraConfig
from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.video import VideoEncoderConfig
from lerobot.robots.crp_arm_dual.config_crp_arm_dual import CRPArmDualConfig
from lerobot.teleoperators.bi_so_leader.config_bi_so_leader import BiSOLeaderConfig
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, TELEOPERATORS

from .mappers.so101_urdf import CrpGPAlignState

logger = logging.getLogger(__name__)

# GP / UI50 teleop loop rate during record (dataset.fps is the write cadence).
CRP_RECORD_CONTROL_FPS = 80

# Top Orbbec Gemini: OrbbecSDK v2 (same path as ``lerobot-find-cameras``). ``serial_number=""`` = first device.
DEFAULT_ORBBEC_TOP_SERIAL = ""
DEFAULT_RS_LEFT_SERIAL = "218622273151"
DEFAULT_RS_RIGHT_SERIAL = "218622278121"
DEFAULT_DATASET_REPO_ID = "user/date_name_ordinal"

JOINT_POS_KEYS: tuple[str, ...] = tuple(
    f"{prefix}_j{i}.pos" for prefix in ("left", "right") for i in range(1, 7)
)
# Obs UI: ui50←action; ui57 speed feedback; ui58 torque. Keep aligned with finalize_obs_ui().
OBS_UI_KEYS: tuple[str, ...] = (
    "left_ui50",
    "left_ui57",
    "left_ui58",
    "right_ui50",
    "right_ui57",
    "right_ui58",
)
ACTION_UI_KEYS: tuple[str, ...] = ("left_ui50", "right_ui50")
# Deploy-only: zero right-arm ui58 below this (post-reinstall idle ~6–11). Record/train leave raw.
RIGHT_UI58_NOISE_FLOOR: float = 25.0

CRP_DUAL_Z_FLOOR_CALIB_FILENAME = "crp_dual_z_floor.json"


def default_z_floor_calib_path() -> Path:
    return HF_LEROBOT_CALIBRATION / CRP_DUAL_Z_FLOOR_CALIB_FILENAME


@dataclass(frozen=True)
class ZFloorCalibData:
    left_z_floor_mm: float
    right_z_floor_mm: float
    left_sampled_z_mm: float | None = None
    right_sampled_z_mm: float | None = None


def _round_mm(value: float) -> float:
    return round(float(value), 1)


def save_z_floor_calib(
    *,
    left_z_floor_mm: float,
    right_z_floor_mm: float,
    left_sampled_z_mm: float | None = None,
    right_sampled_z_mm: float | None = None,
    path: Path | None = None,
) -> Path:
    out_path = path or default_z_floor_calib_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "left_z_floor_mm": _round_mm(left_z_floor_mm),
        "right_z_floor_mm": _round_mm(right_z_floor_mm),
        "left_sampled_z_mm": _round_mm(left_sampled_z_mm) if left_sampled_z_mm is not None else None,
        "right_sampled_z_mm": _round_mm(right_sampled_z_mm) if right_sampled_z_mm is not None else None,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved Z floor calibration to %s", out_path)
    return out_path


def load_z_floor_calib(path: Path | None = None) -> ZFloorCalibData | None:
    p = path or default_z_floor_calib_path()
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read Z floor calibration %s: %s", p, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("Invalid Z floor calibration (not a JSON object): %s", p)
        return None
    try:
        return ZFloorCalibData(
            left_z_floor_mm=_round_mm(raw["left_z_floor_mm"]),
            right_z_floor_mm=_round_mm(raw["right_z_floor_mm"]),
            left_sampled_z_mm=(
                _round_mm(raw["left_sampled_z_mm"]) if raw.get("left_sampled_z_mm") is not None else None
            ),
            right_sampled_z_mm=(
                _round_mm(raw["right_sampled_z_mm"]) if raw.get("right_sampled_z_mm") is not None else None
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("Invalid Z floor calibration fields in %s: %s", p, exc)
        return None


class DualZFloorCfg(Protocol):
    left: Any
    right: Any
    use_z_floor_calib: bool


def apply_z_floor_calib(cfg: DualZFloorCfg, *, path: Path | None = None) -> bool:
    """Override ``cfg.left/right.z_floor_mm`` when the calib file exists (if enabled)."""
    if not cfg.use_z_floor_calib:
        return False
    calib_path = path or default_z_floor_calib_path()
    data = load_z_floor_calib(calib_path)
    if data is None:
        return False
    cfg.left.z_floor_mm = data.left_z_floor_mm
    cfg.right.z_floor_mm = data.right_z_floor_mm
    logger.debug(
        "Loaded Z floor from %s: left=%.1f mm, right=%.1f mm",
        calib_path,
        data.left_z_floor_mm,
        data.right_z_floor_mm,
    )
    return True


def _legacy_so101_calibration_dir():
    legacy = HF_LEROBOT_CALIBRATION / TELEOPERATORS / "so101_leader"
    return legacy if legacy.is_dir() else None


def _default_teleop() -> BiSOLeaderConfig:
    return BiSOLeaderConfig(
        left_arm_config=SOLeaderConfig(port="/dev/ttyACM1", use_degrees=True),
        right_arm_config=SOLeaderConfig(port="/dev/ttyACM0", use_degrees=True),
        left_leader_id="1",
        right_leader_id="2",
        calibration_dir=_legacy_so101_calibration_dir(),
        id="crobotp_leader",
    )


def _default_cameras() -> dict[str, CameraConfig]:
    return {
        "top": OrbbecCameraConfig(
            serial_number=DEFAULT_ORBBEC_TOP_SERIAL,
            width=640,
            height=480,
            fps=30,
            warmup_s=2,
        ),
        "left_wrist": RealSenseCameraConfig(
            serial_number_or_name=DEFAULT_RS_LEFT_SERIAL,
            width=848,
            height=480,
            fps=30,
            warmup_s=2,
        ),
        "right_wrist": RealSenseCameraConfig(
            serial_number_or_name=DEFAULT_RS_RIGHT_SERIAL,
            width=848,
            height=480,
            fps=30,
            warmup_s=2,
        ),
    }


def _default_camera_encoder() -> VideoEncoderConfig:
    """H.264 + lower CRF: top JPG was sharp but AV1 crf=30 MP4 looked blocky in viz."""
    return VideoEncoderConfig(vcodec="h264", crf=18)


def _default_robot_for_teleop() -> CRPArmDualConfig:
    """Teleop: SO101 + CRP only (no cameras — faster connect, no USB contention)."""
    return CRPArmDualConfig(
        ip1="192.168.0.100",
        ip2="192.168.0.101",
        id="crobotp",
        cameras={},
    )


def _default_robot_for_calib() -> CRPArmDualConfig:
    return replace(_default_robot_for_teleop(), init_gj_on_connect=False)


def _default_robot_for_record() -> CRPArmDualConfig:
    return CRPArmDualConfig(
        ip1="192.168.0.100",
        ip2="192.168.0.101",
        id="crobotp",
        cameras=_default_cameras(),
    )


def ensure_crp_dual_default_cameras(robot: CRPArmDualConfig) -> None:
    """Restore top + wrist cameras when CLI ``--robot.ip*`` rebuilds an empty ``cameras`` dict."""
    if robot.cameras:
        return
    robot.cameras = _default_cameras()


@dataclass
class ArmGPConfig:
    """Per-arm GP / wrist / Z parameters (CLI: ``--left.*`` / ``--right.*``)."""

    gp_index: int = 10
    wrist_roll_sign: float = -1.0
    # 0 = do not map SO101 J4 (wrist_flex) to CRP orientation (tool stays vertical at align).
    wrist_flex_sign: float = 0.0
    wrist_roll_max_step_deg: float = 12.0
    wrist_flex_max_step_deg: float | None = 12.0
    z_floor_mm: float = 42.0
    z_scale: float = 2.0


@dataclass
class RightArmGPConfig(ArmGPConfig):
    """Right arm defaults (``gp_index=20`` survives partial ``--right.*`` CLI overrides)."""

    gp_index: int = 20
    wrist_roll_max_step_deg: float = 2.0
    wrist_flex_max_step_deg: float | None = 1.0


@dataclass
class TeleoperateDualCRPConfig:
    """Shared config for dual-arm CRP teleop loop."""

    teleop: BiSOLeaderConfig = field(default_factory=_default_teleop)
    robot: CRPArmDualConfig = field(default_factory=_default_robot_for_teleop)
    left: ArmGPConfig = field(default_factory=ArmGPConfig)
    right: RightArmGPConfig = field(default_factory=RightArmGPConfig)
    fps: int = 80
    gp_position_step_mm: float = 80.0
    gp_send_fps: int = 50
    # 0 = send gripper on every main-loop tick (uses ``fps``); else cap UI50 rate (Hz).
    gripper_send_fps: int = 0
    # Min SO101 gripper.pos change (0–100) before sending UI50 (~0.39 ≈ one UI step).
    gripper_min_pos_delta: float = 0.35
    gripper_ui_probe: bool = True
    gripper_ui_probe_hz: float = 1.0
    # Pause after servo enable before GP align/init (seconds); log countdown in terminal.
    gp_align_delay_s: float = 5.0
    # When True, load ``left/right.z_floor_mm`` from ``HF_LEROBOT_CALIBRATION/crp_dual_z_floor.json``.
    use_z_floor_calib: bool = True


@dataclass
class CalibrateZDualConfig:
    """Z-floor calibration: short teleop + single TCP sample per arm."""

    teleop: BiSOLeaderConfig = field(default_factory=_default_teleop)
    robot: CRPArmDualConfig = field(default_factory=_default_robot_for_calib)
    left: ArmGPConfig = field(default_factory=ArmGPConfig)
    right: RightArmGPConfig = field(default_factory=RightArmGPConfig)
    fps: int = 80
    gp_position_step_mm: float = 80.0
    gp_send_fps: int = 50
    gp_align_delay_s: float = 5.0
    calib_z_floor_mm: float = 0.0
    calib_z_scale: float = 1.0


@dataclass
class DualGPTiming:
    last_gp: float = 0.0
    last_gr: float = 0.0


@dataclass
class ArmTeleopState:
    """Per-arm teleop context built once at startup (hot loop reads fields only)."""

    label: str
    gp_align: CrpGPAlignState
    gp_index: int
    max_step_roll_per_loop: float | None
    max_step_flex_per_loop: float | None
    send_gps_fn: Callable[[int, list], bool]
    set_ui_fn: Callable[[int, int], None]
    pos_step_xy_per_loop: float = 0.0
    step_z_mm: float | None = None
    last_sent: list[float] = field(default_factory=list)
    command_gp: list[float] = field(default_factory=list)
    gripper_pos: float | None = None
    last_gripper_pos: float | None = None
    last_ui50: int | None = None


@dataclass
class CrpDualDatasetRecordConfig(DatasetRecordConfig):
    """CRP dual record defaults (class fields so partial ``--dataset.*`` CLI keeps fps=16 etc.)."""

    repo_id: str = DEFAULT_DATASET_REPO_ID
    # No default: pass ``--dataset.single_task=...`` on every ``lerobot-crp-record-dual`` invocation.
    single_task: str = ""
    fps: int = 16
    episode_time_s: int | float = 300
    reset_time_s: int | float = 30
    num_episodes: int = 30
    push_to_hub: bool = False
    num_image_writer_processes: int = 0
    num_image_writer_threads_per_camera: int = 2
    camera_encoder: VideoEncoderConfig = field(default_factory=_default_camera_encoder)

    def __post_init__(self) -> None:
        if not (self.single_task and self.single_task.strip()):
            raise ValueError(
                "Missing required --dataset.single_task (e.g. --dataset.single_task=assemble). "
                "Describe the task performed during recording; it is stored on every frame."
            )


@dataclass
class RecordDualCRPConfig:
    """Dual CRP dataset recording (80Hz GP teleop + dataset.fps write cadence)."""

    teleop: BiSOLeaderConfig = field(default_factory=_default_teleop)
    robot: CRPArmDualConfig = field(default_factory=_default_robot_for_record)
    dataset: CrpDualDatasetRecordConfig = field(default_factory=CrpDualDatasetRecordConfig)
    left: ArmGPConfig = field(default_factory=ArmGPConfig)
    right: RightArmGPConfig = field(default_factory=RightArmGPConfig)
    control_fps: int = CRP_RECORD_CONTROL_FPS
    gp_position_step_mm: float = 80.0
    gp_send_fps: int = 50
    gripper_send_fps: int = 0
    gripper_min_pos_delta: float = 0.35
    gripper_ui_probe: bool = True
    gripper_ui_probe_hz: float = 1.0
    gp_align_delay_s: float = 5.0
    display_data: bool = False
    play_sounds: bool = True
    resume: bool = False
    use_z_floor_calib: bool = True


@dataclass
class CrpDatasetReplayConfig:
    """Dataset slice for ``lerobot-crp-replay-dual``."""

    repo_id: str = "user/20260615_gyl_1"
    episode: int = 0
    root: str | Path | None = None
    # None = use dataset meta fps (typically 16 for CRP dual record).
    fps: float | None = None


@dataclass
class ReplayDualCRPConfig:
    """CLI config for dual CRP GJ dataset replay."""

    robot: CRPArmDualConfig = field(default_factory=_default_robot_for_teleop)
    dataset: CrpDatasetReplayConfig = field(default_factory=CrpDatasetReplayConfig)
    gj_register_left: int = 10
    gj_register_right: int = 20
    gj_trajectory_group_size: int = 5
    max_joint_delta_deg: float | None = 5.0
    speed_ratio: int | None = 20
    gp_lock_on_exit: bool = True
    gp_lock_on_start: bool = False
    gp_align_delay_s: float = 5.0
    play_sounds: bool = True


@dataclass
class DeployDualCRPConfig:
    """CLI config for dual CRP policy deploy (GJ10 / set_GJs_second GJ20)."""

    robot: CRPArmDualConfig = field(default_factory=_default_robot_for_record)
    policy: PreTrainedConfig | None = None
    single_task: str = "assemble"
    rename_map: dict[str, str] = field(default_factory=dict)
    fps: float = 4.0
    duration_s: float | None = 60.0
    gj_register_left: int = 10
    gj_register_right: int = 20
    gj_trajectory_group_size: int = 5
    max_joint_delta_deg: float | None = 3.0
    speed_ratio: int | None = 10
    gp_lock_on_exit: bool = True
    gp_align_delay_s: float = 5.0
    gripper_ui_probe: bool = True
    gripper_ui_probe_hz: float = 1.0
    # Policy UI50 below this value is sent as 0 (fully closed). null disables remapping.
    gripper_ui50_close_threshold: int | None = 100
    # Overwrite near-zero-std observation.state dims with train mean (avoids MEAN_STD blow-up).
    clamp_constant_state_dims: bool = True
    play_sounds: bool = True

    def __post_init__(self) -> None:
        from lerobot.configs import parser

        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = Path(policy_path)
        if self.policy is None:
            raise ValueError(
                "Deploy requires --policy.path=outputs/.../checkpoints/last/pretrained_model"
            )
        ensure_crp_dual_default_cameras(self.robot)

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


def teleop_cfg_from_record(record_cfg: RecordDualCRPConfig) -> TeleoperateDualCRPConfig:
    """Build teleop loop config: control at ``control_fps``, independent of ``dataset.fps``."""
    return TeleoperateDualCRPConfig(
        robot=record_cfg.robot,
        teleop=record_cfg.teleop,
        left=record_cfg.left,
        right=record_cfg.right,
        fps=record_cfg.control_fps,
        gp_position_step_mm=record_cfg.gp_position_step_mm,
        gp_send_fps=record_cfg.gp_send_fps,
        gripper_send_fps=record_cfg.gripper_send_fps,
        gripper_min_pos_delta=record_cfg.gripper_min_pos_delta,
        gripper_ui_probe=record_cfg.gripper_ui_probe,
        gripper_ui_probe_hz=record_cfg.gripper_ui_probe_hz,
        gp_align_delay_s=record_cfg.gp_align_delay_s,
        use_z_floor_calib=record_cfg.use_z_floor_calib,
    )


def teleop_cfg_for_calib(calib_cfg: CalibrateZDualConfig) -> TeleoperateDualCRPConfig:
    """Build teleop loop config for Z-floor calibration (relaxed z_floor, no calib file load)."""
    left = replace(
        calib_cfg.left,
        z_floor_mm=float(calib_cfg.calib_z_floor_mm),
        z_scale=float(calib_cfg.calib_z_scale),
    )
    right = replace(
        calib_cfg.right,
        z_floor_mm=float(calib_cfg.calib_z_floor_mm),
        z_scale=float(calib_cfg.calib_z_scale),
    )
    robot = replace(calib_cfg.robot, cameras={}, init_gj_on_connect=False)
    return TeleoperateDualCRPConfig(
        teleop=calib_cfg.teleop,
        robot=robot,
        left=left,
        right=right,
        fps=calib_cfg.fps,
        gp_position_step_mm=calib_cfg.gp_position_step_mm,
        gp_send_fps=calib_cfg.gp_send_fps,
        gripper_send_fps=0,
        gripper_ui_probe=False,
        gp_align_delay_s=calib_cfg.gp_align_delay_s,
        use_z_floor_calib=False,
    )

