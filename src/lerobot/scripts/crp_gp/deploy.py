"""Closed-loop policy deploy on dual CRP arms via GJ10/GJ20 (``CrpDualGjExecutor``)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TRAIN_CONFIG_NAME, TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import make_robot_action, validate_visual_features_consistency
from lerobot.processor import PolicyProcessorPipeline, RobotProcessorPipeline
from lerobot.processor.rename_processor import rename_stats
from lerobot.robots.crp_arm_dual.crp_arm_dual import CRPArmDual
from lerobot.scripts.crp_gp.action_executor import (
    CrpDualGjExecutor,
    read_dual_joint_snapshot,
    validate_dual_action_keys,
)
from lerobot.scripts.crp_gp.config import RIGHT_UI58_NOISE_FLOOR
from lerobot.scripts.crp_gp.record_utils import (
    read_action_ui50_bootstrap,
    read_deploy_observation,
)
from lerobot.scripts.crp_gp.ui_probe import GripperUiProbeManager
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_STR
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.feature_utils import build_dataset_frame, dataset_to_policy_features
from lerobot.utils.robot_utils import precise_sleep

logger = logging.getLogger(__name__)

# Dims with train std below this are treated as constant and overwritten with train mean.
_CONSTANT_STATE_STD_EPS = 1e-6


def _constant_state_dim_indices(
    state_names: list[str],
    stats: dict[str, Any] | None,
    *,
    std_eps: float = _CONSTANT_STATE_STD_EPS,
) -> tuple[list[int], list[float], list[str]]:
    """Return (indices, means, names) for ``observation.state`` dims with near-zero train std."""
    if not state_names or not stats:
        return [], [], []
    state_stats = stats.get(OBS_STATE) or stats.get("observation.state")
    if not isinstance(state_stats, dict):
        return [], [], []
    stds = state_stats.get("std")
    means = state_stats.get("mean")
    if stds is None or means is None:
        return [], [], []
    std_arr = np.asarray(stds, dtype=np.float64).reshape(-1)
    mean_arr = np.asarray(means, dtype=np.float64).reshape(-1)
    if len(std_arr) != len(state_names) or len(mean_arr) != len(state_names):
        logger.warning(
            "Skip constant-state clamp: stats len (std=%d mean=%d) != state names (%d)",
            len(std_arr),
            len(mean_arr),
            len(state_names),
        )
        return [], [], []
    idxs = [i for i, s in enumerate(std_arr) if float(s) < std_eps]
    return idxs, [float(mean_arr[i]) for i in idxs], [state_names[i] for i in idxs]


def clamp_constant_state_dims(
    obs_frame: dict[str, Any],
    *,
    indices: list[int],
    means: list[float],
) -> dict[str, Any]:
    """In-place: set constant train dims in ``observation.state`` to dataset mean."""
    if not indices:
        return obs_frame
    state = obs_frame.get(OBS_STATE)
    if state is None:
        return obs_frame
    arr = np.asarray(state, dtype=np.float32).copy()
    for i, mean in zip(indices, means, strict=True):
        arr[i] = np.float32(mean)
    obs_frame[OBS_STATE] = arr
    return obs_frame


@dataclass
class DeployLoopResult:
    ticks: int
    aborted: bool = False


def _policy_queue_len(policy: PreTrainedPolicy) -> int:
    queue = getattr(policy, "_action_queue", None)
    if queue is None:
        return 0
    return len(queue)


def policy_dir_for_train_config(policy_pretrained: str) -> str:
    p = Path(policy_pretrained).resolve()
    if (p / TRAIN_CONFIG_NAME).is_file():
        return str(p)
    sub = p / "pretrained_model"
    if (sub / TRAIN_CONFIG_NAME).is_file():
        return str(sub)
    raise FileNotFoundError(
        f"Could not find {TRAIN_CONFIG_NAME} under {p} or {sub}. "
        "Use --policy.path=outputs/.../checkpoints/last/pretrained_model"
    )


def training_dataset_meta(policy_pretrained: str) -> LeRobotDatasetMetadata:
    policy_dir = policy_dir_for_train_config(policy_pretrained)
    train_cfg = TrainPipelineConfig.from_pretrained(policy_dir)
    dcfg = train_cfg.dataset
    return LeRobotDatasetMetadata(dcfg.repo_id, root=dcfg.root, revision=dcfg.revision)


def load_policy_bundle(
    policy_cfg: PreTrainedConfig,
    *,
    rename_map: dict[str, str] | None = None,
) -> tuple[PreTrainedPolicy, PolicyProcessorPipeline, PolicyProcessorPipeline, LeRobotDatasetMetadata]:
    """Load policy + processors from CLI-resolved ``policy_cfg`` (same pattern as ``lerobot_deploy``)."""
    if policy_cfg.pretrained_path is None:
        raise ValueError("policy.pretrained_path is required")

    rename_map = rename_map or {}
    ds_meta = training_dataset_meta(str(policy_cfg.pretrained_path))
    if not rename_map:
        validate_visual_features_consistency(
            policy_cfg, dataset_to_policy_features(ds_meta.features)
        )

    policy = make_policy(policy_cfg, ds_meta=ds_meta, rename_map=rename_map)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        dataset_stats=rename_stats(ds_meta.stats, rename_map),
        preprocessor_overrides={
            "device_processor": {"device": policy_cfg.device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    return policy, preprocessor, postprocessor, ds_meta


def run_policy_deploy_crp_dual(
    robot: CRPArmDual,
    executor: CrpDualGjExecutor,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    ds_meta: LeRobotDatasetMetadata,
    robot_observation_processor: RobotProcessorPipeline[RobotObservation, RobotObservation],
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],
    ui_probe: GripperUiProbeManager | None = None,
    *,
    fps: float,
    duration_s: float | None,
    single_task: str | None,
    events: dict | None,
    clamp_constant_state_dims_enabled: bool = True,
) -> DeployLoopResult:
    """Fixed-rate loop: obs → policy → ``CrpDualGjExecutor.send_action``.

    When ``clamp_constant_state_dims_enabled`` is True (default), ``observation.state``
    dims with near-zero training ``std`` are overwritten with the training mean
    before inference — avoids MEAN_STD blow-ups on leftover constant dims.
    Obs UI: ui50 ← last sent action; ui57/ui58 from probe only; deploy-only
    right_ui58 < RIGHT_UI58_NOISE_FLOOR → 0 (left ui58 unchanged).
    """
    validate_dual_action_keys(list(ds_meta.features[ACTION]["names"]))
    executor.init_gj_registers()

    device = get_safe_torch_device(policy.config.device)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    state_names = list(ds_meta.features.get(OBS_STATE, {}).get("names") or [])
    const_idxs, const_means, const_names = ([], [], [])
    if clamp_constant_state_dims_enabled:
        const_idxs, const_means, const_names = _constant_state_dim_indices(
            state_names, ds_meta.stats
        )
        if const_names:
            logger.info(
                "Clamping constant obs state dims to train mean (std<%g): %s",
                _CONSTANT_STATE_STD_EPS,
                ", ".join(f"{n}={m:g}" for n, m in zip(const_names, const_means, strict=True)),
            )
        else:
            logger.info("No near-zero-std observation.state dims to clamp.")

    last_action_ui50 = read_action_ui50_bootstrap(ui_probe=ui_probe)
    logger.info(
        "Obs UI bootstrap ui50 L=%.0f R=%.0f (then copies last sent); "
        "deploy right_ui58 floor=<%g→0",
        last_action_ui50["left_ui50"],
        last_action_ui50["right_ui50"],
        RIGHT_UI58_NOISE_FLOOR,
    )

    interval_s = 1.0 / float(fps)
    start_joints = read_dual_joint_snapshot(robot)
    start_t = time.perf_counter()
    ticks = 0
    stationary_warned = False
    motion_check_after = max(int(fps * 3), 1)
    while True:
        if events is not None and events.get("exit_early"):
            logger.info("Exit requested (keyboard).")
            break
        if duration_s is not None and (time.perf_counter() - start_t) >= duration_s:
            logger.info("Duration %.1fs reached.", duration_s)
            break
        if not robot.is_connected:
            logger.error("CRP disconnected during deploy at tick %d.", ticks)
            return DeployLoopResult(ticks=ticks, aborted=True)

        loop_t0 = time.perf_counter()
        obs = read_deploy_observation(
            robot, ui_probe=ui_probe, last_action_ui50=last_action_ui50
        )
        obs_processed = robot_observation_processor(obs)
        obs_frame = build_dataset_frame(ds_meta.features, obs_processed, prefix=OBS_STR)
        if const_idxs:
            clamp_constant_state_dims(obs_frame, indices=const_idxs, means=const_means)

        queue_len_before = _policy_queue_len(policy)
        did_infer = queue_len_before == 0
        try:
            action_tensor = predict_action(
                observation=obs_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=policy.config.use_amp,
                task=single_task,
                robot_type=robot.name,
            )
            action_dict = make_robot_action(action_tensor, ds_meta.features)
        except Exception as exc:
            logger.error(
                "Policy inference failed at tick %d: %s (check cameras: %s)",
                ticks,
                exc,
                sorted(robot.cameras),
            )
            return DeployLoopResult(ticks=ticks, aborted=True)

        try:
            action_to_send = robot_action_processor((action_dict, obs_processed))
        except Exception as exc:
            logger.warning(
                "robot_action_processor failed at tick %d (%s); sending raw policy action.",
                ticks,
                exc,
            )
            action_to_send = action_dict

        sent = executor.send_action(action_to_send)
        last_action_ui50 = {
            "left_ui50": float(sent.get("left_ui50", last_action_ui50["left_ui50"])),
            "right_ui50": float(sent.get("right_ui50", last_action_ui50["right_ui50"])),
        }
        ticks += 1
        if did_infer:
            logger.debug("Policy inferred at tick %d (queue was empty).", ticks)

        if not stationary_warned and ticks >= motion_check_after:
            snap = read_dual_joint_snapshot(robot)
            left_moved = max(abs(a - b) for a, b in zip(snap.left, start_joints.left, strict=True))
            right_moved = max(
                abs(a - b) for a, b in zip(snap.right, start_joints.right, strict=True)
            )
            if left_moved < 1.0 and right_moved < 1.0:
                logger.warning(
                    "Arms barely moved after %d ticks (left Δmax=%.2f° right Δmax=%.2f°). "
                    "Ensure teach GJ programs are RUNNING (solid green).",
                    ticks,
                    left_moved,
                    right_moved,
                )
            stationary_warned = True

        dt_s = time.perf_counter() - loop_t0
        precise_sleep(max(interval_s - dt_s, 0.0))

    elapsed_s = time.perf_counter() - start_t
    logger.info("Deploy finished after %.1fs.", elapsed_s)
    return DeployLoopResult(ticks=ticks, aborted=False)
