"""Dual CRP joint + ui50 execution via GJ10 / set_GJs_second GJ20, plus dataset replay."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.crp_arm_dual.crp_arm_dual import CRPArmDual
from lerobot.scripts.crp_gp.config import ACTION_UI_KEYS, JOINT_POS_KEYS, TeleoperateDualCRPConfig
from lerobot.scripts.crp_gp.loop import ensure_gj_replay_ready, lock_gps_to_current_tcp
from lerobot.tools import TrajectoryProcessor
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep

logger = logging.getLogger(__name__)

ArmLabel = Literal["left", "right"]


@dataclass
class JointSnapshot:
    left: list[float]
    right: list[float]

    def arm_joints(self, arm: ArmLabel) -> list[float]:
        return self.left if arm == "left" else self.right


@dataclass
class CrpDualGjExecutorConfig:
    gj_register_left: int = 10
    gj_register_right: int = 20
    gj_trajectory_group_size: int = 5
    max_joint_delta_deg: float | None = None
    gp_align_delay_s: float = 0.0
    # Deploy-only: UI50 below this value is sent as 0 (fully closed). None = no remapping.
    gripper_ui50_close_threshold: int | None = None


def read_dual_joint_snapshot(robot: CRPArmDual) -> JointSnapshot:
    raw = robot.read_crp_joints()
    left = [float(raw[f"left_j{i}.pos"]) for i in range(1, 7)]
    right = [float(raw[f"right_j{i}.pos"]) for i in range(1, 7)]
    return JointSnapshot(left=left, right=right)


def action_array_to_dict(names: list[str], values: Any) -> dict[str, float]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    return {name: float(values[i]) for i, name in enumerate(names)}


def extract_arm_joints(action: dict[str, float], arm: ArmLabel) -> list[float]:
    prefix = arm
    return [float(action[f"{prefix}_j{i}.pos"]) for i in range(1, 7)]


def clamp_joints_toward(
    current: list[float], target: list[float], max_delta_deg: float
) -> list[float]:
    if max_delta_deg <= 0:
        return [float(v) for v in target]
    out: list[float] = []
    for c, t in zip(current, target, strict=True):
        delta = float(t) - float(c)
        if abs(delta) > max_delta_deg:
            delta = max_delta_deg if delta > 0 else -max_delta_deg
        out.append(float(c) + delta)
    return out


def joint_tracking_error(current: list[float], target: list[float]) -> float:
    return max(abs(float(c) - float(t)) for c, t in zip(current, target, strict=True))


def _gj_command_matrix(joints: list[float], group_size: int) -> list[list[float]]:
    """Same layout as crp_arm connect init (``init_matrix`` × group_size)."""
    traj = TrajectoryProcessor(max_points=1, max_joints=group_size)
    return traj.init_matrix(joints, group_size)


def _tele_cfg_for_gj_lock(robot: CRPArmDual, cfg: CrpDualGjExecutorConfig) -> TeleoperateDualCRPConfig:
    tele_cfg = TeleoperateDualCRPConfig(robot=robot.config)
    tele_cfg.left.gp_index = cfg.gj_register_left
    tele_cfg.right.gp_index = cfg.gj_register_right
    return tele_cfg


# Brief gap between left/right set_GJs on one SDK session (controller processes one GJ bank at a time).
_GJ_DUAL_ARM_GAP_S = 0.02


def _ensure_set_gjs_second(robot: CRPArmDual) -> None:
    if not hasattr(robot.crp_arm_robot, "set_GJs_second"):
        raise RuntimeError(
            "set_GJs_second missing on CrpRobotPy; rebuild from ~/python_C++/CrpRobotPy "
            "and deploy CrpRobotPy.so to third_party/CrpRobotPy/"
        )


def _send_left_gjs(
    robot: CRPArmDual, gj_register: int, matrix: list[list[float]]
) -> tuple[bool, str]:
    ok = robot.set_GJs_first(gj_register, matrix)
    return ok, f"set_GJs(left,GJ{gj_register})"


def _send_right_gjs(
    robot: CRPArmDual,
    gj_register: int,
    matrix: list[list[float]],
) -> tuple[bool, str]:
    ok = robot.set_GJs_second(gj_register, matrix)
    return ok, f"set_GJs_second(GJ{gj_register})"


def clamp_gripper_ui50(raw: float, close_threshold: int | None = None) -> int:
    """Map policy/dataset UI50 to CRP command (0 closed, 255 open).

    When ``close_threshold`` is set, values strictly below it are sent as 0 (fully closed).
    """
    ui_val = int(round(float(raw)))
    if close_threshold is not None and ui_val < close_threshold:
        ui_val = 0
    return int(max(0, min(255, ui_val)))


def _apply_action_ui50(
    robot: CRPArmDual,
    action: dict[str, float],
    sent: dict[str, float],
    *,
    close_threshold: int | None = None,
) -> None:
    for key in ACTION_UI_KEYS:
        if key not in action:
            continue
        ui_val = clamp_gripper_ui50(action[key], close_threshold)
        if key == "left_ui50":
            robot.set_gripper_open_first(ui_val)
        else:
            robot.set_gripper_open_second(ui_val)
        sent[key] = float(ui_val)


class CrpDualGjExecutor:
    """Send dataset/policy actions: 12 joint angles + left/right ui50."""

    def __init__(self, robot: CRPArmDual, cfg: CrpDualGjExecutorConfig) -> None:
        self._robot = robot
        self._cfg = cfg
        self._lock = threading.RLock()
        _ensure_set_gjs_second(robot)
        self._gj_initialized = False
        self._lag_log_interval_s = 1.0
        self._last_lag_log_t = 0.0
        logger.debug("Right arm joint path: set_GJs_second (ip2).")
        if cfg.gripper_ui50_close_threshold is not None:
            logger.info(
                "UI50 close threshold: values < %d sent as 0 (fully closed).",
                cfg.gripper_ui50_close_threshold,
            )

    def _plan_joint_commands(
        self, action: dict[str, float], snapshot: JointSnapshot
    ) -> tuple[list[float], list[float], dict[str, float]]:
        left_tgt = extract_arm_joints(action, "left")
        right_tgt = extract_arm_joints(action, "right")
        max_delta = self._cfg.max_joint_delta_deg
        if max_delta is not None:
            left_cmd = clamp_joints_toward(snapshot.left, left_tgt, max_delta)
            right_cmd = clamp_joints_toward(snapshot.right, right_tgt, max_delta)
        else:
            left_cmd = left_tgt
            right_cmd = right_tgt
        sent: dict[str, float] = {}
        for i, val in enumerate(left_cmd, start=1):
            sent[f"left_j{i}.pos"] = val
        for i, val in enumerate(right_cmd, start=1):
            sent[f"right_j{i}.pos"] = val
        return left_cmd, right_cmd, sent

    def _send_dual_gj(self, left_cmd: list[float], right_cmd: list[float]) -> tuple[bool, bool, str]:
        gs = self._cfg.gj_trajectory_group_size
        left_mat = _gj_command_matrix(left_cmd, gs)
        right_mat = _gj_command_matrix(right_cmd, gs)
        with self._lock:
            ok_left, left_path = _send_left_gjs(self._robot, self._cfg.gj_register_left, left_mat)
            time.sleep(_GJ_DUAL_ARM_GAP_S)
            ok_right, right_path = _send_right_gjs(
                self._robot,
                self._cfg.gj_register_right,
                right_mat,
            )
        return ok_left, ok_right, right_path

    def init_gj_registers(self) -> None:
        ensure_gj_replay_ready(self._robot, delay_s=self._cfg.gp_align_delay_s)
        tele_cfg = _tele_cfg_for_gj_lock(self._robot, self._cfg)
        lock_gps_to_current_tcp(self._robot, tele_cfg)
        snap = read_dual_joint_snapshot(self._robot)
        ok_left, ok_right, path = self._send_dual_gj(snap.left, snap.right)
        logger.info("GJ init left: ok=%s | right: ok=%s path=%s", ok_left, ok_right, path)
        self._gj_initialized = True

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if not self._gj_initialized:
            raise RuntimeError("Call init_gj_registers() first.")

        snapshot = read_dual_joint_snapshot(self._robot)
        left_cmd, right_cmd, sent = self._plan_joint_commands(action, snapshot)
        ok_left, ok_right, path = self._send_dual_gj(left_cmd, right_cmd)
        if not ok_left or not ok_right:
            logger.warning(
                "Joint write rejected (left=%s right=%s path=%s)",
                ok_left,
                ok_right,
                path,
            )

        _apply_action_ui50(
            self._robot,
            action,
            sent,
            close_threshold=self._cfg.gripper_ui50_close_threshold,
        )

        after = read_dual_joint_snapshot(self._robot)
        left_cmd_err = joint_tracking_error(after.left, left_cmd)
        right_cmd_err = joint_tracking_error(after.right, right_cmd)
        if left_cmd_err > 5.0 or right_cmd_err > 5.0:
            now = time.perf_counter()
            if now - self._last_lag_log_t >= self._lag_log_interval_s:
                self._last_lag_log_t = now
                logger.warning(
                    "Large joint tracking error vs command: left=%.2fdeg right=%.2fdeg",
                    left_cmd_err,
                    right_cmd_err,
                )

        return sent


def validate_dual_action_keys(names: list[str]) -> None:
    missing = [k for k in JOINT_POS_KEYS if k not in names]
    if missing:
        raise ValueError(f"Dataset action missing joint keys: {missing}")
    missing_ui = [k for k in ACTION_UI_KEYS if k not in names]
    if missing_ui:
        logger.warning("Dataset action missing ui50 keys (gripper may not move): %s", missing_ui)


@dataclass
class ReplayLoopResult:
    frames: int
    aborted: bool = False


def _check_stationary_motion(
    robot: CRPArmDual,
    start_joints,
    *,
    sent_frames: int,
    motion_check_after: int,
    stationary_warned: bool,
) -> bool:
    if stationary_warned or sent_frames < motion_check_after:
        return stationary_warned
    now = read_dual_joint_snapshot(robot)
    left_moved = max(abs(a - b) for a, b in zip(now.left, start_joints.left, strict=True))
    right_moved = max(abs(a - b) for a, b in zip(now.right, start_joints.right, strict=True))
    if left_moved < 1.0 and right_moved < 1.0:
        logger.warning(
            "Arms barely moved after %d frames (left Δmax=%.2fdeg right Δmax=%.2fdeg). "
            "GJ registers updated but arms did not move — ensure GP was locked at session "
            "start and teach-pendant program is running (solid green).",
            sent_frames,
            left_moved,
            right_moved,
        )
    return True


def replay_episode_crp_dual(
    robot: CRPArmDual,
    dataset: LeRobotDataset,
    executor: CrpDualGjExecutor,
    *,
    fps: float,
) -> ReplayLoopResult:
    """Replay one dataset episode on dual CRP arms (GJ10 + set_GJs_second GJ20)."""
    if dataset.num_frames == 0:
        logger.warning("Episode has 0 frames; nothing to replay.")
        return ReplayLoopResult(frames=0)

    action_names = list(dataset.meta.features[ACTION]["names"])
    validate_dual_action_keys(action_names)

    logger.info(
        "Replaying %s episode %s: %d frames @ %.3f Hz",
        dataset.repo_id,
        dataset.episodes,
        dataset.num_frames,
        fps,
    )

    executor.init_gj_registers()
    start_joints = read_dual_joint_snapshot(robot)

    interval_s = 1.0 / float(fps)
    sent_frames = 0
    stationary_warned = False
    motion_check_after = max(int(fps * 3), 1)

    for idx in range(dataset.num_frames):
        loop_t0 = time.perf_counter()

        if not robot.is_connected:
            logger.error("CRP disconnected during replay at frame %d; stopping.", idx)
            return ReplayLoopResult(frames=sent_frames, aborted=True)

        action_array = dataset[idx][ACTION]
        action = action_array_to_dict(action_names, action_array)
        executor.send_action(action)
        sent_frames += 1

        if idx == 0 or (idx + 1) % max(1, int(fps)) == 0:
            logger.info("Replay frame %d/%d", idx + 1, dataset.num_frames)

        stationary_warned = _check_stationary_motion(
            robot,
            start_joints,
            sent_frames=sent_frames,
            motion_check_after=motion_check_after,
            stationary_warned=stationary_warned,
        )

        dt_s = time.perf_counter() - loop_t0
        precise_sleep(max(interval_s - dt_s, 0.0))

    logger.info("Replay finished: %d frames sent.", sent_frames)
    return ReplayLoopResult(frames=sent_frames)
