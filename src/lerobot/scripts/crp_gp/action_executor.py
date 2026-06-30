"""Dual CRP joint + ui50 execution via GJ10 / set_GJs_second GJ20."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from lerobot.robots.crp_arm_dual.crp_arm_dual import CRPArmDual
from lerobot.scripts.crp_gp.config import ACTION_UI_KEYS, JOINT_POS_KEYS, TeleoperateDualCRPConfig
from lerobot.scripts.crp_gp.loop import ensure_gj_replay_ready, lock_gps_to_current_tcp
from lerobot.tools import TrajectoryProcessor

logger = logging.getLogger(__name__)

ArmLabel = Literal["left", "right"]


class RightJointBackend(str, Enum):
    """How to command the right arm (ip2)."""

    AUTO = "auto"
    SET_GJS_SECOND = "set_gjs_second"


# Heuristic: joint delta (deg) -> user TCP delta (mm / deg) per joint index j1..j6.
_JOINT_TO_GP_SCALE: tuple[float, float, float, float, float, float] = (
    3.5,
    3.5,
    2.5,
    1.0,
    1.0,
    1.0,
)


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
    right_joint_backend: RightJointBackend = RightJointBackend.AUTO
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


def joints_to_gp_from_baseline(
    baseline_joints: list[float],
    baseline_tcp: list[float],
    command_joints: list[float],
    scales: tuple[float, float, float, float, float, float] = _JOINT_TO_GP_SCALE,
) -> list[float]:
    """Legacy baseline-relative map (kept for tests)."""
    gp = [float(v) for v in baseline_tcp]
    for i, (j0, jt, s) in enumerate(
        zip(baseline_joints, command_joints, scales, strict=True)
    ):
        gp[i] += (float(jt) - float(j0)) * float(s)
    return gp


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


def _resolve_right_backend(robot: CRPArmDual, cfg: CrpDualGjExecutorConfig) -> RightJointBackend:
    pref = cfg.right_joint_backend
    if pref is not RightJointBackend.AUTO:
        return pref

    crp = robot.crp_arm_robot
    if hasattr(crp, "set_GJs_second"):
        logger.debug("Right arm: set_GJs_second (ip2).")
        return RightJointBackend.SET_GJS_SECOND
    raise RuntimeError(
        "set_GJs_second missing on CrpRobotPy; rebuild from ~/python_C++/CrpRobotPy "
        "and deploy CrpRobotPy.so to third_party/CrpRobotPy/"
    )


def _send_left_gjs(
    robot: CRPArmDual, gj_register: int, matrix: list[list[float]]
) -> tuple[bool, str]:
    ok = robot.set_GJs_first(gj_register, matrix)
    return ok, f"set_GJs(left,GJ{gj_register})"


def _send_right_joints(
    robot: CRPArmDual,
    gj_register: int,
    matrix: list[list[float]],
    backend: RightJointBackend,
) -> tuple[bool, str]:
    if backend is not RightJointBackend.SET_GJS_SECOND:
        raise RuntimeError(f"unsupported right joint backend: {backend.value}")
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
        self._right_backend = _resolve_right_backend(robot, cfg)
        self._gj_initialized = False
        self._lag_log_interval_s = 1.0
        self._last_lag_log_t = 0.0

        if self._right_backend is RightJointBackend.SET_GJS_SECOND:
            logger.debug("Right arm joint path: set_GJs_second (ip2).")
        else:
            logger.debug("Right arm joint backend: %s", self._right_backend.value)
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
            ok_right, right_path = _send_right_joints(
                self._robot,
                self._cfg.gj_register_right,
                right_mat,
                self._right_backend,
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

    def hold_current_pose(self) -> dict[str, float]:
        if not self._gj_initialized:
            self.init_gj_registers()
            return {}
        snap = read_dual_joint_snapshot(self._robot)
        action = {f"left_j{i}.pos": snap.left[i - 1] for i in range(1, 7)}
        action.update({f"right_j{i}.pos": snap.right[i - 1] for i in range(1, 7)})
        return self.send_action(action)


def validate_dual_action_keys(names: list[str]) -> None:
    missing = [k for k in JOINT_POS_KEYS if k not in names]
    if missing:
        raise ValueError(f"Dataset action missing joint keys: {missing}")
    missing_ui = [k for k in ACTION_UI_KEYS if k not in names]
    if missing_ui:
        logger.warning("Dataset action missing ui50 keys (gripper may not move): %s", missing_ui)
