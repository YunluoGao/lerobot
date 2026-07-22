# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Dual CRP Z-floor calibration via a short SO101 teleop session.

Temporarily sets ``z_floor_mm=0`` so leaders can drive followers to the lowest safe
height, then samples user-frame TCP Z once per arm (``l`` / ``r`` hotkeys).
Results are written to ``HF_LEROBOT_CALIBRATION/crp_dual_z_floor.json`` for teleop/record
(see ``crp_gp.config`` for persist/load/apply helpers).
"""

from __future__ import annotations

import logging
import select
import sys
import termios
import threading
import time
import tty
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from lerobot.configs import parser
from lerobot.model.kinematics import RobotKinematics
from lerobot.robots import make_robot_from_config
from lerobot.robots.crp_arm_dual.crp_arm_dual import CRPArmDual
from lerobot.robots.crp_arm_dual.sdk import exit_process_after_dual_disconnect
from lerobot.scripts.crp_gp.config import (
    CalibrateZDualConfig,
    DualGPTiming,
    TeleoperateDualCRPConfig,
    default_z_floor_calib_path,
    save_z_floor_calib,
    teleop_cfg_for_calib,
)
from lerobot.scripts.crp_gp.loop import (
    TARGET_FRAME_NAME,
    TeleopStop,
    advance_dual_gp_teleop,
    lock_gps_to_current_tcp,
    prepare_dual_gp_teleop_startup,
)
from lerobot.scripts.crp_gp.mappers.so101_urdf import SO101_ARM_MOTOR_NAMES, resolve_so101_urdf_path
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)

ArmLabel = Literal["left", "right"]


def _z_floor_from_sample(z_mm: float) -> float:
    return round(float(z_mm), 1)


def _open_terminal_input():
    try:
        return open("/dev/tty", "r+b", buffering=0), True  # noqa: SIM115
    except OSError:
        if sys.stdin.isatty():
            return sys.stdin, False
        return None, False


def _read_terminal_char(stream) -> str:
    chunk = stream.read(1)
    if isinstance(chunk, bytes):
        return chunk.decode("latin-1", errors="replace")
    return chunk


def new_calib_key_events() -> dict[str, bool]:
    return {
        "sample_left": False,
        "sample_right": False,
        "quit": False,
    }


@contextmanager
def stdin_calib_hotkeys(events: dict[str, bool]) -> Iterator[None]:
    """Background poll for l / r / q (terminal must stay focused)."""
    tty_in, owns_tty = _open_terminal_input()
    if tty_in is None:
        logging.warning(
            "无交互终端（/dev/tty）：热键不可用。请在真实 shell 中运行本命令。"
        )
        yield
        return

    stop = threading.Event()
    old_term = termios.tcgetattr(tty_in)

    def _poll_keys() -> None:
        while not stop.is_set():
            try:
                ready, _, _ = select.select([tty_in], [], [], 0.05)
            except (ValueError, OSError):
                break
            if not ready:
                continue
            try:
                ch = _read_terminal_char(tty_in).lower()
            except (ValueError, OSError):
                break
            if ch == "l":
                events["sample_left"] = True
            elif ch == "r":
                events["sample_right"] = True
            elif ch == "q":
                events["quit"] = True

    poll_thread: threading.Thread | None = None
    try:
        tty.setcbreak(tty_in.fileno())
        attr = termios.tcgetattr(tty_in)
        attr[3] &= ~termios.ECHO
        termios.tcsetattr(tty_in, termios.TCSADRAIN, attr)
        termios.tcflush(tty_in, termios.TCIFLUSH)
        poll_thread = threading.Thread(target=_poll_keys, daemon=True, name="stdin_calib_hotkeys")
        poll_thread.start()
        yield
    finally:
        stop.set()
        if poll_thread is not None:
            poll_thread.join(timeout=0.2)
        termios.tcsetattr(tty_in, termios.TCSADRAIN, old_term)
        if owns_tty:
            tty_in.close()


def _print_calib_banner(calib_z_floor_mm: float) -> None:
    calib_path = default_z_floor_calib_path()
    print()
    print("=" * 60)
    print("  双 CRP 臂 Z 下限标定（遥操单次采样）")
    print("=" * 60)
    print()
    print("  安全提示：")
    print(f"    · 标定阶段软件 Z 下限已设为 {calib_z_floor_mm:.1f} mm，从臂可继续下探。")
    print("    · 请人在旁监护，慢速下压主臂，避免碰撞桌面或工装。")
    print()
    print("  操作步骤（请保持本终端窗口聚焦）：")
    print("    1) 只动左主臂，将左从臂压到最低安全高度")
    print("    2) 按 l 键 — 单次采样左臂 TCP Z")
    print("    3) 只动右主臂，将右从臂压到最低安全高度")
    print("    4) 按 r 键 — 单次采样右臂 TCP Z")
    print("    5) 两侧采样完成后按 q 键 — 保存并结束")
    print()
    print("  z_floor_mm = 采样 Z（无安全余量）")
    print(f"  保存路径：{calib_path}")
    print("  遥操 / 录制将默认自动读取该文件。")
    print()
    print("  热键：l = 采样左臂 | r = 采样右臂 | q = 结束")
    print("=" * 60)
    print()


def _print_sample_result(arm: ArmLabel, z_mm: float, pose: list[float]) -> None:
    label = "左臂" if arm == "left" else "右臂"
    print(
        f"  ✓ {label}已采样：TCP Z = {z_mm:.1f} mm  "
        f"(完整位姿 X={pose[0]:.1f}, Y={pose[1]:.1f}, Z={pose[2]:.1f} mm)"
    )


def _print_already_sampled(arm: ArmLabel) -> None:
    label = "左臂" if arm == "left" else "右臂"
    other = "右臂并按 r" if arm == "left" else "左臂并按 l"
    print(f"  · {label}已采样（单次），请摆{other}，或两侧完成后按 q。")


def _print_final_results(
    *,
    left_z: float | None,
    right_z: float | None,
    saved_path: str | None,
) -> None:
    print()
    print("=" * 60)
    print("  标定结果")
    print("=" * 60)
    if left_z is not None:
        print(f"  左臂  采样 Z = {left_z:.1f} mm  →  z_floor_mm = {_z_floor_from_sample(left_z):.1f}")
    else:
        print("  左臂  未采样")
    if right_z is not None:
        print(f"  右臂  采样 Z = {right_z:.1f} mm  →  z_floor_mm = {_z_floor_from_sample(right_z):.1f}")
    else:
        print("  右臂  未采样")
    print()
    if saved_path:
        print(f"  已保存至 {saved_path}")
        print("  可直接运行 lerobot-crp-tele-dual / lerobot-crp-record-dual（无需再抄参数）。")
    else:
        print("  未保存（需左右臂均采样）。请重新运行标定。")
    print("=" * 60)
    print()


def _sample_tcp_z(robot: CRPArmDual, arm: ArmLabel) -> tuple[float, list[float]]:
    raw = robot.read_end_pose_first() if arm == "left" else robot.read_end_pose_second()
    pose = [float(v) for v in raw]
    return pose[2], pose


def run_calib_teleop_loop(
    teleop,
    robot: CRPArmDual,
    kinematics: RobotKinematics,
    cfg: TeleoperateDualCRPConfig,
    *,
    calib_z_floor_mm: float,
) -> tuple[float | None, float | None]:
    arms, _ = prepare_dual_gp_teleop_startup(teleop, robot, kinematics, cfg, ui_probe=None)
    timing = DualGPTiming()
    limit_gp_step = cfg.gp_position_step_mm > 0
    disconnect_streak = [0]
    samples: dict[ArmLabel, float | None] = {"left": None, "right": None}
    events = new_calib_key_events()

    _print_calib_banner(calib_z_floor_mm)

    with stdin_calib_hotkeys(events):
        while not events["quit"]:
            t0 = time.perf_counter()
            try:
                advance_dual_gp_teleop(
                    teleop,
                    robot,
                    kinematics,
                    cfg,
                    arms,
                    timing,
                    limit_gp_step=limit_gp_step,
                    disconnect_streak=disconnect_streak,
                )
            except TeleopStop as exc:
                logger.error("遥操循环异常退出: %s", exc.reason)
                break

            if events["sample_left"]:
                events["sample_left"] = False
                if samples["left"] is None:
                    try:
                        z_mm, pose = _sample_tcp_z(robot, "left")
                    except Exception as exc:
                        print(f"  ✗ 左臂 TCP 读取失败: {exc}")
                    else:
                        samples["left"] = z_mm
                        _print_sample_result("left", z_mm, pose)
                        if samples["right"] is None:
                            print("  → 请只动右主臂压到最低安全位，然后按 r。")
                        else:
                            print("  → 左右臂均已采样，按 q 结束。")
                else:
                    _print_already_sampled("left")

            if events["sample_right"]:
                events["sample_right"] = False
                if samples["right"] is None:
                    try:
                        z_mm, pose = _sample_tcp_z(robot, "right")
                    except Exception as exc:
                        print(f"  ✗ 右臂 TCP 读取失败: {exc}")
                    else:
                        samples["right"] = z_mm
                        _print_sample_result("right", z_mm, pose)
                        if samples["left"] is None:
                            print("  → 请只动左主臂压到最低安全位，然后按 l。")
                        else:
                            print("  → 左右臂均已采样，按 q 结束。")
                else:
                    _print_already_sampled("right")

            precise_sleep(max(1 / cfg.fps - (time.perf_counter() - t0), 0.0))

    if samples["left"] is None or samples["right"] is None:
        missing = []
        if samples["left"] is None:
            missing.append("左臂")
        if samples["right"] is None:
            missing.append("右臂")
        print(f"  注意：{'、'.join(missing)} 未采样。")

    return samples["left"], samples["right"]


@parser.wrap()
def calibrate_z_dual(cfg: CalibrateZDualConfig) -> None:
    init_logging()
    teleop_cfg = teleop_cfg_for_calib(cfg)

    teleop = make_teleoperator_from_config(teleop_cfg.teleop)
    robot = make_robot_from_config(teleop_cfg.robot)
    if not isinstance(robot, CRPArmDual):
        raise TypeError(f"Expected CRPArmDual, got {type(robot)}")

    teleop.connect()
    try:
        robot.connect(calibrate=False)
    except Exception:
        teleop.disconnect()
        raise

    urdf_path = resolve_so101_urdf_path()
    kinematics = RobotKinematics(
        urdf_path=urdf_path,
        target_frame_name=TARGET_FRAME_NAME,
        joint_names=list(SO101_ARM_MOTOR_NAMES),
    )

    left_z: float | None = None
    right_z: float | None = None
    saved_path: str | None = None
    try:
        left_z, right_z = run_calib_teleop_loop(
            teleop,
            robot,
            kinematics,
            teleop_cfg,
            calib_z_floor_mm=cfg.calib_z_floor_mm,
        )
    except KeyboardInterrupt:
        print("\n  已中断（Ctrl+C）。")
    finally:
        if left_z is not None and right_z is not None:
            out = save_z_floor_calib(
                left_z_floor_mm=_z_floor_from_sample(left_z),
                right_z_floor_mm=_z_floor_from_sample(right_z),
                left_sampled_z_mm=left_z,
                right_sampled_z_mm=right_z,
            )
            saved_path = str(out)
        _print_final_results(left_z=left_z, right_z=right_z, saved_path=saved_path)
        try:
            lock_gps_to_current_tcp(robot, teleop_cfg)
        except Exception as exc:
            logger.warning("退出时 GP 锁定失败: %s", exc)
        robot.disconnect()
        teleop.disconnect()
        exit_process_after_dual_disconnect()


def main() -> None:
    register_third_party_plugins()
    calibrate_z_dual()


if __name__ == "__main__":
    main()
