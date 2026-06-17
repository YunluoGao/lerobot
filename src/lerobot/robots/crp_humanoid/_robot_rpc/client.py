"""gRPC client for 2204 industrial PC (ros2_grpc_bridge), no ROS2 required on 2404."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import grpc

from . import robot_rpc_pb2 as pb2
from . import robot_rpc_pb2_grpc as pb2_grpc

logger = logging.getLogger(__name__)


class Robot2204:
    """2204 gRPC client wrapping ``RobotControl`` service streams and commands."""

    def __init__(
        self,
        server_addr: str = "192.168.15.100:50051",
        stream_rate_hz: float = 100.0,
    ):
        self.server_addr = server_addr
        self.stream_rate_hz = stream_rate_hz
        self._channel: grpc.Channel | None = None
        self._stub: pb2_grpc.RobotControlStub | None = None
        self._latest_motor_state: pb2.MultiMotorState | None = None
        self._latest_hand_state: pb2.JointSkillfulHandState | None = None
        self._latest_motor_cmd: pb2.MotorCommand | None = None
        self._latest_hand_cmd: pb2.SkillfulHandCommand | None = None
        self._motor_state_lock = threading.Lock()
        self._hand_state_lock = threading.Lock()
        self._motor_cmd_lock = threading.Lock()
        self._hand_cmd_lock = threading.Lock()
        self._running = False
        self._connected = False
        self._motor_state_stream_thread: threading.Thread | None = None
        self._hand_state_stream_thread: threading.Thread | None = None
        self._motor_cmd_stream_thread: threading.Thread | None = None
        self._hand_cmd_stream_thread: threading.Thread | None = None
        self._stream_threads: tuple[threading.Thread | None, ...] = (None, None, None, None)

    @property
    def is_connected(self) -> bool:
        return self._connected and self._channel is not None and self._stub is not None

    def connect(self, timeout_sec: float = 10.0) -> None:
        """Connect, health-check, and start background state/command streams."""
        self._channel = grpc.insecure_channel(
            self.server_addr,
            options=[
                ("grpc.enable_http_proxy", 0),
                ("grpc.keepalive_time_ms", 10000),
                ("grpc.keepalive_timeout_ms", 5000),
                ("grpc.max_receive_message_length", 4 * 1024 * 1024),
            ],
        )
        self._stub = pb2_grpc.RobotControlStub(self._channel)

        try:
            grpc.channel_ready_future(self._channel).result(timeout=timeout_sec)
        except grpc.FutureTimeoutError as exc:
            raise ConnectionError(
                f"Cannot connect to gRPC server {self.server_addr} ({timeout_sec}s timeout). "
                "Check ros2_grpc_bridge on 2204, IP/port, firewall, and proxy settings."
            ) from exc

        try:
            resp = self._stub.HealthCheck(pb2.Empty(), timeout=timeout_sec)
        except grpc.RpcError as exc:
            raise ConnectionError(f"gRPC connected but HealthCheck failed: {exc.details()}") from exc

        if not resp.success:
            raise RuntimeError(f"HealthCheck failed: {resp.message}")

        self._running = True
        self._connected = True
        self._motor_state_stream_thread = threading.Thread(
            target=self._motor_state_stream_loop, daemon=True, name="robot2204-motor-state"
        )
        self._hand_state_stream_thread = threading.Thread(
            target=self._hand_state_stream_loop, daemon=True, name="robot2204-hand-state"
        )
        self._motor_cmd_stream_thread = threading.Thread(
            target=self._motor_cmd_stream_loop, daemon=True, name="robot2204-motor-cmd"
        )
        self._hand_cmd_stream_thread = threading.Thread(
            target=self._hand_cmd_stream_loop, daemon=True, name="robot2204-hand-cmd"
        )
        self._motor_state_stream_thread.start()
        self._hand_state_stream_thread.start()
        self._motor_cmd_stream_thread.start()
        self._hand_cmd_stream_thread.start()
        self._stream_threads = (
            self._motor_state_stream_thread,
            self._hand_state_stream_thread,
            self._motor_cmd_stream_thread,
            self._hand_cmd_stream_thread,
        )
        self._wait_for_stream_data(timeout_sec=min(timeout_sec, 5.0))
        logger.info("Connected to gRPC robot server at %s", self.server_addr)

    def _wait_for_stream_data(self, timeout_sec: float = 5.0) -> None:
        """Block until at least one state stream delivers its first message."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._motor_state_lock:
                has_motor = self._latest_motor_state is not None
            with self._hand_state_lock:
                has_hand = self._latest_hand_state is not None
            if has_motor or has_hand:
                return
            time.sleep(0.02)
        logger.warning(
            "No motor/hand state received within %.1fs after connect (streams may still be starting).",
            timeout_sec,
        )

    def _stream_rpc_error(self, exc: BaseException) -> bool:
        """Return True if the stream loop should exit quietly during shutdown."""
        if not self._running:
            return True
        if isinstance(exc, ValueError) and "Channel closed" in str(exc):
            return True
        return False

    def _motor_state_stream_loop(self) -> None:
        assert self._stub is not None
        while self._running:
            try:
                req = pb2.StreamRequest(rate_hz=self.stream_rate_hz)
                for state in self._stub.StreamMotorState(req):
                    with self._motor_state_lock:
                        self._latest_motor_state = state
            except (grpc.RpcError, ValueError) as exc:
                if self._stream_rpc_error(exc):
                    break
                logger.warning("Motor state stream disconnected: %s — retrying in 1s", exc)
                time.sleep(1.0)

    def _hand_state_stream_loop(self) -> None:
        assert self._stub is not None
        while self._running:
            try:
                req = pb2.StreamRequest(rate_hz=self.stream_rate_hz)
                for state in self._stub.StreamSkillfulHandState(req):
                    with self._hand_state_lock:
                        self._latest_hand_state = state
            except (grpc.RpcError, ValueError) as exc:
                if self._stream_rpc_error(exc):
                    break
                logger.warning("Hand state stream disconnected: %s — retrying in 1s", exc)
                time.sleep(1.0)

    def _motor_cmd_stream_loop(self) -> None:
        assert self._stub is not None
        while self._running:
            try:
                req = pb2.StreamRequest(rate_hz=self.stream_rate_hz)
                for cmd in self._stub.StreamMotorCommand(req):
                    with self._motor_cmd_lock:
                        self._latest_motor_cmd = cmd
            except (grpc.RpcError, ValueError) as exc:
                if self._stream_rpc_error(exc):
                    break
                logger.warning("Motor command stream disconnected: %s — retrying in 1s", exc)
                time.sleep(1.0)

    def _hand_cmd_stream_loop(self) -> None:
        assert self._stub is not None
        while self._running:
            try:
                req = pb2.StreamRequest(rate_hz=self.stream_rate_hz)
                for cmd in self._stub.StreamSkillfulHandCommand(req):
                    with self._hand_cmd_lock:
                        self._latest_hand_cmd = cmd
            except (grpc.RpcError, ValueError) as exc:
                if self._stream_rpc_error(exc):
                    break
                logger.warning("Hand command stream disconnected: %s — retrying in 1s", exc)
                time.sleep(1.0)

    def get_multi_motor_state_detail(self) -> dict[str, Any]:
        with self._motor_state_lock:
            state = self._latest_motor_state
        if state is None:
            return {}

        motors = [
            {
                "motor_id": s.motor_id,
                "position": s.position,
                "current": s.current,
                "speed": s.speed,
                "torque": s.torque,
                "error_code": s.error_code,
                "control_mode": s.control_mode,
            }
            for s in state.states
        ]
        return {
            "topic": "/multi_motor_state",
            "type": "ti5_interfaces/msg/MultiMotorState",
            "device_ind": state.device_ind,
            "can_ind": state.can_ind,
            "num_of_actuator": state.num_of_actuator,
            "timestamp_ns": state.timestamp_ns,
            "states": motors,
        }

    def get_skillful_hand_state_detail(self) -> dict[str, Any]:
        with self._hand_state_lock:
            state = self._latest_hand_state
        if state is None:
            return {}

        return {
            "topic": "/position_control/path_skillfulHand_point",
            "type": "ti5_interfaces/msg/JointSkillfulHandState",
            "fingerpos": list(state.fingerpos),
            "fingerspd": list(state.fingerspd),
            "fingercur": list(state.fingercur),
            "fingerstatus": list(state.fingerstatus),
            "timestamp_ns": state.timestamp_ns,
        }

    def get_motor_command_detail(self) -> dict[str, Any]:
        with self._motor_cmd_lock:
            cmd = self._latest_motor_cmd
        if cmd is None:
            return {}

        return {
            "topic": "/motor_command",
            "type": "ti5_interfaces/msg/MotorCommand",
            "control_mode": cmd.control_mode,
            "motor_ids": list(cmd.motor_ids),
            "targets": list(cmd.targets),
            "timestamp_ns": cmd.timestamp_ns,
        }

    def get_skillful_hand_command_detail(self) -> dict[str, Any]:
        with self._hand_cmd_lock:
            cmd = self._latest_hand_cmd
        if cmd is None:
            return {}

        return {
            "topic": "/skillfulHand_command",
            "type": "ti5_interfaces/msg/SkillfulHandCommand",
            "control_skillful_hand_id": cmd.control_skillful_hand_id,
            "multfingercw": cmd.multfingercw,
            "fingerpara1": list(cmd.fingerpara1),
            "fingerpara2": list(cmd.fingerpara2),
            "timestamp_ns": cmd.timestamp_ns,
        }

    def send_motor_command(
        self,
        motor_ids: list[int],
        targets: list[float],
        control_mode: int = 1,
        timeout_sec: float = 2.0,
    ) -> None:
        if len(motor_ids) != len(targets):
            raise ValueError("motor_ids and targets must have the same length")
        if not motor_ids:
            raise ValueError("motor_ids must not be empty")
        assert self._stub is not None

        cmd = pb2.MotorCommand(
            control_mode=control_mode,
            motor_ids=motor_ids,
            targets=targets,
        )
        resp = self._stub.SendMotorCommand(cmd, timeout=timeout_sec)
        if not resp.success:
            raise RuntimeError(f"SendMotorCommand failed: {resp.message}")

    def send_skillful_hand_command(
        self,
        hand_id: int,
        multfingercw: int,
        fingerpara1: list[float],
        fingerpara2: list[int] | None = None,
        timeout_sec: float = 2.0,
    ) -> None:
        assert self._stub is not None
        cmd = pb2.SkillfulHandCommand(
            control_skillful_hand_id=hand_id,
            multfingercw=multfingercw,
            fingerpara1=fingerpara1,
            fingerpara2=fingerpara2 or [],
        )
        resp = self._stub.SendSkillfulHandCommand(cmd, timeout=timeout_sec)
        if not resp.success:
            raise RuntimeError(f"SendSkillfulHandCommand failed: {resp.message}")

    def emergency_stop(self, trigger: bool = True, timeout_sec: float = 2.0) -> None:
        assert self._stub is not None
        req = pb2.EmergencyStopRequest(trigger=trigger)
        resp = self._stub.EmergencyStop(req, timeout=timeout_sec)
        if not resp.success:
            raise RuntimeError(f"EmergencyStop failed: {resp.message}")

    def disconnect(self) -> None:
        self._running = False
        self._connected = False
        for thread in self._stream_threads:
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        if self._channel is not None:
            self._channel.close()
            self._channel = None
        self._stub = None
        self._stream_threads = (None, None, None, None)
