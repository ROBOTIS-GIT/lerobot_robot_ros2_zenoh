"""ROS-free Zenoh runtime for A2 upper body plus K1 locomotion policy."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import threading
import time
from types import TracebackType
from typing import Any, Callable, Sequence

import numpy as np
from zenoh_ros2_sdk import (
    ROS2Publisher,
    ROS2Subscriber,
    ZenohSession,
    get_message_class,
    get_topic_info,
)

from .k1_decoupled_wbc_core import (
    A2JoystickVelocityMapper,
    DecoupledWBC,
    JointCommand,
    TorchScriptPolicy,
    UpperBodyRateLimiter,
    damping_command,
    load_config,
    projected_gravity_from_xyzw,
    reorder_named_values,
)

LOGGER = logging.getLogger("k1_decoupled_wbc")

JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
IMU_TYPE = "sensor_msgs/msg/Imu"
JOINT_TRAJECTORY_TYPE = "trajectory_msgs/msg/JointTrajectory"
FLOAT64_MULTI_ARRAY_TYPE = "std_msgs/msg/Float64MultiArray"
TWIST_TYPE = "geometry_msgs/msg/Twist"
STRING_TYPE = "std_msgs/msg/String"
JOINT_IMPEDANCE_TYPE = "ai_sapiens_interfaces/msg/JointImpedanceCommand"


def default_config_path() -> Path:
    return Path(__file__).with_name("config") / "k1_decoupled_wbc.yaml"


def joint_impedance_definition_path() -> Path:
    return Path(__file__).with_name("interfaces") / "JointImpedanceCommand.msg"


class K1DecoupledWBCZenohRuntime:
    """Run the 50 Hz WBC through rmw_zenoh-compatible endpoints only."""

    node_name = "k1_decoupled_wbc"

    def __init__(
        self,
        config: dict,
        *,
        model_path: str | Path,
        device: str,
        publish_commands: bool,
        router_ip: str,
        router_port: int,
        domain_id: int | None,
        policy: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = config
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = str(device)
        self.publish_commands = bool(publish_commands)
        self.router_ip = str(router_ip)
        self.router_port = int(router_port)
        self.domain_id = domain_id
        policy_config = config["policy"]
        joint_config = config["joints"]
        self.topics = config["topics"]
        self.timeouts = config["timeouts"]
        self.joint_names = tuple(joint_config["lower"] + joint_config["upper"])
        self.upper_names = tuple(joint_config["upper"])
        self.period_s = 1.0 / float(policy_config["rate_hz"])

        if policy is None:
            policy = TorchScriptPolicy(
                model_path,
                expected_sha256=str(policy_config["model_sha256"]),
                input_dim=int(policy_config["observation_dim"]),
                output_dim=int(policy_config["action_dim"]),
                device=device,
            )
        self.wbc = DecoupledWBC(config, policy)
        self.velocity_mapper = A2JoystickVelocityMapper(config["joystick"])
        self.upper_limiter = UpperBodyRateLimiter(
            float(joint_config["upper_rate_limit_rad_s"]),
            size=len(self.upper_names),
        )
        self.upper_lower = np.asarray(
            joint_config["upper_command_lower"], dtype=np.float32
        )
        self.upper_upper = np.asarray(
            joint_config["upper_command_upper"], dtype=np.float32
        )
        self.damping_kd = float(joint_config["damping_kd"])

        self._data_lock = threading.Lock()
        self.q: np.ndarray | None = None
        self.dq: np.ndarray | None = None
        self.base_ang_vel: np.ndarray | None = None
        self.projected_gravity: np.ndarray | None = None
        self.raw_upper_target: np.ndarray | None = None
        self.raw_joystick: np.ndarray | None = None
        self.received_at: dict[str, float] = {}
        self._last_warning_at: dict[str, float] = {}
        self._active = False
        self._last_state = ""
        self._duplicate_publisher = False
        self._connected = False
        self._stop_event = threading.Event()
        self._publisher_monitor: threading.Thread | None = None
        self._session: ZenohSession | None = None
        self._subscribers: list[ROS2Subscriber] = []
        self._publishers: list[ROS2Publisher] = []
        self.command_publisher: ROS2Publisher | None = None
        self.velocity_publisher: ROS2Publisher | None = None
        self.state_publisher: ROS2Publisher | None = None
        self._Header: type | None = None
        self._Time: type | None = None
        self._Vector3: type | None = None

    def _endpoint_kwargs(self) -> dict[str, Any]:
        return {
            "node_name": self.node_name,
            "domain_id": self.domain_id,
            "router_ip": self.router_ip,
            "router_port": self.router_port,
        }

    def connect(self) -> None:
        """Create ROS-compatible endpoints without importing or sourcing ROS."""
        if self._connected:
            return
        endpoint = self._endpoint_kwargs()
        try:
            self._session = ZenohSession.get_instance(self.router_ip, self.router_port)
            subscriber_specs = (
                {
                    "topic": self.topics["joint_states"],
                    "msg_type": JOINT_STATE_TYPE,
                    "callback": self._joint_state_callback,
                },
                {
                    "topic": self.topics["imu"],
                    "msg_type": IMU_TYPE,
                    "callback": self._imu_callback,
                },
                {
                    "topic": self.topics["upper_body_command"],
                    "msg_type": JOINT_TRAJECTORY_TYPE,
                    "callback": self._upper_body_callback,
                },
                {
                    "topic": self.topics["a2_joystick"],
                    "msg_type": FLOAT64_MULTI_ARRAY_TYPE,
                    "callback": self._joystick_callback,
                },
            )
            for spec in subscriber_specs:
                subscriber = ROS2Subscriber(**spec, **endpoint)
                self._subscribers.append(subscriber)
            self.velocity_publisher = ROS2Publisher(
                topic=self.topics["velocity_diagnostics"],
                msg_type=TWIST_TYPE,
                **endpoint,
            )
            self.state_publisher = ROS2Publisher(
                topic=self.topics["state_diagnostics"],
                msg_type=STRING_TYPE,
                **endpoint,
            )
            self._publishers = [self.velocity_publisher, self.state_publisher]

            if self.publish_commands:
                definition = joint_impedance_definition_path().read_text(
                    encoding="utf-8"
                )
                self.command_publisher = ROS2Publisher(
                    topic=self.topics["joint_command"],
                    msg_type=JOINT_IMPEDANCE_TYPE,
                    msg_definition=definition,
                    **endpoint,
                )
                expected_hash = self.config["zenoh"]["joint_impedance_type_hash"]
                if self.command_publisher.type_hash != expected_hash:
                    raise RuntimeError(
                        "JointImpedanceCommand type hash mismatch: "
                        f"expected {expected_hash}, got "
                        f"{self.command_publisher.type_hash}"
                    )
                self._publishers.append(self.command_publisher)

            self._Header = get_message_class("std_msgs/msg/Header")
            self._Time = get_message_class("builtin_interfaces/msg/Time")
            self._Vector3 = get_message_class("geometry_msgs/msg/Vector3")
            if not all((self._Header, self._Time, self._Vector3)):
                raise RuntimeError("failed to resolve standard nested message classes")
            self._connected = True
            if self.publish_commands:
                self._publisher_monitor = threading.Thread(
                    target=self._monitor_final_publishers,
                    name="k1-command-publisher-monitor",
                    daemon=True,
                )
                self._publisher_monitor.start()
        except Exception:
            self.close()
            raise

        mode = "LIVE" if self.publish_commands else "DRY-RUN"
        LOGGER.info(
            "K1 decoupled WBC ready (%s, %.1f Hz, device=%s); "
            "Zenoh router=tcp/%s:%d, domain=%s, model=%s",
            mode,
            1.0 / self.period_s,
            self.device,
            self.router_ip,
            self.router_port,
            self.domain_id if self.domain_id is not None else "ROS_DOMAIN_ID/default",
            self.model_path,
        )
        LOGGER.info(
            "No ROS installation, slow-start, or gain ramp is used; the 1.5 rad/s "
            "upper target rate limit is retained as part of the policy contract."
        )

    def _warn_throttled(self, key: str, message: str, period_s: float = 1.0) -> None:
        now = time.monotonic()
        if now - self._last_warning_at.get(key, -float("inf")) >= period_s:
            LOGGER.warning(message)
            self._last_warning_at[key] = now

    def _joint_state_callback(self, message: Any) -> None:
        try:
            q = reorder_named_values(message.name, message.position, self.joint_names)
            dq = reorder_named_values(message.name, message.velocity, self.joint_names)
            with self._data_lock:
                self.q = q
                self.dq = dq
                self.received_at["joint_state"] = time.monotonic()
        except (KeyError, ValueError) as error:
            self._warn_throttled("joint_state", f"Rejected joint state: {error}")

    def _imu_callback(self, message: Any) -> None:
        try:
            angular_velocity = np.asarray(
                [
                    message.angular_velocity.x,
                    message.angular_velocity.y,
                    message.angular_velocity.z,
                ],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(angular_velocity)):
                raise ValueError("angular velocity is non-finite")
            gravity = projected_gravity_from_xyzw(
                [
                    message.orientation.x,
                    message.orientation.y,
                    message.orientation.z,
                    message.orientation.w,
                ]
            )
            with self._data_lock:
                self.base_ang_vel = angular_velocity
                self.projected_gravity = gravity
                self.received_at["imu"] = time.monotonic()
        except ValueError as error:
            self._warn_throttled("imu", f"Rejected IMU sample: {error}")

    def _upper_body_callback(self, message: Any) -> None:
        if not message.points:
            self._warn_throttled("upper", "Rejected empty upper-body trajectory")
            return
        try:
            target = reorder_named_values(
                message.joint_names,
                message.points[-1].positions,
                self.upper_names,
            )
            with self._data_lock:
                self.raw_upper_target = target
                self.received_at["upper_body"] = time.monotonic()
        except (KeyError, ValueError) as error:
            self._warn_throttled("upper", f"Rejected upper-body command: {error}")

    def _joystick_callback(self, message: Any) -> None:
        try:
            self.velocity_mapper.map(message.data)
            joystick = np.asarray(message.data, dtype=np.float32)
            with self._data_lock:
                self.raw_joystick = joystick
                self.received_at["joystick"] = time.monotonic()
        except ValueError as error:
            self._warn_throttled("joystick", f"Rejected A2 joystick sample: {error}")

    def _snapshot(self) -> dict[str, Any]:
        with self._data_lock:
            return {
                "q": None if self.q is None else self.q.copy(),
                "dq": None if self.dq is None else self.dq.copy(),
                "base_ang_vel": (
                    None if self.base_ang_vel is None else self.base_ang_vel.copy()
                ),
                "projected_gravity": (
                    None
                    if self.projected_gravity is None
                    else self.projected_gravity.copy()
                ),
                "upper": (
                    None
                    if self.raw_upper_target is None
                    else self.raw_upper_target.copy()
                ),
                "joystick": (
                    None if self.raw_joystick is None else self.raw_joystick.copy()
                ),
                "received_at": self.received_at.copy(),
            }

    def _input_fault(self, now: float, received_at: dict[str, float]) -> str | None:
        required = {
            "joint_state": "joint_state_s",
            "imu": "imu_s",
            "upper_body": "upper_body_s",
            "joystick": "joystick_s",
        }
        for source, timeout_key in required.items():
            received = received_at.get(source)
            if received is None:
                return f"waiting_for_{source}"
            age = now - received
            timeout = float(self.timeouts[timeout_key])
            if age > timeout:
                self._warn_throttled(
                    f"stale_{source}",
                    f"{source} is stale: {age:.3f}s > {timeout:.3f}s",
                )
                return f"stale_{source}"
        if self.publish_commands and self._duplicate_publisher:
            return "duplicate_final_command_publisher"
        return None

    def _monitor_final_publishers(self) -> None:
        while not self._stop_event.wait(1.0):
            try:
                info = get_topic_info(
                    self.topics["joint_command"],
                    domain_id=self.domain_id,
                    router_ip=self.router_ip,
                    router_port=self.router_port,
                    timeout=0.1,
                    verbose=True,
                )
                others = (
                    []
                    if info is None
                    else [
                        publisher
                        for publisher in info.publishers
                        if publisher.node_name.lstrip("/") != self.node_name
                    ]
                )
                self._duplicate_publisher = bool(others)
                if others:
                    names = sorted({item.node_name for item in others})
                    self._warn_throttled(
                        "duplicate",
                        "Final command topic has other publisher(s): "
                        f"{names}. Stop every other policy/command bridge.",
                        period_s=5.0,
                    )
            except Exception as error:
                self._warn_throttled(
                    "publisher_monitor",
                    f"Could not inspect final command publishers: {error}",
                    period_s=5.0,
                )

    def _publish_state(self, state: str) -> None:
        if state == self._last_state:
            return
        self._last_state = state
        if self.state_publisher is not None:
            self.state_publisher.publish(data=state)
        LOGGER.info("WBC state: %s", state)

    def _publish_velocity(self, command: Sequence[float]) -> None:
        if self.velocity_publisher is None or self._Vector3 is None:
            return
        velocity = np.asarray(command, dtype=np.float64)
        self.velocity_publisher.publish(
            linear=self._Vector3(x=float(velocity[0]), y=float(velocity[1]), z=0.0),
            angular=self._Vector3(x=0.0, y=0.0, z=float(velocity[2])),
        )

    def _publish_command(self, command: JointCommand) -> None:
        if self.command_publisher is None or self._Header is None or self._Time is None:
            return
        now_ns = time.time_ns()
        header = self._Header(
            stamp=self._Time(
                sec=now_ns // 1_000_000_000,
                nanosec=now_ns % 1_000_000_000,
            ),
            frame_id="",
        )
        self.command_publisher.publish(
            header=header,
            positions=command.positions,
            feedforward=command.feedforward,
            kp=command.kp,
            kd=command.kd,
        )

    def _enter_damping(self, fault: str, q: np.ndarray | None) -> None:
        if self._active:
            self.wbc.reset()
            self.upper_limiter.reset(q[13:] if q is not None else None)
        self._active = False
        self._publish_state(f"DAMPING:{fault}")
        self._publish_velocity((0.0, 0.0, 0.0))
        if q is not None:
            self._publish_command(damping_command(q, self.damping_kd))

    def control_tick(self) -> None:
        now = time.monotonic()
        snapshot = self._snapshot()
        fault = self._input_fault(now, snapshot["received_at"])
        if fault is not None:
            self._enter_damping(fault, snapshot["q"])
            return

        q = snapshot["q"]
        dq = snapshot["dq"]
        base_ang_vel = snapshot["base_ang_vel"]
        projected_gravity = snapshot["projected_gravity"]
        raw_upper = snapshot["upper"]
        raw_joystick = snapshot["joystick"]
        assert all(
            item is not None
            for item in (
                q,
                dq,
                base_ang_vel,
                projected_gravity,
                raw_upper,
                raw_joystick,
            )
        )
        try:
            velocity_command = self.velocity_mapper.map(raw_joystick)
            bounded_upper = np.clip(raw_upper, self.upper_lower, self.upper_upper)
            if not self._active:
                self.upper_limiter.reset(q[13:])
                self.wbc.reset()
            upper_target = self.upper_limiter.update(bounded_upper, self.period_s)
            _, _, command = self.wbc.step(
                base_ang_vel=base_ang_vel,
                projected_gravity=projected_gravity,
                velocity_command=velocity_command,
                upper_body_target=upper_target,
                joint_position=q,
                joint_velocity=dq,
            )
            if self.wbc.last_saturation_message is not None:
                self._warn_throttled(
                    "policy_saturation",
                    self.wbc.last_saturation_message,
                    period_s=1.0,
                )
        except (RuntimeError, ValueError) as error:
            self._warn_throttled("policy", f"Policy fault: {error}")
            self._enter_damping(f"policy_error:{type(error).__name__}", q)
            return

        self._active = True
        mode = "ACTIVE" if self.publish_commands else "DRY_RUN_ACTIVE"
        self._publish_state(mode)
        self._publish_velocity(velocity_command)
        self._publish_command(command)

    def run(self) -> None:
        self.connect()
        next_tick = time.monotonic()
        try:
            while not self._stop_event.is_set():
                self.control_tick()
                next_tick += self.period_s
                delay = next_tick - time.monotonic()
                if delay > 0.0:
                    self._stop_event.wait(delay)
                else:
                    self._warn_throttled(
                        "overrun",
                        f"WBC loop overrun by {-delay * 1000.0:.2f} ms",
                    )
                    next_tick = time.monotonic()
        finally:
            self.close()

    def close(self) -> None:
        self._stop_event.set()
        if self._publisher_monitor is not None:
            self._publisher_monitor.join(timeout=1.0)
            self._publisher_monitor = None
        for endpoint in reversed(self._publishers + self._subscribers):
            try:
                endpoint.close()
            except Exception as error:
                LOGGER.warning("Error closing Zenoh endpoint: %s", error)
        self._publishers.clear()
        self._subscribers.clear()
        self.command_publisher = None
        self.velocity_publisher = None
        self.state_publisher = None
        self._connected = False
        if self._session is not None:
            try:
                self._session.close()
            except Exception as error:
                LOGGER.warning("Error closing Zenoh session: %s", error)
            self._session = None

    def __enter__(self) -> "K1DecoupledWBCZenohRuntime":
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(default_config_path()))
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch inference device (default: cuda)",
    )
    parser.add_argument("--router-ip", default=None)
    parser.add_argument("--router-port", type=int, default=None)
    parser.add_argument("--domain-id", type=int, default=None)
    parser.add_argument(
        "--publish-commands",
        action="store_true",
        help="Publish live JointImpedanceCommand messages (default is dry-run).",
    )
    return parser.parse_args(list(argv))


def _resolve_model_path(option: str | None, config: dict) -> Path:
    """Resolve the external policy artifact without machine-specific defaults."""
    configured = config["policy"].get("model_path")
    candidate = option or os.environ.get("K1_WBC_MODEL") or configured
    if not candidate:
        raise ValueError(
            "K1 policy model is not configured; pass --model or set K1_WBC_MODEL"
        )
    return Path(candidate).expanduser().resolve()


def main(args: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    options = _parse_args(sys.argv[1:] if args is None else args)
    config = load_config(options.config)
    zenoh_config = config.get("zenoh", {})
    try:
        model_path = _resolve_model_path(options.model, config)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    router_ip = options.router_ip or zenoh_config.get("router_ip", "127.0.0.1")
    router_port = options.router_port or int(zenoh_config.get("router_port", 7447))
    domain_id = (
        options.domain_id
        if options.domain_id is not None
        else zenoh_config.get("domain_id")
    )
    runtime = K1DecoupledWBCZenohRuntime(
        config,
        model_path=model_path,
        device=options.device,
        publish_commands=options.publish_commands,
        router_ip=router_ip,
        router_port=router_port,
        domain_id=domain_id,
    )
    try:
        runtime.run()
    except KeyboardInterrupt:
        LOGGER.info("Interrupted")


if __name__ == "__main__":
    main()
