"""Pure-Python LeRobot server for K1 GR00T whole-body control."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import threading
import time
from typing import Any

import numpy as np

from .k1_wbc_constants import (
    DECODER_INPUT_DIM,
    ENCODED_TOKEN_DIM,
    ENCODER_INPUT_DIM,
    K1_JOINT_NAMES,
    POLICY_OUTPUT_DIM,
    POLICY_RATE_HZ,
    SMPL_REFERENCE_DIM,
)
from .k1_wbc_inference import create_runner
from .k1_wbc_policy import (
    ProprioceptionHistory,
    SMPLReference,
    build_decoder_input,
    build_smpl_encoder_input,
    build_smpl_tokenizer_from_reference,
    decode_smpl_reference,
    decode_policy_action,
)
from .k1_wbc_safety import ArbiterState, CommandData, CommandValidator
from .k1_wbc_ros_types import (
    JOINT_IMPEDANCE_COMMAND_DEFINITION,
    JOINT_IMPEDANCE_COMMAND_TYPE,
    SET_BOOL_REQUEST_DEFINITION,
    SET_BOOL_RESPONSE_DEFINITION,
    SET_BOOL_TYPE,
    TRIGGER_REQUEST_DEFINITION,
    TRIGGER_RESPONSE_DEFINITION,
    TRIGGER_TYPE,
)


LOGGER = logging.getLogger(__name__)

FLOAT32_MULTI_ARRAY_TYPE = "std_msgs/msg/Float32MultiArray"
FLOAT64_MULTI_ARRAY_TYPE = "std_msgs/msg/Float64MultiArray"
IMU_TYPE = "sensor_msgs/msg/Imu"
JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
STRING_TYPE = "std_msgs/msg/String"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration shared by decoder and safety workers."""

    domain_id: int
    router_ip: str
    router_port: int
    model_dir: Path
    model_step: int
    backend: str
    precision: str
    input_source: str
    engine_cache_dir: Path
    actuation_enabled: bool
    policy_rate_hz: float
    control_rate_hz: float
    token_timeout_s: float
    joint_state_timeout_s: float
    imu_timeout_s: float
    source_timestamp_timeout_s: float
    action_clip: float
    ramp_seconds: float
    max_tilt_rad: float
    readiness_samples: int
    action_topic: str
    smpl_reference_topic: str
    joint_states_topic: str
    imu_topic: str
    command_topic: str
    selected_command_topic: str
    status_topic: str
    applied_action_topic: str
    enable_service: str
    reset_fault_service: str

    @property
    def decoder_model(self) -> Path:
        return self.model_dir / f"model_step_{self.model_step}_decoder.onnx"

    @property
    def encoder_model(self) -> Path:
        return self.model_dir / f"model_step_{self.model_step}_encoder.onnx"

    def validate(self) -> None:
        if not 0 <= self.domain_id <= 232:
            raise ValueError("domain_id must be in [0, 232]")
        if not self.router_ip:
            raise ValueError("router_ip cannot be empty")
        if not 0 < self.router_port <= 65535:
            raise ValueError("router_port must be in [1, 65535]")
        if not self.decoder_model.is_file():
            raise FileNotFoundError(
                f"decoder model does not exist: {self.decoder_model}"
            )
        if self.input_source not in ("smpl", "vla"):
            raise ValueError("input_source must be smpl or vla")
        if self.input_source == "smpl" and not self.encoder_model.is_file():
            raise FileNotFoundError(
                f"SMPL encoder model does not exist: {self.encoder_model}"
            )
        selected_source_topic = (
            self.smpl_reference_topic
            if self.input_source == "smpl"
            else self.action_topic
        )
        if not selected_source_topic:
            raise ValueError("selected input source topic cannot be empty")
        if not self.joint_states_topic or not self.imu_topic:
            raise ValueError("joint-state and IMU topics cannot be empty")
        if not self.command_topic:
            raise ValueError("command_topic cannot be empty")
        if self.policy_rate_hz <= 0.0 or self.control_rate_hz <= 0.0:
            raise ValueError("control rates must be positive")
        if min(
            self.token_timeout_s,
            self.joint_state_timeout_s,
            self.imu_timeout_s,
            self.source_timestamp_timeout_s,
        ) <= 0.0:
            raise ValueError("input timeouts must be positive")
        if self.action_clip <= 0.0:
            raise ValueError("action_clip must be positive")
        if self.ramp_seconds < 0.0:
            raise ValueError("ramp_seconds must be non-negative")
        if not 0.0 < self.max_tilt_rad < math.pi:
            raise ValueError("max_tilt_rad must be in (0, pi)")
        if self.readiness_samples < 1:
            raise ValueError("readiness_samples must be at least one")


@dataclass(frozen=True)
class DecodedCandidate:
    """Atomic decoder output transferred to the safety process."""

    sequence: int
    produced_monotonic: float
    motion_token: tuple[float, ...]
    command: CommandData
    inference_ms: float


class LatestDecoderInputs:
    """Thread-safe latest-value store used by the decoder worker."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.joint_position: np.ndarray | None = None
        self.joint_velocity: np.ndarray | None = None
        self.base_quaternion_wxyz: np.ndarray | None = None
        self.base_angular_velocity: np.ndarray | None = None
        self.motion_token: np.ndarray | None = None
        self.smpl_reference: SMPLReference | None = None
        self.joint_time: float | None = None
        self.imu_time: float | None = None
        self.token_time: float | None = None
        self.token_sequence = 0
        self.reference_time: float | None = None
        self.reference_sequence = 0

    def update_token(self, message: Any) -> None:
        values = np.asarray(message.data, dtype=np.float32)
        if values.shape != (ENCODED_TOKEN_DIM,) or not np.all(
            np.isfinite(values)
        ):
            return
        with self.lock:
            self.motion_token = values.copy()
            self.token_time = time.monotonic()
            self.token_sequence += 1

    def update_smpl_reference(self, message: Any) -> None:
        try:
            reference = decode_smpl_reference(
                np.asarray(message.data, dtype=np.float64)
            )
        except (TypeError, ValueError):
            return
        with self.lock:
            if (
                self.smpl_reference is not None
                and reference.source_timestamp_s
                <= self.smpl_reference.source_timestamp_s
            ):
                return
            self.smpl_reference = reference
            self.reference_time = time.monotonic()
            self.reference_sequence += 1

    def update_joint_state(self, message: Any) -> None:
        if (
            len(message.name) != len(set(message.name))
            or len(message.position) != len(message.name)
            or len(message.velocity) != len(message.name)
        ):
            return
        index_by_name = {
            name: index for index, name in enumerate(message.name)
        }
        if any(name not in index_by_name for name in K1_JOINT_NAMES):
            return
        position = np.asarray(
            [
                message.position[index_by_name[name]]
                for name in K1_JOINT_NAMES
            ],
            dtype=np.float32,
        )
        velocity = np.asarray(
            [
                message.velocity[index_by_name[name]]
                for name in K1_JOINT_NAMES
            ],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(position)) or not np.all(
            np.isfinite(velocity)
        ):
            return
        with self.lock:
            self.joint_position = position
            self.joint_velocity = velocity
            self.joint_time = time.monotonic()

    def update_imu(self, message: Any) -> None:
        quaternion = np.asarray(
            [
                message.orientation.w,
                message.orientation.x,
                message.orientation.y,
                message.orientation.z,
            ],
            dtype=np.float32,
        )
        angular_velocity = np.asarray(
            [
                message.angular_velocity.x,
                message.angular_velocity.y,
                message.angular_velocity.z,
            ],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(quaternion))
        if (
            not np.all(np.isfinite(quaternion))
            or not np.all(np.isfinite(angular_velocity))
            or abs(norm - 1.0) > 0.05
        ):
            return
        with self.lock:
            self.base_quaternion_wxyz = quaternion / norm
            self.base_angular_velocity = angular_velocity
            self.imu_time = time.monotonic()

    def snapshot(self) -> tuple[Any, ...]:
        with self.lock:
            return (
                None
                if self.joint_position is None
                else self.joint_position.copy(),
                None
                if self.joint_velocity is None
                else self.joint_velocity.copy(),
                None
                if self.base_quaternion_wxyz is None
                else self.base_quaternion_wxyz.copy(),
                None
                if self.base_angular_velocity is None
                else self.base_angular_velocity.copy(),
                None
                if self.motion_token is None
                else self.motion_token.copy(),
                self.joint_time,
                self.imu_time,
                self.token_time,
                self.token_sequence,
                self.smpl_reference,
                self.reference_time,
                self.reference_sequence,
            )


class SafetyStateMachine:
    """Pure safety state machine independent of ROS and Zenoh."""

    def __init__(
        self,
        config: ServerConfig,
        validator: CommandValidator | None = None,
    ) -> None:
        self.config = config
        self.validator = validator or CommandValidator()
        self.lock = threading.RLock()
        self.state = ArbiterState.DISARMED
        self.fault_latched = False
        self.reason = "startup"
        self.latest_candidate: DecodedCandidate | None = None
        self.latest_joint_positions: tuple[float, ...] | None = None
        self.latest_joint_velocities: tuple[float, ...] | None = None
        self.latest_tilt_rad: float | None = None
        self.last_candidate_time: float | None = None
        self.last_joint_time: float | None = None
        self.last_imu_time: float | None = None
        self.valid_candidate_samples = 0
        self.last_applied_sequence = -1
        self.decoder_alive = True
        self.inference_ready = False

    def accept_candidate(self, candidate: DecodedCandidate) -> None:
        with self.lock:
            error = self.validator.validate_shape_and_values(
                candidate.command
            )
            if (
                len(candidate.motion_token) != ENCODED_TOKEN_DIM
                or not all(
                    math.isfinite(value)
                    for value in candidate.motion_token
                )
            ):
                error = "motion token must contain 64 finite values"
            if error is not None:
                self._reject_candidate(error)
                return
            if (
                self.latest_candidate is not None
                and candidate.sequence <= self.latest_candidate.sequence
            ):
                return
            self.latest_candidate = candidate
            self.last_candidate_time = time.monotonic()
            self.valid_candidate_samples = min(
                self.valid_candidate_samples + 1,
                self.config.readiness_samples,
            )

    def update_joint_state(self, message: Any) -> None:
        with self.lock:
            if (
                len(message.name) != len(set(message.name))
                or len(message.position) != len(message.name)
                or len(message.velocity) != len(message.name)
            ):
                self._input_error("joint state", "invalid array lengths")
                return
            index_by_name = {
                name: index for index, name in enumerate(message.name)
            }
            missing = [
                name
                for name in K1_JOINT_NAMES
                if name not in index_by_name
            ]
            if missing:
                self._input_error(
                    "joint state",
                    "missing K1 joints: " + ", ".join(missing),
                )
                return
            positions = tuple(
                float(message.position[index_by_name[name]])
                for name in K1_JOINT_NAMES
            )
            velocities = tuple(
                float(message.velocity[index_by_name[name]])
                for name in K1_JOINT_NAMES
            )
            if not all(
                math.isfinite(value)
                for value in (*positions, *velocities)
            ):
                self._input_error(
                    "joint state",
                    "non-finite position or velocity",
                )
                return
            self.latest_joint_positions = positions
            self.latest_joint_velocities = velocities
            self.last_joint_time = time.monotonic()

    def update_imu(self, message: Any) -> None:
        with self.lock:
            quaternion = (
                float(message.orientation.x),
                float(message.orientation.y),
                float(message.orientation.z),
                float(message.orientation.w),
            )
            if not all(math.isfinite(value) for value in quaternion):
                self._input_error("IMU", "non-finite orientation")
                return
            norm = math.sqrt(sum(value * value for value in quaternion))
            if abs(norm - 1.0) > 0.05:
                self._input_error(
                    "IMU",
                    f"quaternion norm {norm:.4f} is invalid",
                )
                return
            x = quaternion[0] / norm
            y = quaternion[1] / norm
            body_z_dot_world_z = max(
                -1.0,
                min(1.0, 1.0 - 2.0 * (x * x + y * y)),
            )
            self.latest_tilt_rad = math.acos(body_z_dot_world_z)
            self.last_imu_time = time.monotonic()
            if self.latest_tilt_rad > self.config.max_tilt_rad:
                self._input_error(
                    "IMU",
                    f"tilt {self.latest_tilt_rad:.4f}rad exceeds "
                    f"{self.config.max_tilt_rad:.4f}rad",
                )

    def set_enabled(
        self,
        enabled: bool,
        *,
        publisher_count: int,
        owner_matches: bool,
    ) -> tuple[bool, str]:
        with self.lock:
            if not enabled:
                if self.state == ArbiterState.ACTIVE:
                    self._enter_safe_damping(
                        "operator requested inactive"
                    )
                    return True, "SAFE_DAMPING latched"
                if self.state == ArbiterState.SAFE_DAMPING:
                    return True, "already in SAFE_DAMPING"
                return True, "already DISARMED"

            error = self._arming_error(
                time.monotonic(),
                publisher_count,
                owner_matches,
            )
            if error is not None:
                return False, error
            self.state = ArbiterState.ACTIVE
            self.reason = "operator armed"
            return True, "ACTIVE"

    def reset_fault(self) -> tuple[bool, str]:
        with self.lock:
            if self.state == ArbiterState.ACTIVE:
                return False, "cannot reset while ACTIVE"
            self.fault_latched = False
            self.state = ArbiterState.DISARMED
            self.reason = (
                "fault reset; explicit enable=true is required"
            )
            return True, self.reason

    def mark_decoder_failed(self) -> None:
        with self.lock:
            self.decoder_alive = False
            if self.state == ArbiterState.ACTIVE:
                self._enter_safe_damping("decoder worker exited")
            elif self.state == ArbiterState.DISARMED:
                self.reason = "decoder worker exited"

    def mark_inference_ready(self) -> None:
        with self.lock:
            self.inference_ready = True

    def tick(
        self,
        now: float,
        *,
        publisher_count: int,
        owner_matches: bool,
    ) -> tuple[CommandData | None, tuple[float, ...] | None]:
        with self.lock:
            selected: CommandData | None = None
            applied: tuple[float, ...] | None = None

            if self.state == ArbiterState.ACTIVE:
                error = self._freshness_error(now)
                if error is None and (
                    publisher_count != 1 or not owner_matches
                ):
                    error = (
                        "final command publisher ownership changed: "
                        f"count={publisher_count}, "
                        f"owner_matches={owner_matches}"
                    )
                if (
                    error is None
                    and self.latest_candidate is not None
                    and self.latest_joint_positions is not None
                    and self.latest_joint_velocities is not None
                ):
                    error = self.validator.validate(
                        self.latest_candidate.command,
                        self.latest_joint_positions,
                        self.latest_joint_velocities,
                        arming=False,
                    )
                if error is not None:
                    self._enter_safe_damping(error)
                elif self.latest_candidate is not None:
                    selected = self.latest_candidate.command
                    if (
                        self.latest_candidate.sequence
                        != self.last_applied_sequence
                    ):
                        applied = self.latest_candidate.motion_token
                        self.last_applied_sequence = (
                            self.latest_candidate.sequence
                        )

            if self.state == ArbiterState.SAFE_DAMPING:
                if self.latest_joint_positions is not None:
                    selected = self.validator.make_safe_damping(
                        self.latest_joint_positions
                    )
                else:
                    self.reason = (
                        "SAFE_DAMPING waiting for a valid joint state"
                    )
            return selected, applied

    def status(
        self,
        now: float,
        *,
        publisher_count: int,
    ) -> dict[str, Any]:
        with self.lock:
            candidate = self.latest_candidate
            return {
                "state": self.state.value,
                "reason": self.reason,
                "fault_latched": self.fault_latched,
                "actuation_enabled": self.config.actuation_enabled,
                "model_step": self.config.model_step,
                "input_source": self.config.input_source,
                "valid_candidate_samples": self.valid_candidate_samples,
                "candidate_age_s": self._age(
                    now,
                    self.last_candidate_time,
                ),
                "joint_state_age_s": self._age(
                    now,
                    self.last_joint_time,
                ),
                "imu_age_s": self._age(now, self.last_imu_time),
                "tilt_rad": self.latest_tilt_rad,
                "final_publisher_count": publisher_count,
                "candidate_sequence": (
                    None if candidate is None else candidate.sequence
                ),
                "decoder_inference_ms": (
                    None if candidate is None else candidate.inference_ms
                ),
                "decoder_alive": self.decoder_alive,
                "inference_ready": self.inference_ready,
                "transport": "zenoh_ros2_sdk",
                "rclpy": False,
            }

    def _arming_error(
        self,
        now: float,
        publisher_count: int,
        owner_matches: bool,
    ) -> str | None:
        if not self.config.actuation_enabled:
            return "actuation is disabled"
        if not self.decoder_alive:
            return "decoder worker is unavailable"
        if not self.inference_ready:
            return "inference worker is not ready"
        if self.fault_latched:
            return (
                f"fault is latched; call "
                f"{self.config.reset_fault_service} first"
            )
        if self.valid_candidate_samples < self.config.readiness_samples:
            return (
                f"only {self.valid_candidate_samples}/"
                f"{self.config.readiness_samples} fresh candidates received"
            )
        error = self._freshness_error(now)
        if error is not None:
            return error
        if self.latest_candidate is None:
            return "no valid decoder candidate"
        if (
            self.latest_joint_positions is None
            or self.latest_joint_velocities is None
        ):
            return "no valid K1 joint state"
        error = self.validator.validate(
            self.latest_candidate.command,
            self.latest_joint_positions,
            self.latest_joint_velocities,
            arming=True,
        )
        if error is not None:
            return "arming validation failed: " + error
        if publisher_count != 1:
            return (
                f"final command topic has {publisher_count} publishers; "
                "the safety worker must be the only publisher"
            )
        if not owner_matches:
            return "final command publisher is not the K1 safety worker"
        return None

    def _freshness_error(self, now: float) -> str | None:
        checks = (
            (
                "candidate",
                self.last_candidate_time,
                self.config.token_timeout_s,
            ),
            (
                "joint state",
                self.last_joint_time,
                self.config.joint_state_timeout_s,
            ),
            ("IMU", self.last_imu_time, self.config.imu_timeout_s),
        )
        for name, timestamp, timeout in checks:
            if timestamp is None:
                return f"no {name} timestamp"
            age = now - timestamp
            if age > timeout:
                return f"{name} stale: {age:.3f}s > {timeout:.3f}s"
        if self.latest_tilt_rad is None:
            return "no valid IMU tilt"
        if self.latest_tilt_rad > self.config.max_tilt_rad:
            return (
                f"tilt {self.latest_tilt_rad:.4f}rad exceeds "
                f"{self.config.max_tilt_rad:.4f}rad"
            )
        return None

    def _reject_candidate(self, error: str) -> None:
        self.latest_candidate = None
        self.last_candidate_time = None
        self.valid_candidate_samples = 0
        if self.state == ArbiterState.ACTIVE:
            self._enter_safe_damping(
                f"invalid decoder candidate: {error}"
            )
        else:
            self.reason = f"candidate rejected: {error}"

    def _input_error(self, name: str, error: str) -> None:
        if self.state == ArbiterState.ACTIVE:
            self._enter_safe_damping(f"invalid {name}: {error}")
        else:
            self.reason = f"{name} rejected: {error}"

    def _enter_safe_damping(self, reason: str) -> None:
        self.state = ArbiterState.SAFE_DAMPING
        self.fault_latched = True
        self.reason = reason

    @staticmethod
    def _age(now: float, timestamp: float | None) -> float | None:
        return None if timestamp is None else now - timestamp


def _queue_latest(
    output_queue: mp.Queue,
    candidate: DecodedCandidate,
) -> None:
    try:
        output_queue.put_nowait(candidate)
        return
    except queue.Full:
        pass
    try:
        output_queue.get_nowait()
    except queue.Empty:
        pass
    output_queue.put_nowait(candidate)


def _decoder_worker(
    config: ServerConfig,
    candidate_queue: mp.Queue,
    inference_ready_event: mp.Event,
    stop_event: mp.Event,
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from zenoh_ros2_sdk import ROS2Subscriber
    from zenoh_ros2_sdk.qos import QosProfile, QosReliability

    inputs = LatestDecoderInputs()
    sensor_qos = QosProfile(
        reliability=QosReliability.BEST_EFFORT,
        history_depth=1,
    )
    if config.input_source == "smpl":
        source_subscriber = ROS2Subscriber(
            topic=config.smpl_reference_topic,
            msg_type=FLOAT64_MULTI_ARRAY_TYPE,
            callback=inputs.update_smpl_reference,
            node_name="k1_lerobot_decoder",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
        )
    else:
        source_subscriber = ROS2Subscriber(
            topic=config.action_topic,
            msg_type=FLOAT32_MULTI_ARRAY_TYPE,
            callback=inputs.update_token,
            node_name="k1_lerobot_decoder",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
        )
    subscribers = [
        source_subscriber,
        ROS2Subscriber(
            topic=config.joint_states_topic,
            msg_type=JOINT_STATE_TYPE,
            callback=inputs.update_joint_state,
            node_name="k1_lerobot_decoder",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
            qos=sensor_qos,
        ),
        ROS2Subscriber(
            topic=config.imu_topic,
            msg_type=IMU_TYPE,
            callback=inputs.update_imu,
            node_name="k1_lerobot_decoder",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
            qos=sensor_qos,
        ),
    ]
    try:
        encoder = None
        if config.input_source == "smpl":
            encoder = create_runner(
                config.backend,
                config.encoder_model,
                ENCODER_INPUT_DIM,
                ENCODED_TOKEN_DIM,
                engine_cache_dir=config.engine_cache_dir,
                precision=config.precision,
            )
        decoder = create_runner(
            config.backend,
            config.decoder_model,
            DECODER_INPUT_DIM,
            POLICY_OUTPUT_DIM,
            engine_cache_dir=config.engine_cache_dir,
            precision=config.precision,
        )
        inference_ready_event.set()
        history = ProprioceptionHistory()
        active = False
        active_steps = 0
        processed_input_sequence = -1
        candidate_sequence = 0
        ramp_steps = max(
            1,
            round(config.ramp_seconds * config.policy_rate_hz),
        )
        period = 1.0 / config.policy_rate_hz
        next_tick = time.monotonic()

        while not stop_event.is_set():
            now = time.monotonic()
            remaining = next_tick - now
            if remaining > 0.0:
                stop_event.wait(min(remaining, period))
                continue
            next_tick += period
            if now - next_tick > period:
                next_tick = now + period

            (
                joint_position,
                joint_velocity,
                base_quaternion,
                base_angular_velocity,
                motion_token,
                joint_time,
                imu_time,
                token_time,
                token_sequence,
                smpl_reference,
                reference_time,
                reference_sequence,
            ) = inputs.snapshot()
            state_ready = (
                joint_position is not None
                and joint_velocity is not None
                and base_quaternion is not None
                and base_angular_velocity is not None
                and joint_time is not None
                and imu_time is not None
                and now - joint_time <= config.joint_state_timeout_s
                and now - imu_time <= config.imu_timeout_s
            )
            if config.input_source == "smpl":
                source_age = (
                    None
                    if smpl_reference is None
                    else time.time()
                    - smpl_reference.source_timestamp_s
                )
                input_ready = (
                    smpl_reference is not None
                    and reference_time is not None
                    and now - reference_time <= config.token_timeout_s
                    and source_age is not None
                    and abs(source_age)
                    <= config.source_timestamp_timeout_s
                    and smpl_reference.stream_mode == 1
                    and smpl_reference.active
                    and not smpl_reference.planner
                    and smpl_reference.tracking_connected
                    and not smpl_reference.tracking_frozen
                    and smpl_reference.tracking_age_s
                    <= config.token_timeout_s
                )
                input_sequence = reference_sequence
            else:
                input_ready = (
                    motion_token is not None
                    and token_time is not None
                    and now - token_time <= config.token_timeout_s
                )
                input_sequence = token_sequence
            if not state_ready or not input_ready:
                if active:
                    history.reset()
                active = False
                active_steps = 0
                continue
            if not active:
                history.reset()
                active = True
                active_steps = 0

            proprioception = history.append(
                joint_position,
                joint_velocity,
                base_angular_velocity,
                base_quaternion,
            )
            if input_sequence == processed_input_sequence:
                continue

            start = time.perf_counter()
            if config.input_source == "smpl":
                assert encoder is not None
                tokenizer = build_smpl_tokenizer_from_reference(
                    smpl_reference,
                    base_quaternion,
                )
                motion_token = encoder.run(
                    build_smpl_encoder_input(tokenizer)
                )
            action_isaac = decoder.run(
                build_decoder_input(motion_token, proprioception)
            )
            active_steps += 1
            result = decode_policy_action(
                motion_token,
                action_isaac,
                action_clip=config.action_clip,
                ramp=active_steps / ramp_steps,
            )
            history.set_last_action(result.action_isaac)
            inference_ms = (time.perf_counter() - start) * 1000.0
            candidate_sequence += 1
            candidate = DecodedCandidate(
                sequence=candidate_sequence,
                produced_monotonic=time.monotonic(),
                motion_token=tuple(
                    float(value) for value in result.motion_token
                ),
                command=CommandData.from_sequences(
                    result.target_position_k1,
                    np.zeros(POLICY_OUTPUT_DIM, dtype=np.float32),
                    result.kp_k1,
                    result.kd_k1,
                ),
                inference_ms=inference_ms,
            )
            _queue_latest(candidate_queue, candidate)
            processed_input_sequence = input_sequence
    finally:
        for subscriber in subscribers:
            subscriber.close()


def _mangle_ros_name(name: str) -> str:
    return name.replace("/", "%")


def _publisher_ownership(
    publisher: Any,
    *,
    domain_id: int,
    topic: str,
    expected_node_name: str,
) -> tuple[int, bool]:
    selector = (
        f"@ros2_lv/{domain_id}/**/MP/**/"
        f"{_mangle_ros_name(topic)}/**"
    )
    count = 0
    owner_matches = False
    try:
        replies = publisher.session_mgr.liveliness.get(
            selector,
            timeout=0.20,
        )
        for reply in replies:
            sample = reply.ok
            if sample is None:
                continue
            parts = str(sample.key_expr).split("/")
            if len(parts) < 10 or parts[5] != "MP":
                continue
            count += 1
            if parts[8].replace("%", "/") == expected_node_name:
                owner_matches = True
    except Exception:
        LOGGER.exception("Failed to inspect final command ownership")
    return count, owner_matches


def _safety_worker(
    config: ServerConfig,
    candidate_queue: mp.Queue,
    inference_ready_event: mp.Event,
    decoder_failed_event: mp.Event,
    stop_event: mp.Event,
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from zenoh_ros2_sdk import (
        ROS2Publisher,
        ROS2ServiceServer,
        ROS2Subscriber,
        get_message_class,
        load_message_type,
    )
    from zenoh_ros2_sdk.qos import QosProfile, QosReliability

    for message_type in (
        "builtin_interfaces/msg/Time",
        "std_msgs/msg/Header",
        "std_msgs/msg/MultiArrayLayout",
        FLOAT32_MULTI_ARRAY_TYPE,
        IMU_TYPE,
        JOINT_STATE_TYPE,
        STRING_TYPE,
    ):
        if not load_message_type(message_type):
            raise RuntimeError(
                f"failed to load ROS message type {message_type}"
            )
    Header = get_message_class("std_msgs/msg/Header")
    Time = get_message_class("builtin_interfaces/msg/Time")
    MultiArrayLayout = get_message_class(
        "std_msgs/msg/MultiArrayLayout"
    )
    if any(
        item is None
        for item in (
            Header,
            Time,
            MultiArrayLayout,
        )
    ):
        raise RuntimeError("failed to resolve required ROS message classes")

    machine = SafetyStateMachine(config)
    sensor_qos = QosProfile(
        reliability=QosReliability.BEST_EFFORT,
        history_depth=1,
    )
    subscribers = [
        ROS2Subscriber(
            topic=config.joint_states_topic,
            msg_type=JOINT_STATE_TYPE,
            callback=machine.update_joint_state,
            node_name="k1_lerobot_safety",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
            qos=sensor_qos,
        ),
        ROS2Subscriber(
            topic=config.imu_topic,
            msg_type=IMU_TYPE,
            callback=machine.update_imu,
            node_name="k1_lerobot_safety",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
            qos=sensor_qos,
        ),
    ]
    selected_publisher = ROS2Publisher(
        topic=config.selected_command_topic,
        msg_type=JOINT_IMPEDANCE_COMMAND_TYPE,
        msg_definition=JOINT_IMPEDANCE_COMMAND_DEFINITION,
        node_name="k1_lerobot_safety",
        domain_id=config.domain_id,
        router_ip=config.router_ip,
        router_port=config.router_port,
    )
    final_publisher = None
    if config.actuation_enabled:
        final_publisher = ROS2Publisher(
            topic=config.command_topic,
            msg_type=JOINT_IMPEDANCE_COMMAND_TYPE,
            msg_definition=JOINT_IMPEDANCE_COMMAND_DEFINITION,
            node_name="k1_lerobot_safety",
            domain_id=config.domain_id,
            router_ip=config.router_ip,
            router_port=config.router_port,
        )
    status_publisher = ROS2Publisher(
        topic=config.status_topic,
        msg_type=STRING_TYPE,
        node_name="k1_lerobot_safety",
        domain_id=config.domain_id,
        router_ip=config.router_ip,
        router_port=config.router_port,
    )
    applied_publisher = ROS2Publisher(
        topic=config.applied_action_topic,
        msg_type=FLOAT32_MULTI_ARRAY_TYPE,
        node_name="k1_lerobot_safety",
        domain_id=config.domain_id,
        router_ip=config.router_ip,
        router_port=config.router_port,
    )

    ownership_lock = threading.Lock()
    ownership = (0, False)

    def update_ownership() -> tuple[int, bool]:
        nonlocal ownership
        if final_publisher is None:
            ownership = (0, False)
        else:
            ownership = _publisher_ownership(
                final_publisher,
                domain_id=config.domain_id,
                topic=config.command_topic,
                expected_node_name="k1_lerobot_safety",
            )
        return ownership

    def enable_callback(request: Any) -> Any:
        with ownership_lock:
            publisher_count, owner_matches = update_ownership()
        success, message = machine.set_enabled(
            bool(request.data),
            publisher_count=publisher_count,
            owner_matches=owner_matches,
        )
        return SetBoolResponse(success=success, message=message)

    def reset_callback(_request: Any) -> Any:
        success, message = machine.reset_fault()
        return TriggerResponse(success=success, message=message)

    enable_server = ROS2ServiceServer(
        service_name=config.enable_service,
        srv_type=SET_BOOL_TYPE,
        callback=enable_callback,
        request_definition=SET_BOOL_REQUEST_DEFINITION,
        response_definition=SET_BOOL_RESPONSE_DEFINITION,
        node_name="k1_lerobot_safety",
        domain_id=config.domain_id,
        router_ip=config.router_ip,
        router_port=config.router_port,
    )
    reset_server = ROS2ServiceServer(
        service_name=config.reset_fault_service,
        srv_type=TRIGGER_TYPE,
        callback=reset_callback,
        request_definition=TRIGGER_REQUEST_DEFINITION,
        response_definition=TRIGGER_RESPONSE_DEFINITION,
        node_name="k1_lerobot_safety",
        domain_id=config.domain_id,
        router_ip=config.router_ip,
        router_port=config.router_port,
    )
    SetBoolResponse = enable_server.response_msg_class
    TriggerResponse = reset_server.response_msg_class

    def publish_command(
        publisher: Any,
        command: CommandData,
    ) -> None:
        now = time.time()
        sec = int(now)
        header = Header(
            stamp=Time(
                sec=sec,
                nanosec=int((now - sec) * 1_000_000_000),
            ),
            frame_id="lerobot",
        )
        publisher.publish(
            header=header,
            positions=np.asarray(command.positions, dtype=np.float64),
            feedforward=np.asarray(
                command.feedforward,
                dtype=np.float64,
            ),
            kp=np.asarray(command.kp, dtype=np.float64),
            kd=np.asarray(command.kd, dtype=np.float64),
        )

    try:
        period = 1.0 / config.control_rate_hz
        next_tick = time.monotonic()
        next_status = next_tick
        next_ownership = next_tick
        decoder_failure_seen = False
        inference_ready_seen = False
        while not stop_event.is_set():
            now = time.monotonic()
            remaining = next_tick - now
            if remaining > 0.0:
                stop_event.wait(min(remaining, period))
                continue
            next_tick += period
            if now - next_tick > period:
                next_tick = now + period

            while True:
                try:
                    machine.accept_candidate(
                        candidate_queue.get_nowait()
                    )
                except queue.Empty:
                    break
            if decoder_failed_event.is_set() and not decoder_failure_seen:
                machine.mark_decoder_failed()
                decoder_failure_seen = True
            if (
                inference_ready_event.is_set()
                and not inference_ready_seen
            ):
                machine.mark_inference_ready()
                inference_ready_seen = True

            if now >= next_ownership:
                with ownership_lock:
                    update_ownership()
                next_ownership = now + 0.5
            publisher_count, owner_matches = ownership
            selected, applied = machine.tick(
                now,
                publisher_count=publisher_count,
                owner_matches=owner_matches,
            )
            if selected is not None:
                publish_command(selected_publisher, selected)
                if final_publisher is not None:
                    publish_command(final_publisher, selected)
            if applied is not None:
                applied_publisher.publish(
                    layout=MultiArrayLayout(dim=[], data_offset=0),
                    data=np.asarray(applied, dtype=np.float32),
                )
            if now >= next_status:
                status_publisher.publish(
                    data=json.dumps(
                        machine.status(
                            now,
                            publisher_count=publisher_count,
                        ),
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                )
                next_status = now + 0.1
    finally:
        reset_server.close()
        enable_server.close()
        applied_publisher.close()
        status_publisher.close()
        if final_publisher is not None:
            final_publisher.close()
        selected_publisher.close()
        for subscriber in subscribers:
            subscriber.close()


def _supervise(config: ServerConfig) -> int:
    context = mp.get_context("spawn")
    candidate_queue = context.Queue(maxsize=1)
    inference_ready_event = context.Event()
    decoder_failed_event = context.Event()
    stop_event = context.Event()
    decoder = context.Process(
        name="k1-wbc-decoder",
        target=_decoder_worker,
        args=(
            config,
            candidate_queue,
            inference_ready_event,
            stop_event,
        ),
    )
    safety = context.Process(
        name="k1-wbc-safety",
        target=_safety_worker,
        args=(
            config,
            candidate_queue,
            inference_ready_event,
            decoder_failed_event,
            stop_event,
        ),
    )

    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    decoder.start()
    safety.start()
    LOGGER.info(
        "K1 LeRobot server started: decoder_pid=%s safety_pid=%s",
        decoder.pid,
        safety.pid,
    )
    decoder_failure_reported = False
    try:
        while not stop_requested:
            time.sleep(0.25)
            if not safety.is_alive():
                LOGGER.critical(
                    "Safety worker exited with code %s",
                    safety.exitcode,
                )
                stop_event.set()
                break
            if not decoder.is_alive() and not decoder_failure_reported:
                decoder_failed_event.set()
                LOGGER.error(
                    "Decoder worker exited with code %s; "
                    "safety worker remains alive and will latch damping",
                    decoder.exitcode,
                )
                decoder_failure_reported = True
    finally:
        stop_event.set()
        decoder.join(timeout=3.0)
        safety.join(timeout=3.0)
        for process in (decoder, safety):
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        candidate_queue.cancel_join_thread()
        candidate_queue.close()
    if safety.exitcode not in (0, None):
        return int(safety.exitcode)
    if decoder.exitcode not in (0, None):
        return int(decoder.exitcode)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain-id",
        type=int,
        default=_env_int("ROS_DOMAIN_ID", 30),
    )
    parser.add_argument(
        "--router-ip",
        default=os.environ.get("K1_WBC_ROUTER_IP", "127.0.0.1"),
    )
    parser.add_argument(
        "--router-port",
        type=int,
        default=_env_int("K1_WBC_ROUTER_PORT", 7447),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "K1_WBC_MODEL_DIR",
                "/opt/ai-sapiens-groot-wbc/models",
            )
        ),
    )
    parser.add_argument(
        "--model-step",
        type=int,
        default=_env_int("K1_WBC_MODEL_STEP", 110000),
    )
    parser.add_argument(
        "--backend",
        choices=("tensorrt", "onnxruntime"),
        default=os.environ.get("K1_WBC_BACKEND", "tensorrt"),
    )
    parser.add_argument(
        "--input-source",
        choices=("smpl", "vla"),
        default=os.environ.get("K1_WBC_INPUT_SOURCE", "smpl"),
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default=os.environ.get("K1_WBC_PRECISION", "fp32"),
    )
    parser.add_argument(
        "--engine-cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "K1_WBC_ENGINE_CACHE_DIR",
                "/var/cache/k1_wbc",
            )
        ),
    )
    parser.add_argument(
        "--actuation-enabled",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("K1_WBC_ACTUATION_ENABLED", False),
    )
    parser.add_argument(
        "--action-topic",
        default=os.environ.get(
            "K1_LEROBOT_ACTION_TOPIC",
            "/lerobot/k1/action",
        ),
    )
    parser.add_argument(
        "--smpl-reference-topic",
        default=os.environ.get(
            "K1_WBC_SMPL_REFERENCE_TOPIC",
            "/lerobot/k1/smpl_reference",
        ),
    )
    parser.add_argument(
        "--joint-states-topic",
        default=os.environ.get(
            "K1_WBC_JOINT_STATES_TOPIC",
            "/joint_states",
        ),
    )
    parser.add_argument(
        "--imu-topic",
        default=os.environ.get(
            "K1_WBC_IMU_TOPIC",
            "/imu_sensor_broadcaster/imu",
        ),
    )
    parser.add_argument(
        "--command-topic",
        default=os.environ.get(
            "K1_WBC_COMMAND_TOPIC",
            "/joint_group_impedance_controller/commands",
        ),
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> ServerConfig:
    config = ServerConfig(
        domain_id=args.domain_id,
        router_ip=args.router_ip,
        router_port=args.router_port,
        model_dir=args.model_dir.expanduser().resolve(),
        model_step=args.model_step,
        backend=args.backend,
        precision=args.precision,
        input_source=args.input_source,
        engine_cache_dir=args.engine_cache_dir.expanduser().resolve(),
        actuation_enabled=args.actuation_enabled,
        policy_rate_hz=_env_float("K1_WBC_POLICY_RATE_HZ", POLICY_RATE_HZ),
        control_rate_hz=_env_float("K1_WBC_CONTROL_RATE_HZ", 100.0),
        token_timeout_s=_env_float("K1_WBC_TOKEN_TIMEOUT_S", 0.12),
        joint_state_timeout_s=_env_float(
            "K1_WBC_JOINT_STATE_TIMEOUT_S",
            0.10,
        ),
        imu_timeout_s=_env_float("K1_WBC_IMU_TIMEOUT_S", 0.10),
        source_timestamp_timeout_s=_env_float(
            "K1_WBC_SOURCE_TIMESTAMP_TIMEOUT_S",
            0.25,
        ),
        action_clip=_env_float("K1_WBC_ACTION_CLIP", 20.0),
        ramp_seconds=_env_float("K1_WBC_RAMP_SECONDS", 1.5),
        max_tilt_rad=_env_float("K1_WBC_MAX_TILT_RAD", 0.80),
        readiness_samples=_env_int("K1_WBC_READINESS_SAMPLES", 5),
        action_topic=args.action_topic,
        smpl_reference_topic=args.smpl_reference_topic,
        joint_states_topic=args.joint_states_topic,
        imu_topic=args.imu_topic,
        command_topic=args.command_topic,
        selected_command_topic="/_k1_lerobot/selected_command",
        status_topic="/lerobot/k1/status",
        applied_action_topic="/lerobot/k1/applied_action",
        enable_service="/lerobot/k1/enable",
        reset_fault_service="/lerobot/k1/reset_fault",
    )
    config.validate()
    return config


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("K1_WBC_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(processName)s %(levelname)s %(message)s",
    )
    config = _config_from_args(_build_parser().parse_args())
    raise SystemExit(_supervise(config))


if __name__ == "__main__":
    main()
