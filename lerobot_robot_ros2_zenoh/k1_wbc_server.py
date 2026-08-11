"""Pure-Python LeRobot server for K1 GR00T whole-body control."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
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
    YawHeadingAlignment,
    build_decoder_input,
    build_smpl_encoder_input,
    build_smpl_tokenizer_from_reference,
    decode_smpl_reference,
    decode_policy_action,
    quaternion_yaw_wxyz,
    resolve_smpl_encoder_index,
)
from .k1_wbc_safety import (
    ArbiterState,
    CommandData,
    CommandValidator,
    K1_EFFORT_LIMIT,
    K1_POSITION_LOWER,
    K1_POSITION_UPPER,
    K1_VELOCITY_LIMIT,
)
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
    limits_log_only: bool
    position_limit_mode: str
    enforce_estimated_effort: bool
    enforce_transition_rate_limits: bool
    policy_rate_hz: float
    control_rate_hz: float
    token_timeout_s: float
    joint_state_timeout_s: float
    imu_timeout_s: float
    source_timestamp_timeout_s: float
    action_clip: float
    ramp_seconds: float
    transition_seconds: float
    velocity_limit_scale: float
    acceleration_limit_scale: float
    arming_handshake_timeout_s: float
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
        if self.position_limit_mode not in ("reject", "clamp"):
            raise ValueError("position_limit_mode must be reject or clamp")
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
        if (
            min(
                self.token_timeout_s,
                self.joint_state_timeout_s,
                self.imu_timeout_s,
                self.source_timestamp_timeout_s,
            )
            <= 0.0
        ):
            raise ValueError("input timeouts must be positive")
        if self.action_clip <= 0.0:
            raise ValueError("action_clip must be positive")
        if self.ramp_seconds < 0.0:
            raise ValueError("ramp_seconds must be non-negative")
        if self.transition_seconds <= 0.0:
            raise ValueError("transition_seconds must be positive")
        if not 0.0 < self.velocity_limit_scale <= 1.0:
            raise ValueError("velocity_limit_scale must be in (0, 1]")
        if not 0.0 < self.acceleration_limit_scale <= 1.0:
            raise ValueError("acceleration_limit_scale must be in (0, 1]")
        if self.arming_handshake_timeout_s <= 0.0:
            raise ValueError("arming_handshake_timeout_s must be positive")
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
    heading_calibrated: bool = False
    heading_yaw_offset_rad: float | None = None
    heading_relative_yaw_rad: float | None = None
    robot_initial_yaw_rad: float | None = None
    pico_initial_yaw_rad: float | None = None
    robot_current_yaw_rad: float | None = None
    pico_current_yaw_rad: float | None = None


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
        if values.shape != (ENCODED_TOKEN_DIM,) or not np.all(np.isfinite(values)):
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
        index_by_name = {name: index for index, name in enumerate(message.name)}
        if any(name not in index_by_name for name in K1_JOINT_NAMES):
            return
        position = np.asarray(
            [message.position[index_by_name[name]] for name in K1_JOINT_NAMES],
            dtype=np.float32,
        )
        velocity = np.asarray(
            [message.velocity[index_by_name[name]] for name in K1_JOINT_NAMES],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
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
                None if self.joint_position is None else self.joint_position.copy(),
                None if self.joint_velocity is None else self.joint_velocity.copy(),
                (
                    None
                    if self.base_quaternion_wxyz is None
                    else self.base_quaternion_wxyz.copy()
                ),
                (
                    None
                    if self.base_angular_velocity is None
                    else self.base_angular_velocity.copy()
                ),
                None if self.motion_token is None else self.motion_token.copy(),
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
        self.validator = validator or CommandValidator(
            enforce_position_limits=not config.limits_log_only,
            enforce_feedforward_effort=not config.limits_log_only,
            enforce_estimated_effort=(
                config.enforce_estimated_effort and not config.limits_log_only
            ),
        )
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
        self.transition_start_positions: tuple[float, ...] | None = None
        self.transition_started_monotonic: float | None = None
        self.command_positions: tuple[float, ...] | None = None
        self.command_velocities: tuple[float, ...] | None = None
        self.command_accelerations: tuple[float, ...] | None = None
        self.command_time_monotonic: float | None = None
        self.latest_raw_command: CommandData | None = None
        self.position_clamp_count = 0
        self.last_position_clamps: tuple[dict[str, Any], ...] = ()
        self.limit_warning_count = 0
        self.last_limit_warnings: tuple[dict[str, Any], ...] = ()
        self._limit_warning_times: dict[tuple[str, int], float] = {}
        self._limit_warning_interval_s = 1.0

    def accept_candidate(self, candidate: DecodedCandidate) -> None:
        with self.lock:
            raw_command = candidate.command
            if (
                not self.config.limits_log_only
                and self.config.position_limit_mode == "clamp"
            ):
                clamped_command = self.validator.clamp_position_targets(raw_command)
                candidate = replace(candidate, command=clamped_command)
            error = self.validator.validate_shape_and_values(candidate.command)
            if len(candidate.motion_token) != ENCODED_TOKEN_DIM or not all(
                math.isfinite(value) for value in candidate.motion_token
            ):
                error = "motion token must contain 64 finite values"
            if error is not None:
                self._reject_candidate(error)
                return
            if self.config.limits_log_only:
                self._monitor_candidate_limits(raw_command, time.monotonic())
            if (
                self.latest_candidate is not None
                and candidate.sequence <= self.latest_candidate.sequence
            ):
                return
            self.latest_candidate = candidate
            self.latest_raw_command = raw_command
            clamps = tuple(
                {
                    "index": index,
                    "name": K1_JOINT_NAMES[index],
                    "raw_target": raw,
                    "clamped_target": clamped,
                }
                for index, (raw, clamped) in enumerate(
                    zip(
                        raw_command.positions,
                        candidate.command.positions,
                        strict=True,
                    )
                )
                if raw != clamped
            )
            self.last_position_clamps = clamps
            self.position_clamp_count += len(clamps)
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
            index_by_name = {name: index for index, name in enumerate(message.name)}
            missing = [name for name in K1_JOINT_NAMES if name not in index_by_name]
            if missing:
                self._input_error(
                    "joint state",
                    "missing K1 joints: " + ", ".join(missing),
                )
                return
            positions = tuple(
                float(message.position[index_by_name[name]]) for name in K1_JOINT_NAMES
            )
            velocities = tuple(
                float(message.velocity[index_by_name[name]]) for name in K1_JOINT_NAMES
            )
            if not all(math.isfinite(value) for value in (*positions, *velocities)):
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
                    self._enter_safe_damping("operator requested inactive")
                    return True, "SAFE_DAMPING latched"
                if self.state == ArbiterState.SAFE_DAMPING:
                    return True, "already in SAFE_DAMPING"
                self._clear_transition()
                return True, "already DISARMED"

            if self.state == ArbiterState.ACTIVE:
                return True, "already ACTIVE"

            error = self._arming_error(
                time.monotonic(),
                publisher_count,
                owner_matches,
            )
            if error is not None:
                return False, error
            assert self.latest_joint_positions is not None
            assert self.latest_joint_velocities is not None
            self.transition_start_positions = self.latest_joint_positions
            started = time.monotonic()
            self.transition_started_monotonic = started
            self.command_positions = self.latest_joint_positions
            if (
                self.config.enforce_transition_rate_limits
                and not self.config.limits_log_only
            ):
                self.command_velocities = tuple(
                    max(-limit, min(limit, velocity))
                    for velocity, limit in zip(
                        self.latest_joint_velocities,
                        self._velocity_limits(),
                        strict=True,
                    )
                )
            else:
                self.command_velocities = self.latest_joint_velocities
            self.command_accelerations = (0.0,) * len(K1_JOINT_NAMES)
            self.command_time_monotonic = started
            self.state = ArbiterState.ACTIVE
            self.reason = "operator armed; measured-pose transition started"
            return True, "ACTIVE"

    def validate_enable(
        self,
        *,
        publisher_count: int,
        owner_matches: bool,
    ) -> tuple[bool, str]:
        """Run pre-arm checks without changing state."""
        with self.lock:
            if self.state == ArbiterState.ACTIVE:
                return True, "already ACTIVE"
            error = self._arming_error(
                time.monotonic(),
                publisher_count,
                owner_matches,
            )
            return (error is None, "ready" if error is None else error)

    def reset_fault(self) -> tuple[bool, str]:
        with self.lock:
            if self.state == ArbiterState.ACTIVE:
                return False, "cannot reset while ACTIVE"
            self.fault_latched = False
            self.state = ArbiterState.DISARMED
            self._clear_transition()
            self.reason = "fault reset; explicit enable=true is required"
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
                if error is None and (publisher_count != 1 or not owner_matches):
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
                    command = self._transition_command(now, update=True)
                    if self.config.limits_log_only:
                        self._monitor_active_limits(command, now)
                    error = self.validator.validate(
                        command,
                        self.latest_joint_positions,
                        self.latest_joint_velocities,
                        arming=False,
                    )
                if error is not None:
                    self._enter_safe_damping(error)
                elif self.latest_candidate is not None:
                    selected = command
                    if self.latest_candidate.sequence != self.last_applied_sequence:
                        applied = self.latest_candidate.motion_token
                        self.last_applied_sequence = self.latest_candidate.sequence

            if self.state == ArbiterState.SAFE_DAMPING:
                if self.latest_joint_positions is not None:
                    selected = self.validator.make_safe_damping(
                        self.latest_joint_positions
                    )
                else:
                    self.reason = "SAFE_DAMPING waiting for a valid joint state"
            return selected, applied

    def status(
        self,
        now: float,
        *,
        publisher_count: int,
    ) -> dict[str, Any]:
        with self.lock:
            candidate = self.latest_candidate
            command = self._diagnostic_command(now)
            diagnostics: list[dict[str, Any]] = []
            if (
                candidate is not None
                and command is not None
                and self.latest_joint_positions is not None
                and self.latest_joint_velocities is not None
            ):
                diagnostics = self.validator.joint_diagnostics(
                    raw_command=self.latest_raw_command or candidate.command,
                    command=command,
                    positions=self.latest_joint_positions,
                    velocities=self.latest_joint_velocities,
                    arming=self.state != ArbiterState.ACTIVE,
                )
                velocity_limits = self._velocity_limits()
                acceleration_limits = self._acceleration_limits()
                for index, item in enumerate(diagnostics):
                    item["command_velocity"] = (
                        None
                        if self.command_velocities is None
                        else self.command_velocities[index]
                    )
                    item["command_acceleration"] = (
                        None
                        if self.command_accelerations is None
                        else self.command_accelerations[index]
                    )
                    item["velocity_limit"] = velocity_limits[index]
                    item["acceleration_limit"] = acceleration_limits[index]
            worst_joint = (
                None
                if not diagnostics
                else max(
                    diagnostics,
                    key=lambda item: abs(item["destination_delta"]),
                )["name"]
            )
            return {
                "state": self.state.value,
                "reason": self.reason,
                "fault_latched": self.fault_latched,
                "actuation_enabled": self.config.actuation_enabled,
                "limits_log_only": self.config.limits_log_only,
                "position_limit_mode": self.config.position_limit_mode,
                "enforce_estimated_effort": (
                    self.config.enforce_estimated_effort
                    and not self.config.limits_log_only
                ),
                "position_clamp_count": self.position_clamp_count,
                "last_position_clamps": list(self.last_position_clamps),
                "limit_warning_count": self.limit_warning_count,
                "last_limit_warnings": list(self.last_limit_warnings),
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
                "transition": {
                    "active": (
                        self.state == ArbiterState.ACTIVE
                        and self._transition_alpha(now) < 1.0
                    ),
                    "alpha": self._transition_alpha(now),
                    "duration_s": self.config.transition_seconds,
                    "started_monotonic": self.transition_started_monotonic,
                    "velocity_limit_scale": self.config.velocity_limit_scale,
                    "acceleration_limit_scale": (self.config.acceleration_limit_scale),
                    "enforce_rate_limits": (
                        self.config.enforce_transition_rate_limits
                        and not self.config.limits_log_only
                    ),
                },
                "heading": {
                    "calibrated": (
                        False if candidate is None else candidate.heading_calibrated
                    ),
                    "yaw_offset_rad": (
                        None if candidate is None else candidate.heading_yaw_offset_rad
                    ),
                    "relative_yaw_rad": (
                        None
                        if candidate is None
                        else candidate.heading_relative_yaw_rad
                    ),
                    "robot_initial_yaw_rad": (
                        None if candidate is None else candidate.robot_initial_yaw_rad
                    ),
                    "pico_initial_yaw_rad": (
                        None if candidate is None else candidate.pico_initial_yaw_rad
                    ),
                    "robot_current_yaw_rad": (
                        None if candidate is None else candidate.robot_current_yaw_rad
                    ),
                    "pico_current_yaw_rad": (
                        None if candidate is None else candidate.pico_current_yaw_rad
                    ),
                },
                "worst_destination_joint": worst_joint,
                "joint_diagnostics": diagnostics,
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
            return f"fault is latched; call " f"{self.config.reset_fault_service} first"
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
        if self.latest_joint_positions is None or self.latest_joint_velocities is None:
            return "no valid K1 joint state"
        hold_command = self._hold_command(self.latest_candidate.command)
        shape_error = self.validator.validate_shape_and_values(hold_command)
        if shape_error is not None:
            return "arming validation failed: " + shape_error
        errors = self.validator.validate_against_state_all(
            hold_command,
            self.latest_joint_positions,
            self.latest_joint_velocities,
            arming=True,
        )
        if errors:
            return f"arming validation failed ({len(errors)} failures): " + "; ".join(
                errors
            )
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
            self._enter_safe_damping(f"invalid decoder candidate: {error}")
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
        self._clear_transition()

    def _emit_limit_warning(
        self,
        *,
        now: float,
        kind: str,
        index: int,
        value: float,
        limit: str,
    ) -> None:
        """Emit throttled monitor-only warnings without modifying commands."""
        key = (kind, index)
        previous = self._limit_warning_times.get(key)
        if previous is not None and now - previous < self._limit_warning_interval_s:
            return
        self._limit_warning_times[key] = now
        item = {
            "kind": kind,
            "index": index,
            "name": K1_JOINT_NAMES[index],
            "value": float(value),
            "limit": limit,
            "monotonic": float(now),
        }
        self.limit_warning_count += 1
        warnings = list(self.last_limit_warnings)
        warnings.append(item)
        self.last_limit_warnings = tuple(warnings[-32:])
        LOGGER.warning(
            "[K1_WBC_LIMIT][MONITOR_ONLY] %s %s=%.6f limit=%s; "
            "command was not modified and no fault was latched",
            K1_JOINT_NAMES[index],
            kind,
            value,
            limit,
        )

    def _monitor_candidate_limits(self, command: CommandData, now: float) -> None:
        """Report candidate limits that log-only simulation mode bypasses."""
        if len(command.positions) != len(K1_JOINT_NAMES):
            return
        for index, _joint_name in enumerate(K1_JOINT_NAMES):
            lower = K1_POSITION_LOWER[index] + self.validator.position_margin
            upper = K1_POSITION_UPPER[index] - self.validator.position_margin
            target = command.positions[index]
            if target < lower or target > upper:
                self._emit_limit_warning(
                    now=now,
                    kind="position_target",
                    index=index,
                    value=target,
                    limit=f"[{lower:.6f}, {upper:.6f}]",
                )
            effort_limit = (
                K1_EFFORT_LIMIT[index] * self.validator.effort_limit_scale
            )
            feedforward = command.feedforward[index]
            if abs(feedforward) > effort_limit:
                self._emit_limit_warning(
                    now=now,
                    kind="feedforward_effort",
                    index=index,
                    value=feedforward,
                    limit=f"abs <= {effort_limit:.6f}",
                )
            if (
                self.state != ArbiterState.ACTIVE
                and self.latest_joint_positions is not None
            ):
                destination_error = target - self.latest_joint_positions[index]
                if abs(destination_error) > self.validator.max_arm_position_error:
                    self._emit_limit_warning(
                        now=now,
                        kind="arming_position_error",
                        index=index,
                        value=destination_error,
                        limit=(
                            "abs <= "
                            f"{self.validator.max_arm_position_error:.6f}"
                        ),
                    )

    def _monitor_active_limits(self, command: CommandData, now: float) -> None:
        """Report state/rate limits while leaving the active command untouched."""
        if self.latest_joint_positions is None or self.latest_joint_velocities is None:
            return
        velocity_limits = self._velocity_limits()
        acceleration_limits = self._acceleration_limits()
        for index, _joint_name in enumerate(K1_JOINT_NAMES):
            position_error = command.positions[index] - self.latest_joint_positions[index]
            estimated_effort = (
                command.feedforward[index]
                + command.kp[index] * position_error
                - command.kd[index] * self.latest_joint_velocities[index]
            )
            effort_limit = (
                K1_EFFORT_LIMIT[index] * self.validator.effort_limit_scale
            )
            if abs(estimated_effort) > effort_limit:
                self._emit_limit_warning(
                    now=now,
                    kind="estimated_effort",
                    index=index,
                    value=estimated_effort,
                    limit=f"abs <= {effort_limit:.6f}",
                )
            if self.command_velocities is not None:
                velocity = self.command_velocities[index]
                if abs(velocity) > velocity_limits[index]:
                    self._emit_limit_warning(
                        now=now,
                        kind="command_velocity",
                        index=index,
                        value=velocity,
                        limit=f"abs <= {velocity_limits[index]:.6f}",
                    )
            if self.command_accelerations is not None:
                acceleration = self.command_accelerations[index]
                if abs(acceleration) > acceleration_limits[index]:
                    self._emit_limit_warning(
                        now=now,
                        kind="command_acceleration",
                        index=index,
                        value=acceleration,
                        limit=f"abs <= {acceleration_limits[index]:.6f}",
                    )

    def _clear_transition(self) -> None:
        self.transition_start_positions = None
        self.transition_started_monotonic = None
        self.command_positions = None
        self.command_velocities = None
        self.command_accelerations = None
        self.command_time_monotonic = None

    def _hold_command(self, raw_command: CommandData) -> CommandData:
        if self.latest_joint_positions is None:
            raise RuntimeError("cannot hold without a valid joint state")
        return CommandData(
            positions=tuple(self.latest_joint_positions),
            feedforward=raw_command.feedforward,
            kp=raw_command.kp,
            kd=raw_command.kd,
        )

    def _transition_alpha(self, now: float) -> float:
        if (
            self.transition_started_monotonic is None
            or self.transition_start_positions is None
            or self.state != ArbiterState.ACTIVE
        ):
            return 0.0
        elapsed = max(0.0, now - self.transition_started_monotonic)
        u = min(1.0, elapsed / self.config.transition_seconds)
        return 3.0 * u * u - 2.0 * u * u * u

    def _velocity_limits(self) -> tuple[float, ...]:
        return tuple(
            limit * self.config.velocity_limit_scale for limit in K1_VELOCITY_LIMIT
        )

    def _acceleration_limits(self) -> tuple[float, ...]:
        # The public K1 URDF has no acceleration field. Derive a conservative,
        # reviewable bound that reaches the URDF velocity over one transition.
        return tuple(
            velocity
            / self.config.transition_seconds
            * self.config.acceleration_limit_scale
            for velocity in self._velocity_limits()
        )

    def _transition_command(
        self,
        now: float,
        *,
        update: bool = False,
    ) -> CommandData:
        if self.latest_candidate is None:
            raise RuntimeError("cannot transition without a decoder candidate")
        raw_command = self.latest_candidate.command
        if self.transition_start_positions is None:
            return raw_command
        alpha = self._transition_alpha(now)
        desired_positions = tuple(
            (1.0 - alpha) * start + alpha * target
            for start, target in zip(
                self.transition_start_positions,
                raw_command.positions,
                strict=True,
            )
        )
        positions = desired_positions
        if (
            self.config.enforce_transition_rate_limits
            and not self.config.limits_log_only
            and self.command_positions is not None
            and self.command_velocities is not None
            and self.command_time_monotonic is not None
        ):
            dt = max(0.0, now - self.command_time_monotonic)
            if dt <= 0.0:
                positions = self.command_positions
            else:
                next_positions: list[float] = []
                next_velocities: list[float] = []
                next_accelerations: list[float] = []
                for (
                    previous,
                    previous_velocity,
                    desired,
                    velocity_limit,
                    acceleration_limit,
                ) in zip(
                    self.command_positions,
                    self.command_velocities,
                    desired_positions,
                    self._velocity_limits(),
                    self._acceleration_limits(),
                    strict=True,
                ):
                    desired_velocity = max(
                        -velocity_limit,
                        min(velocity_limit, (desired - previous) / dt),
                    )
                    acceleration = max(
                        -acceleration_limit,
                        min(
                            acceleration_limit,
                            (desired_velocity - previous_velocity) / dt,
                        ),
                    )
                    velocity = max(
                        -velocity_limit,
                        min(
                            velocity_limit,
                            previous_velocity + acceleration * dt,
                        ),
                    )
                    position = previous + velocity * dt
                    next_positions.append(position)
                    next_velocities.append(velocity)
                    next_accelerations.append(acceleration)
                positions = tuple(next_positions)
                if update:
                    self.command_positions = positions
                    self.command_velocities = tuple(next_velocities)
                    self.command_accelerations = tuple(next_accelerations)
                    self.command_time_monotonic = now
        elif update:
            previous_positions = self.command_positions
            previous_velocities = self.command_velocities
            previous_time = self.command_time_monotonic
            if (
                previous_positions is not None
                and previous_velocities is not None
                and previous_time is not None
                and now > previous_time
            ):
                dt = now - previous_time
                velocities = tuple(
                    (position - previous) / dt
                    for position, previous in zip(
                        positions,
                        previous_positions,
                        strict=True,
                    )
                )
                accelerations = tuple(
                    (velocity - previous_velocity) / dt
                    for velocity, previous_velocity in zip(
                        velocities,
                        previous_velocities,
                        strict=True,
                    )
                )
                self.command_velocities = velocities
                self.command_accelerations = accelerations
            self.command_positions = tuple(positions)
            self.command_time_monotonic = now
        command = CommandData(
            positions=tuple(positions),
            feedforward=raw_command.feedforward,
            kp=raw_command.kp,
            kd=raw_command.kd,
        )
        if self.config.position_limit_mode != "clamp":
            return command

        clamped_command = self.validator.clamp_position_targets(command)
        if clamped_command.positions == command.positions:
            return command

        clamps = tuple(
            {
                "index": index,
                "name": K1_JOINT_NAMES[index],
                "raw_target": raw,
                "clamped_target": clamped,
            }
            for index, (raw, clamped) in enumerate(
                zip(
                    command.positions,
                    clamped_command.positions,
                    strict=True,
                )
            )
            if raw != clamped
        )
        if update:
            clamped_indices = {item["index"] for item in clamps}
            self.position_clamp_count += len(clamps)
            self.last_position_clamps = clamps
            self.command_positions = clamped_command.positions
            if self.command_velocities is not None:
                self.command_velocities = tuple(
                    0.0 if index in clamped_indices else velocity
                    for index, velocity in enumerate(self.command_velocities)
                )
            if self.command_accelerations is not None:
                self.command_accelerations = tuple(
                    0.0 if index in clamped_indices else acceleration
                    for index, acceleration in enumerate(
                        self.command_accelerations
                    )
                )
        return clamped_command

    def _diagnostic_command(self, now: float) -> CommandData | None:
        if self.latest_candidate is None or self.latest_joint_positions is None:
            return None
        if self.state == ArbiterState.ACTIVE:
            if self.command_positions is not None:
                raw = self.latest_candidate.command
                return CommandData(
                    positions=self.command_positions,
                    feedforward=raw.feedforward,
                    kp=raw.kp,
                    kd=raw.kd,
                )
            return self._transition_command(now)
        if self.state == ArbiterState.SAFE_DAMPING:
            return self.validator.make_safe_damping(self.latest_joint_positions)
        return self._hold_command(self.latest_candidate.command)

    @staticmethod
    def _age(now: float, timestamp: float | None) -> float | None:
        return None if timestamp is None else now - timestamp


def _queue_latest(
    output_queue: mp.Queue,
    candidate: DecodedCandidate,
) -> bool:
    """Offer the newest candidate without ever blocking or killing the worker.

    ``multiprocessing.Queue`` updates its capacity semaphore before its feeder
    thread necessarily makes the item visible to ``get_nowait``.  A queue can
    therefore report Full, then Empty, then Full again.  Dropping one decoder
    frame is safe for this latest-value queue; propagating Full is not.
    """
    try:
        output_queue.put_nowait(candidate)
        return True
    except queue.Full:
        pass
    try:
        output_queue.get_nowait()
    except queue.Empty:
        return False
    try:
        output_queue.put_nowait(candidate)
        return True
    except queue.Full:
        return False


def _decoder_worker(
    config: ServerConfig,
    candidate_queue: mp.Queue,
    inference_ready_event: mp.Event,
    control_enabled_event: mp.Event,
    reset_generation: Any,
    reset_ack_generation: Any,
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
        smpl_encoder_index = None
        if config.input_source == "smpl":
            encoder = create_runner(
                config.backend,
                config.encoder_model,
                ENCODER_INPUT_DIM,
                ENCODED_TOKEN_DIM,
                engine_cache_dir=config.engine_cache_dir,
                precision=config.precision,
            )
            smpl_encoder_index, response_scores = resolve_smpl_encoder_index(
                encoder.run
            )
            print(
                "[K1 WBC] Resolved SMPL encoder "
                f"index={smpl_encoder_index} for model step {config.model_step} "
                "(response scores: "
                + ", ".join(
                    f"{index}={score:.6g}"
                    for index, score in enumerate(response_scores)
                )
                + ")",
                flush=True,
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
        heading_alignment = YawHeadingAlignment()
        active = False
        active_steps = 0
        handled_reset_generation = 0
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
                    else time.time() - smpl_reference.source_timestamp_s
                )
                input_ready = (
                    smpl_reference is not None
                    and reference_time is not None
                    and now - reference_time <= config.token_timeout_s
                    and source_age is not None
                    and abs(source_age) <= config.source_timestamp_timeout_s
                    and smpl_reference.stream_mode == 1
                    and smpl_reference.active
                    and not smpl_reference.planner
                    and smpl_reference.tracking_connected
                    and not smpl_reference.tracking_frozen
                    and smpl_reference.tracking_age_s <= config.token_timeout_s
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

            requested_reset_generation = int(reset_generation.value)
            if requested_reset_generation > handled_reset_generation:
                history.reset()
                heading_alignment.reset()
                if config.input_source == "smpl":
                    heading_alignment.calibrate(
                        base_quaternion,
                        smpl_reference.body_quat_w[-1],
                    )
                active = False
                active_steps = 0
                processed_input_sequence = -1
                handled_reset_generation = requested_reset_generation
                with reset_ack_generation.get_lock():
                    reset_ack_generation.value = handled_reset_generation

            enabled = control_enabled_event.is_set()
            if not enabled:
                history.reset()
                active = False
                active_steps = 0
            elif not active:
                history.reset()
                active = True
                active_steps = 0

            if config.input_source == "smpl" and not heading_alignment.calibrated:
                heading_alignment.calibrate(
                    base_quaternion,
                    smpl_reference.body_quat_w[-1],
                )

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
                assert smpl_encoder_index is not None
                tokenizer = build_smpl_tokenizer_from_reference(
                    smpl_reference,
                    base_quaternion,
                    pico_yaw_offset_rad=heading_alignment.yaw_offset_rad,
                )
                motion_token = encoder.run(
                    build_smpl_encoder_input(
                        tokenizer,
                        encoder_index=smpl_encoder_index,
                    )
                )
            action_isaac = decoder.run(
                build_decoder_input(motion_token, proprioception)
            )
            if enabled:
                active_steps += 1
            result = decode_policy_action(
                motion_token,
                action_isaac,
                action_clip=config.action_clip,
                ramp=(active_steps / ramp_steps) if enabled else 0.0,
            )
            if enabled:
                history.set_last_action(result.action_isaac)
            inference_ms = (time.perf_counter() - start) * 1000.0
            candidate_sequence += 1
            candidate = DecodedCandidate(
                sequence=candidate_sequence,
                produced_monotonic=time.monotonic(),
                motion_token=tuple(float(value) for value in result.motion_token),
                command=CommandData.from_sequences(
                    result.target_position_k1,
                    np.zeros(POLICY_OUTPUT_DIM, dtype=np.float32),
                    result.kp_k1,
                    result.kd_k1,
                ),
                inference_ms=inference_ms,
                heading_calibrated=heading_alignment.calibrated,
                heading_yaw_offset_rad=(
                    heading_alignment.yaw_offset_rad
                    if heading_alignment.calibrated
                    else None
                ),
                heading_relative_yaw_rad=(
                    heading_alignment.relative_yaw(
                        base_quaternion,
                        smpl_reference.body_quat_w[-1],
                    )
                    if config.input_source == "smpl" and heading_alignment.calibrated
                    else None
                ),
                robot_initial_yaw_rad=heading_alignment.robot_initial_yaw_rad,
                pico_initial_yaw_rad=heading_alignment.pico_initial_yaw_rad,
                robot_current_yaw_rad=(
                    float(quaternion_yaw_wxyz(base_quaternion))
                    if config.input_source == "smpl"
                    else None
                ),
                pico_current_yaw_rad=(
                    float(quaternion_yaw_wxyz(smpl_reference.body_quat_w[-1]))
                    if config.input_source == "smpl"
                    else None
                ),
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
    selector = f"@ros2_lv/{domain_id}/**/MP/**/" f"{_mangle_ros_name(topic)}/**"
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
    control_enabled_event: mp.Event,
    reset_generation: Any,
    reset_ack_generation: Any,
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
            raise RuntimeError(f"failed to load ROS message type {message_type}")
    Header = get_message_class("std_msgs/msg/Header")
    Time = get_message_class("builtin_interfaces/msg/Time")
    MultiArrayLayout = get_message_class("std_msgs/msg/MultiArrayLayout")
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
        if not bool(request.data):
            control_enabled_event.clear()
            success, message = machine.set_enabled(
                False,
                publisher_count=publisher_count,
                owner_matches=owner_matches,
            )
            with reset_generation.get_lock():
                reset_generation.value += 1
            return SetBoolResponse(success=success, message=message)

        ready, message = machine.validate_enable(
            publisher_count=publisher_count,
            owner_matches=owner_matches,
        )
        if not ready:
            return SetBoolResponse(success=False, message=message)
        if message == "already ACTIVE":
            return SetBoolResponse(success=True, message=message)

        with reset_generation.get_lock():
            reset_generation.value += 1
            requested_generation = int(reset_generation.value)
        deadline = time.monotonic() + config.arming_handshake_timeout_s
        while (
            int(reset_ack_generation.value) < requested_generation
            and time.monotonic() < deadline
            and not stop_event.is_set()
        ):
            time.sleep(0.002)
        if int(reset_ack_generation.value) < requested_generation:
            control_enabled_event.clear()
            return SetBoolResponse(
                success=False,
                message=(
                    "inference reset/calibration ACK timed out for generation "
                    f"{requested_generation}"
                ),
            )
        success, message = machine.set_enabled(
            True,
            publisher_count=publisher_count,
            owner_matches=owner_matches,
        )
        if success:
            control_enabled_event.set()
        else:
            control_enabled_event.clear()
        return SetBoolResponse(success=success, message=message)

    def reset_callback(_request: Any) -> Any:
        control_enabled_event.clear()
        success, message = machine.reset_fault()
        if success:
            with reset_generation.get_lock():
                reset_generation.value += 1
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
                    machine.accept_candidate(candidate_queue.get_nowait())
                except queue.Empty:
                    break
            if decoder_failed_event.is_set() and not decoder_failure_seen:
                machine.mark_decoder_failed()
                decoder_failure_seen = True
            if inference_ready_event.is_set() and not inference_ready_seen:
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
            if machine.state != ArbiterState.ACTIVE:
                control_enabled_event.clear()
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
    control_enabled_event = context.Event()
    reset_generation = context.Value("L", 0)
    reset_ack_generation = context.Value("L", 0)
    stop_event = context.Event()
    decoder = context.Process(
        name="k1-wbc-decoder",
        target=_decoder_worker,
        args=(
            config,
            candidate_queue,
            inference_ready_event,
            control_enabled_event,
            reset_generation,
            reset_ack_generation,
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
            control_enabled_event,
            reset_generation,
            reset_ack_generation,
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
        limits_log_only=_env_bool("K1_WBC_LIMITS_LOG_ONLY", False),
        position_limit_mode=os.environ.get(
            "K1_WBC_POSITION_LIMIT_MODE",
            "reject",
        ).strip().lower(),
        enforce_estimated_effort=_env_bool(
            "K1_WBC_ENFORCE_ESTIMATED_EFFORT",
            True,
        ),
        enforce_transition_rate_limits=_env_bool(
            "K1_WBC_ENFORCE_TRANSITION_RATE_LIMITS",
            True,
        ),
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
        transition_seconds=_env_float("K1_WBC_TRANSITION_SECONDS", 3.0),
        velocity_limit_scale=_env_float(
            "K1_WBC_VELOCITY_LIMIT_SCALE",
            1.0,
        ),
        acceleration_limit_scale=_env_float(
            "K1_WBC_ACCELERATION_LIMIT_SCALE",
            1.0,
        ),
        arming_handshake_timeout_s=_env_float(
            "K1_WBC_ARMING_HANDSHAKE_TIMEOUT_S",
            1.0,
        ),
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
