"""Pure validation and fallback logic for the K1 command arbiter."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Sequence

K1_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
)

# Limits are copied from ai_sapiens_description/urdf/k1_rev1/k1.urdf.
K1_POSITION_LOWER = (
    -2.4435,
    -0.6109,
    -3.1416,
    0.0,
    -0.7854,
    -0.5236,
    -2.4435,
    -2.5307,
    -3.1416,
    0.0,
    -0.7854,
    -0.5236,
    -6.2832,
    -3.1416,
    0.0,
    -3.1416,
    -0.7854,
    -3.1416,
    -3.1416,
    -3.1416,
    -3.1416,
    -0.7854,
    -3.1416,
)

K1_POSITION_UPPER = (
    2.4435,
    2.5307,
    3.1416,
    2.3562,
    0.7854,
    0.5236,
    2.4435,
    0.6109,
    3.1416,
    2.3562,
    0.7854,
    0.5236,
    6.2832,
    3.1416,
    3.1416,
    3.1416,
    2.1817,
    3.1416,
    3.1416,
    0.0,
    3.1416,
    2.1817,
    3.1416,
)

K1_EFFORT_LIMIT = (
    96.9,
    96.9,
    96.9,
    96.9,
    96.9,
    47.3,
    96.9,
    96.9,
    96.9,
    96.9,
    96.9,
    47.3,
    96.9,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
    47.3,
)

# Public K1 URDF velocity limits, in the exact command-array order above.
# Source: ai_sapiens_public/ai_sapiens/ai_sapiens_description/urdf/
# k1_rev1/k1_rev1.urdf.xacro. The public URDF does not define acceleration.
K1_VELOCITY_LIMIT = (
    11.5,
    11.5,
    11.5,
    11.5,
    11.5,
    20.9,
    11.5,
    11.5,
    11.5,
    11.5,
    11.5,
    20.9,
    11.5,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
    20.9,
)

# AI Sapiens currently uses kd=3 with kp=0 for its K1 Damping behavior.
K1_SAFE_DAMPING = (3.0,) * len(K1_JOINT_NAMES)


class ArbiterState(str, Enum):
    DISARMED = "DISARMED"
    ACTIVE = "ACTIVE"
    SAFE_DAMPING = "SAFE_DAMPING"


@dataclass(frozen=True)
class CommandData:
    positions: tuple[float, ...]
    feedforward: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]

    @classmethod
    def from_sequences(
        cls,
        positions: Sequence[float],
        feedforward: Sequence[float],
        kp: Sequence[float],
        kd: Sequence[float],
    ) -> "CommandData":
        return cls(
            tuple(float(value) for value in positions),
            tuple(float(value) for value in feedforward),
            tuple(float(value) for value in kp),
            tuple(float(value) for value in kd),
        )


class CommandValidator:
    """Validate candidate commands against the fixed K1 hardware contract."""

    def __init__(
        self,
        *,
        position_margin: float = 0.01,
        max_kp: float = 250.0,
        max_kd: float = 30.0,
        max_arm_position_error: float = 0.35,
        effort_limit_scale: float = 1.0,
        enforce_position_limits: bool = True,
        enforce_feedforward_effort: bool = True,
        enforce_estimated_effort: bool = True,
    ) -> None:
        if position_margin < 0.0:
            raise ValueError("position_margin must be non-negative")
        if max_kp <= 0.0 or max_kd <= 0.0:
            raise ValueError("gain limits must be positive")
        if max_arm_position_error <= 0.0:
            raise ValueError("max_arm_position_error must be positive")
        if not 0.0 < effort_limit_scale <= 1.0:
            raise ValueError("effort_limit_scale must be in (0, 1]")

        self.position_margin = position_margin
        self.max_kp = max_kp
        self.max_kd = max_kd
        self.max_arm_position_error = max_arm_position_error
        self.effort_limit_scale = effort_limit_scale
        self.enforce_position_limits = enforce_position_limits
        self.enforce_feedforward_effort = enforce_feedforward_effort
        self.enforce_estimated_effort = enforce_estimated_effort

    def clamp_position_targets(self, command: CommandData) -> CommandData:
        """Clamp finite, correctly-sized position targets to the safety bounds.

        This is intended for explicit simulation-only operation.  Gain,
        feedforward, shape, and finite-value validation remain unchanged.
        """
        joint_count = len(K1_JOINT_NAMES)
        if len(command.positions) != joint_count or not all(
            math.isfinite(value) for value in command.positions
        ):
            return command

        positions = tuple(
            max(
                K1_POSITION_LOWER[index] + self.position_margin,
                min(
                    K1_POSITION_UPPER[index] - self.position_margin,
                    value,
                ),
            )
            for index, value in enumerate(command.positions)
        )
        if positions == command.positions:
            return command
        return CommandData(
            positions=positions,
            feedforward=command.feedforward,
            kp=command.kp,
            kd=command.kd,
        )

    def validate_shape_and_values(self, command: CommandData) -> str | None:
        joint_count = len(K1_JOINT_NAMES)
        arrays = {
            "positions": command.positions,
            "feedforward": command.feedforward,
            "kp": command.kp,
            "kd": command.kd,
        }
        for name, values in arrays.items():
            if len(values) != joint_count:
                return f"{name} length {len(values)} != {joint_count}"
            if not all(math.isfinite(value) for value in values):
                return f"{name} contains a non-finite value"

        for index, joint_name in enumerate(K1_JOINT_NAMES):
            lower = K1_POSITION_LOWER[index] + self.position_margin
            upper = K1_POSITION_UPPER[index] - self.position_margin
            if self.enforce_position_limits and (
                command.positions[index] < lower or command.positions[index] > upper
            ):
                return (
                    f"{joint_name} position {command.positions[index]:.4f} "
                    f"outside [{lower:.4f}, {upper:.4f}]"
                )
            if command.kp[index] < 0.0 or command.kp[index] > self.max_kp:
                return f"{joint_name} kp {command.kp[index]:.4f} outside [0, {self.max_kp}]"
            if command.kd[index] < 0.0 or command.kd[index] > self.max_kd:
                return f"{joint_name} kd {command.kd[index]:.4f} outside [0, {self.max_kd}]"
            feedforward_limit = K1_EFFORT_LIMIT[index] * self.effort_limit_scale
            if (
                self.enforce_feedforward_effort
                and abs(command.feedforward[index]) > feedforward_limit
            ):
                return (
                    f"{joint_name} feedforward {command.feedforward[index]:.4f} "
                    f"exceeds {feedforward_limit:.4f}"
                )
        return None

    def validate_against_state(
        self,
        command: CommandData,
        positions: Sequence[float],
        velocities: Sequence[float],
        *,
        arming: bool,
    ) -> str | None:
        errors = self.validate_against_state_all(
            command,
            positions,
            velocities,
            arming=arming,
        )
        return None if not errors else errors[0]

    def validate_against_state_all(
        self,
        command: CommandData,
        positions: Sequence[float],
        velocities: Sequence[float],
        *,
        arming: bool,
    ) -> list[str]:
        """Collect every state-dependent failure in joint order."""
        joint_count = len(K1_JOINT_NAMES)
        if len(positions) != joint_count or len(velocities) != joint_count:
            return ["measured joint state has the wrong size"]
        if not all(math.isfinite(float(value)) for value in (*positions, *velocities)):
            return ["measured joint state contains a non-finite value"]

        errors: list[str] = []
        for index, joint_name in enumerate(K1_JOINT_NAMES):
            position_error = command.positions[index] - float(positions[index])
            if arming and abs(position_error) > self.max_arm_position_error:
                errors.append(
                    f"{joint_name} arming position error {position_error:.4f} "
                    f"exceeds {self.max_arm_position_error:.4f}"
                )

            if self.enforce_estimated_effort:
                estimated_effort = (
                    command.feedforward[index]
                    + command.kp[index] * position_error
                    - command.kd[index] * float(velocities[index])
                )
                effort_limit = K1_EFFORT_LIMIT[index] * self.effort_limit_scale
                if abs(estimated_effort) > effort_limit:
                    errors.append(
                        f"{joint_name} estimated effort {estimated_effort:.4f} "
                        f"exceeds {effort_limit:.4f}"
                    )
        return errors

    def joint_diagnostics(
        self,
        *,
        raw_command: CommandData,
        command: CommandData,
        positions: Sequence[float],
        velocities: Sequence[float],
        arming: bool,
    ) -> list[dict[str, Any]]:
        """Return a complete per-joint report without changing validation flow."""
        joint_count = len(K1_JOINT_NAMES)
        if any(
            len(values) != joint_count
            for values in (
                raw_command.positions,
                raw_command.feedforward,
                raw_command.kp,
                raw_command.kd,
                command.positions,
                command.feedforward,
                command.kp,
                command.kd,
                positions,
                velocities,
            )
        ):
            return []

        report: list[dict[str, Any]] = []
        for index, name in enumerate(K1_JOINT_NAMES):
            lower = K1_POSITION_LOWER[index] + self.position_margin
            upper = K1_POSITION_UPPER[index] - self.position_margin
            measured = float(positions[index])
            velocity = float(velocities[index])
            raw_reasons: list[str] = []
            command_reasons: list[str] = []

            raw_target = raw_command.positions[index]
            if raw_target < lower or raw_target > upper:
                raw_reasons.append("raw target outside position limits")
            if raw_command.kp[index] < 0.0 or raw_command.kp[index] > self.max_kp:
                raw_reasons.append("raw kp outside limits")
            if raw_command.kd[index] < 0.0 or raw_command.kd[index] > self.max_kd:
                raw_reasons.append("raw kd outside limits")
            raw_feedforward_limit = K1_EFFORT_LIMIT[index] * self.effort_limit_scale
            if abs(raw_command.feedforward[index]) > raw_feedforward_limit:
                raw_reasons.append("raw feedforward exceeds effort limit")

            command_target = command.positions[index]
            position_error = command_target - measured
            estimated_effort = (
                command.feedforward[index]
                + command.kp[index] * position_error
                - command.kd[index] * velocity
            )
            if command_target < lower or command_target > upper:
                command_reasons.append("command target outside position limits")
            if arming and abs(position_error) > self.max_arm_position_error:
                command_reasons.append("arming position error exceeds limit")
            if abs(estimated_effort) > raw_feedforward_limit:
                command_reasons.append("estimated effort exceeds limit")

            report.append(
                {
                    "index": index,
                    "name": name,
                    "measured_position": measured,
                    "measured_velocity": velocity,
                    "raw_policy_target": float(raw_target),
                    "command_target": float(command_target),
                    "destination_delta": float(raw_target - measured),
                    "command_error": float(position_error),
                    "estimated_effort": float(estimated_effort),
                    "position_lower": float(lower),
                    "position_upper": float(upper),
                    "effort_limit": float(raw_feedforward_limit),
                    "raw_pass": not raw_reasons,
                    "raw_reasons": raw_reasons,
                    "command_pass": not command_reasons,
                    "command_reasons": command_reasons,
                }
            )
        return report

    def validate(
        self,
        command: CommandData,
        positions: Sequence[float],
        velocities: Sequence[float],
        *,
        arming: bool = False,
    ) -> str | None:
        error = self.validate_shape_and_values(command)
        if error is not None:
            return error
        return self.validate_against_state(
            command,
            positions,
            velocities,
            arming=arming,
        )

    @staticmethod
    def make_safe_damping(positions: Sequence[float]) -> CommandData:
        if len(positions) != len(K1_JOINT_NAMES):
            raise ValueError("measured position size does not match K1")
        if not all(math.isfinite(float(value)) for value in positions):
            raise ValueError("measured positions contain a non-finite value")
        return CommandData(
            positions=tuple(float(value) for value in positions),
            feedforward=(0.0,) * len(K1_JOINT_NAMES),
            kp=(0.0,) * len(K1_JOINT_NAMES),
            kd=K1_SAFE_DAMPING,
        )
