"""Pure validation and fallback logic for the K1 command arbiter."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence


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
    -2.4435, -0.6109, -3.1416, 0.0, -0.7854, -0.5236,
    -2.4435, -2.5307, -3.1416, 0.0, -0.7854, -0.5236,
    -6.2832,
    -3.1416, 0.0, -3.1416, -0.7854, -3.1416,
    -3.1416, -3.1416, -3.1416, -0.7854, -3.1416,
)

K1_POSITION_UPPER = (
    2.4435, 2.5307, 3.1416, 2.3562, 0.7854, 0.5236,
    2.4435, 0.6109, 3.1416, 2.3562, 0.7854, 0.5236,
    6.2832,
    3.1416, 3.1416, 3.1416, 2.1817, 3.1416,
    3.1416, 0.0, 3.1416, 2.1817, 3.1416,
)

K1_EFFORT_LIMIT = (
    96.9, 96.9, 96.9, 96.9, 96.9, 47.3,
    96.9, 96.9, 96.9, 96.9, 96.9, 47.3,
    96.9,
    47.3, 47.3, 47.3, 47.3, 47.3,
    47.3, 47.3, 47.3, 47.3, 47.3,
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
        self.enforce_estimated_effort = enforce_estimated_effort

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
            if command.positions[index] < lower or command.positions[index] > upper:
                return (
                    f"{joint_name} position {command.positions[index]:.4f} "
                    f"outside [{lower:.4f}, {upper:.4f}]"
                )
            if command.kp[index] < 0.0 or command.kp[index] > self.max_kp:
                return f"{joint_name} kp {command.kp[index]:.4f} outside [0, {self.max_kp}]"
            if command.kd[index] < 0.0 or command.kd[index] > self.max_kd:
                return f"{joint_name} kd {command.kd[index]:.4f} outside [0, {self.max_kd}]"
            feedforward_limit = K1_EFFORT_LIMIT[index] * self.effort_limit_scale
            if abs(command.feedforward[index]) > feedforward_limit:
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
        joint_count = len(K1_JOINT_NAMES)
        if len(positions) != joint_count or len(velocities) != joint_count:
            return "measured joint state has the wrong size"
        if not all(math.isfinite(float(value)) for value in (*positions, *velocities)):
            return "measured joint state contains a non-finite value"

        for index, joint_name in enumerate(K1_JOINT_NAMES):
            position_error = command.positions[index] - float(positions[index])
            if arming and abs(position_error) > self.max_arm_position_error:
                return (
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
                    return (
                        f"{joint_name} estimated effort {estimated_effort:.4f} "
                        f"exceeds {effort_limit:.4f}"
                    )
        return None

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
