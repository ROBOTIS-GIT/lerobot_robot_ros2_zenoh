"""Pure observation, SMPL-tokenizer, and action conversion logic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .k1_wbc_constants import (
    ACTION_SCALE_K1,
    DECODER_INPUT_DIM,
    DEFAULT_Q_K1,
    ENCODED_TOKEN_DIM,
    ENCODER_INPUT_DIM,
    ENCODER_REQUIRED_DIMS,
    ENCODER_SELECTOR_DIM,
    G1_LEFT_WRIST_ROLL_INDEX,
    G1_RIGHT_WRIST_ROLL_INDEX,
    HISTORY_LENGTH,
    ISAAC_TO_K1,
    K1_TO_ISAAC,
    KP_K1,
    KD_K1,
    POLICY_OUTPUT_DIM,
    PROPRIOCEPTION_DIM,
    SMPL_REFERENCE_DIM,
    SMPL_REFERENCE_JOINTS_DIM,
    SMPL_REFERENCE_METADATA_DIM,
    SMPL_REFERENCE_PROTOCOL_VERSION,
    SMPL_REFERENCE_ROOT_QUAT_DIM,
    SMPL_REFERENCE_WRISTS_DIM,
    SMPL_TOKENIZER_DIM,
    SMPL_LEFT_WRIST_INDEX,
    SMPL_RIGHT_WRIST_INDEX,
)

TOKEN_WINDOW = 10


@dataclass(frozen=True)
class SMPLReference:
    """Validated raw PICO reference transported from the laptop."""

    source_timestamp_s: float
    sequence: int
    stream_mode: int
    active: bool
    planner: bool
    tracking_connected: bool
    tracking_frozen: bool
    tracking_age_s: float
    smpl_joints: np.ndarray
    body_quat_w: np.ndarray
    wrist_roll: np.ndarray


def normalize_quaternion_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1.0e-8) or not np.all(np.isfinite(norm)):
        raise ValueError("quaternion has an invalid norm")
    return quaternion / norm


def quaternion_conjugate_wxyz(quaternion: np.ndarray) -> np.ndarray:
    result = np.array(quaternion, dtype=np.float64, copy=True)
    result[..., 1:] *= -1.0
    return result


def quaternion_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=-1,
    )


def quaternion_yaw_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Return z-up yaw for normalized active-rotation wxyz quaternions."""
    quaternion = normalize_quaternion_wxyz(quaternion)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def yaw_quaternion_wxyz(yaw_rad: float) -> np.ndarray:
    """Construct a z-axis active-rotation quaternion in wxyz order."""
    half = 0.5 * float(yaw_rad)
    return np.asarray(
        [math.cos(half), 0.0, 0.0, math.sin(half)],
        dtype=np.float64,
    )


def wrap_angle_rad(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


@dataclass
class YawHeadingAlignment:
    """Align the PICO world yaw with the robot IMU world yaw.

    Only z-axis heading is corrected. PICO roll/pitch remains untouched so the
    gravity-referenced components used by the policy retain their meaning.
    """

    calibrated: bool = False
    yaw_offset_rad: float = 0.0
    robot_initial_yaw_rad: float | None = None
    pico_initial_yaw_rad: float | None = None

    def reset(self) -> None:
        self.calibrated = False
        self.yaw_offset_rad = 0.0
        self.robot_initial_yaw_rad = None
        self.pico_initial_yaw_rad = None

    def calibrate(
        self,
        robot_quaternion_wxyz: np.ndarray,
        pico_quaternion_wxyz: np.ndarray,
    ) -> None:
        robot_yaw = float(quaternion_yaw_wxyz(robot_quaternion_wxyz))
        pico_yaw = float(quaternion_yaw_wxyz(pico_quaternion_wxyz))
        self.robot_initial_yaw_rad = robot_yaw
        self.pico_initial_yaw_rad = pico_yaw
        self.yaw_offset_rad = wrap_angle_rad(robot_yaw - pico_yaw)
        self.calibrated = True

    def align(self, pico_quaternion_wxyz: np.ndarray) -> np.ndarray:
        if not self.calibrated:
            raise RuntimeError("PICO/robot heading alignment is not calibrated")
        pico = normalize_quaternion_wxyz(pico_quaternion_wxyz)
        offset = np.broadcast_to(
            yaw_quaternion_wxyz(self.yaw_offset_rad),
            pico.shape,
        )
        return normalize_quaternion_wxyz(quaternion_multiply_wxyz(offset, pico))

    def relative_yaw(
        self,
        robot_quaternion_wxyz: np.ndarray,
        pico_quaternion_wxyz: np.ndarray,
    ) -> float:
        robot_inverse = quaternion_conjugate_wxyz(
            normalize_quaternion_wxyz(robot_quaternion_wxyz)
        )
        relative = quaternion_multiply_wxyz(
            robot_inverse,
            self.align(pico_quaternion_wxyz),
        )
        return wrap_angle_rad(float(quaternion_yaw_wxyz(relative)))


def quaternion_to_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = normalize_quaternion_wxyz(quaternion)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (y * x + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (z * x - w * y),
            2 * (z * y + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(quaternion.shape[:-1] + (3, 3))


def rotate_inverse_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    matrix = quaternion_to_matrix_wxyz(quaternion)
    return np.einsum("...ji,...j->...i", matrix, vector)


def pad_or_trim_window(values: np.ndarray, size: int = TOKEN_WINDOW) -> np.ndarray:
    """Return a chronological fixed-size window, left-padded by its oldest frame."""
    values = np.asarray(values)
    if values.ndim == 0 or len(values) == 0:
        raise ValueError("cannot normalize an empty frame window")
    if len(values) >= size:
        return values[-size:]
    padding = np.repeat(values[[0]], size - len(values), axis=0)
    return np.concatenate([padding, values], axis=0)


def validate_finite(
    name: str,
    values: np.ndarray,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains NaN or infinity")
    return values


def build_smpl_tokenizer(
    fields: dict[str, np.ndarray],
    robot_quaternion_wxyz: np.ndarray,
) -> np.ndarray:
    """Build the exact 800D SMPL input used by the exported K1 policy."""
    reference = build_smpl_reference(
        fields,
        source_timestamp_s=0.0,
        sequence=0,
        stream_mode=1,
        active=True,
        planner=False,
        tracking_connected=True,
        tracking_frozen=False,
        tracking_age_s=0.0,
    )
    return build_smpl_tokenizer_from_reference(
        reference,
        robot_quaternion_wxyz,
    )


def build_smpl_reference(
    fields: dict[str, np.ndarray],
    *,
    source_timestamp_s: float,
    sequence: int,
    stream_mode: int,
    active: bool,
    planner: bool,
    tracking_connected: bool,
    tracking_frozen: bool,
    tracking_age_s: float,
) -> SMPLReference:
    """Extract the raw fields needed for SBC-side SMPL tokenization."""
    joints = validate_finite(
        "smpl_joints",
        pad_or_trim_window(fields["smpl_joints"]),
        (TOKEN_WINDOW, 24, 3),
    )

    body_quaternion = validate_finite(
        "body_quat_w",
        pad_or_trim_window(fields["body_quat_w"]),
        (TOKEN_WINDOW, 4),
    )
    source_joint_position = pad_or_trim_window(fields["joint_pos"])
    if (
        source_joint_position.ndim != 2
        or source_joint_position.shape[1] <= G1_RIGHT_WRIST_ROLL_INDEX
    ):
        raise ValueError(
            "joint_pos must have at least 25 columns, "
            f"got {source_joint_position.shape}"
        )
    wrists = validate_finite(
        "wrist_roll",
        source_joint_position[
            :,
            [G1_LEFT_WRIST_ROLL_INDEX, G1_RIGHT_WRIST_ROLL_INDEX],
        ],
        (TOKEN_WINDOW, 2),
    )
    metadata = np.asarray(
        [
            source_timestamp_s,
            float(sequence),
            float(stream_mode),
            float(active),
            float(planner),
            float(tracking_connected),
            float(tracking_frozen),
            tracking_age_s,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(metadata)):
        raise ValueError("SMPL reference metadata contains NaN or infinity")
    if sequence < 0:
        raise ValueError("SMPL reference sequence must be non-negative")
    if tracking_age_s < 0.0:
        raise ValueError("SMPL tracking age must be non-negative")
    return SMPLReference(
        source_timestamp_s=float(source_timestamp_s),
        sequence=int(sequence),
        stream_mode=int(stream_mode),
        active=bool(active),
        planner=bool(planner),
        tracking_connected=bool(tracking_connected),
        tracking_frozen=bool(tracking_frozen),
        tracking_age_s=float(tracking_age_s),
        smpl_joints=joints,
        body_quat_w=body_quaternion,
        wrist_roll=wrists,
    )


def encode_smpl_reference(reference: SMPLReference) -> np.ndarray:
    """Serialize a raw SMPL reference into the fixed LeRobot action vector."""
    values = np.concatenate(
        [
            np.asarray(
                [
                    float(SMPL_REFERENCE_PROTOCOL_VERSION),
                    reference.source_timestamp_s,
                    float(reference.sequence),
                    float(reference.stream_mode),
                    float(reference.active),
                    float(reference.planner),
                    float(reference.tracking_connected),
                    float(reference.tracking_frozen),
                    reference.tracking_age_s,
                ],
                dtype=np.float64,
            ),
            reference.smpl_joints.reshape(-1),
            reference.body_quat_w.reshape(-1),
            reference.wrist_roll.reshape(-1),
        ]
    ).astype(np.float64)
    if values.shape != (SMPL_REFERENCE_DIM,) or not np.all(np.isfinite(values)):
        raise RuntimeError("unexpected serialized SMPL reference")
    return values


def decode_smpl_reference(values: np.ndarray) -> SMPLReference:
    """Parse and validate the fixed LeRobot SMPL action vector."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (SMPL_REFERENCE_DIM,):
        raise ValueError(
            f"SMPL reference must have shape ({SMPL_REFERENCE_DIM},), "
            f"got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("SMPL reference contains NaN or infinity")
    version = int(round(values[0]))
    if abs(values[0] - version) > 1.0e-6 or version != SMPL_REFERENCE_PROTOCOL_VERSION:
        raise ValueError(f"unsupported SMPL reference version: {values[0]}")
    sequence = int(round(values[2]))
    stream_mode = int(round(values[3]))
    if abs(values[2] - sequence) > 1.0e-6 or sequence < 0:
        raise ValueError("SMPL reference sequence is invalid")
    if abs(values[3] - stream_mode) > 1.0e-6:
        raise ValueError("SMPL stream mode is invalid")
    flags = []
    for value in values[4:8]:
        if value not in (0.0, 1.0):
            raise ValueError("SMPL reference flags must be zero or one")
        flags.append(bool(value))

    cursor = SMPL_REFERENCE_METADATA_DIM
    joints = values[cursor : cursor + SMPL_REFERENCE_JOINTS_DIM].reshape(
        TOKEN_WINDOW, 24, 3
    )
    cursor += SMPL_REFERENCE_JOINTS_DIM
    body_quaternion = values[cursor : cursor + SMPL_REFERENCE_ROOT_QUAT_DIM].reshape(
        TOKEN_WINDOW, 4
    )
    cursor += SMPL_REFERENCE_ROOT_QUAT_DIM
    wrists = values[cursor : cursor + SMPL_REFERENCE_WRISTS_DIM].reshape(
        TOKEN_WINDOW, 2
    )
    reference = SMPLReference(
        source_timestamp_s=float(values[1]),
        sequence=sequence,
        stream_mode=stream_mode,
        active=flags[0],
        planner=flags[1],
        tracking_connected=flags[2],
        tracking_frozen=flags[3],
        tracking_age_s=float(values[8]),
        smpl_joints=joints.astype(np.float32),
        body_quat_w=body_quaternion.astype(np.float32),
        wrist_roll=wrists.astype(np.float32),
    )
    if reference.source_timestamp_s <= 0.0:
        raise ValueError("SMPL reference timestamp must be positive")
    if reference.tracking_age_s < 0.0:
        raise ValueError("SMPL tracking age must be non-negative")
    normalize_quaternion_wxyz(reference.body_quat_w)
    return reference


def build_smpl_tokenizer_from_reference(
    reference: SMPLReference,
    robot_quaternion_wxyz: np.ndarray,
    *,
    pico_yaw_offset_rad: float = 0.0,
) -> np.ndarray:
    """Build the 800D SMPL tokenizer using the SBC-local robot IMU."""
    robot_quaternion = normalize_quaternion_wxyz(
        np.asarray(robot_quaternion_wxyz, dtype=np.float32).reshape(4)
    )
    robot_inverse = np.repeat(
        quaternion_conjugate_wxyz(robot_quaternion)[None, :],
        TOKEN_WINDOW,
        axis=0,
    )
    pico_quaternion = normalize_quaternion_wxyz(reference.body_quat_w)
    if pico_yaw_offset_rad != 0.0:
        offset = np.broadcast_to(
            yaw_quaternion_wxyz(pico_yaw_offset_rad),
            pico_quaternion.shape,
        )
        pico_quaternion = quaternion_multiply_wxyz(offset, pico_quaternion)
    relative_quaternion = quaternion_multiply_wxyz(
        robot_inverse,
        pico_quaternion,
    )
    orientation_6d = quaternion_to_matrix_wxyz(relative_quaternion)[..., :, :2].reshape(
        TOKEN_WINDOW, 6
    )

    tokenizer = np.concatenate(
        [
            reference.smpl_joints.reshape(-1),
            orientation_6d.reshape(-1),
            reference.wrist_roll.reshape(-1),
        ]
    )
    return validate_finite(
        "SMPL tokenizer",
        tokenizer,
        (SMPL_TOKENIZER_DIM,),
    )


def build_smpl_encoder_input(
    tokenizer: np.ndarray,
    *,
    encoder_index: int,
) -> np.ndarray:
    """Embed the 800D SMPL fields into the all-encoders ONNX input layout."""
    tokenizer = validate_finite(
        "SMPL tokenizer",
        tokenizer,
        (SMPL_TOKENIZER_DIM,),
    )
    encoder_index = int(encoder_index)
    if not 0 <= encoder_index < ENCODER_SELECTOR_DIM:
        raise ValueError(
            f"encoder_index must be in [0, {ENCODER_SELECTOR_DIM - 1}]"
        )
    required_size = sum(ENCODER_REQUIRED_DIMS)
    result = np.zeros(1 + required_size, dtype=np.float32)
    result[0] = float(encoder_index)

    # The exported selector contains both a scalar selector and the original
    # three-dimensional encoder-index observation.
    result[1 + encoder_index] = 1.0
    result[-SMPL_TOKENIZER_DIM:] = tokenizer
    if result.shape != (ENCODER_INPUT_DIM,):
        raise RuntimeError(f"unexpected encoder input shape: {result.shape}")
    return result


def resolve_smpl_encoder_index(
    run_encoder: Callable[[np.ndarray], np.ndarray],
    *,
    minimum_response: float = 1.0e-3,
) -> tuple[int, tuple[float, ...]]:
    """Identify which all-encoder selector consumes the 800D SMPL fields.

    Exported checkpoints do not guarantee a stable encoder ordering.  The
    non-SMPL observation slots remain zero while deterministic SMPL probes are
    varied.  Exactly one selector must therefore change its encoded token.
    Returning all response scores makes the startup decision auditable.
    """
    probes = (
        np.zeros(SMPL_TOKENIZER_DIM, dtype=np.float32),
        np.linspace(-1.0, 1.0, SMPL_TOKENIZER_DIM, dtype=np.float32),
        np.sin(np.arange(SMPL_TOKENIZER_DIM, dtype=np.float32) * 0.173),
    )
    response_scores: list[float] = []
    for encoder_index in range(ENCODER_SELECTOR_DIM):
        outputs = [
            validate_finite(
                "encoded SMPL probe",
                run_encoder(
                    build_smpl_encoder_input(
                        probe,
                        encoder_index=encoder_index,
                    )
                ),
                (ENCODED_TOKEN_DIM,),
            )
            for probe in probes
        ]
        response_scores.append(
            max(
                float(np.max(np.abs(output - outputs[0])))
                for output in outputs[1:]
            )
        )

    responsive = [
        index
        for index, score in enumerate(response_scores)
        if score > minimum_response
    ]
    if len(responsive) != 1:
        formatted = ", ".join(
            f"{index}={score:.6g}"
            for index, score in enumerate(response_scores)
        )
        raise RuntimeError(
            "could not uniquely resolve the SMPL encoder selector; "
            f"response scores: {formatted}"
        )
    return responsive[0], tuple(response_scores)


class ProprioceptionHistory:
    """Maintain the exact ten-frame 750D actor observation history."""

    ORDER = ("base_ang_vel", "joint_pos", "joint_vel", "actions", "gravity_dir")

    def __init__(self) -> None:
        self.default_q_isaac = DEFAULT_Q_K1[K1_TO_ISAAC]
        self.last_action_isaac = np.zeros(POLICY_OUTPUT_DIM, dtype=np.float32)
        self.history: dict[str, deque[np.ndarray]] | None = None

    def reset(self) -> None:
        self.last_action_isaac.fill(0.0)
        self.history = None

    def _terms(
        self,
        joint_position_k1: np.ndarray,
        joint_velocity_k1: np.ndarray,
        base_angular_velocity: np.ndarray,
        base_quaternion_wxyz: np.ndarray,
    ) -> dict[str, np.ndarray]:
        joint_position_k1 = validate_finite(
            "joint position",
            joint_position_k1,
            (POLICY_OUTPUT_DIM,),
        )
        joint_velocity_k1 = validate_finite(
            "joint velocity",
            joint_velocity_k1,
            (POLICY_OUTPUT_DIM,),
        )
        base_angular_velocity = validate_finite(
            "base angular velocity",
            base_angular_velocity,
            (3,),
        )
        quaternion = normalize_quaternion_wxyz(
            np.asarray(base_quaternion_wxyz, dtype=np.float32).reshape(4)
        )
        gravity = rotate_inverse_wxyz(
            quaternion,
            np.asarray([0.0, 0.0, -1.0], dtype=np.float32),
        ).astype(np.float32)
        return {
            "base_ang_vel": base_angular_velocity.copy(),
            "joint_pos": joint_position_k1[K1_TO_ISAAC] - self.default_q_isaac,
            "joint_vel": joint_velocity_k1[K1_TO_ISAAC],
            "actions": self.last_action_isaac.copy(),
            "gravity_dir": gravity,
        }

    def append(
        self,
        joint_position_k1: np.ndarray,
        joint_velocity_k1: np.ndarray,
        base_angular_velocity: np.ndarray,
        base_quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        terms = self._terms(
            joint_position_k1,
            joint_velocity_k1,
            base_angular_velocity,
            base_quaternion_wxyz,
        )
        if self.history is None:
            self.history = {
                name: deque(
                    [value.copy() for _ in range(HISTORY_LENGTH)],
                    maxlen=HISTORY_LENGTH,
                )
                for name, value in terms.items()
            }
        else:
            for name, value in terms.items():
                self.history[name].append(value)

        result = np.concatenate(
            [np.stack(self.history[name], axis=0).reshape(-1) for name in self.ORDER]
        ).astype(np.float32)
        if result.shape != (PROPRIOCEPTION_DIM,):
            raise RuntimeError(f"unexpected proprioception shape: {result.shape}")
        return result

    def set_last_action(self, action_isaac: np.ndarray) -> None:
        self.last_action_isaac[:] = validate_finite(
            "policy action",
            action_isaac,
            (POLICY_OUTPUT_DIM,),
        )


@dataclass(frozen=True)
class PolicyResult:
    motion_token: np.ndarray
    action_isaac: np.ndarray
    target_position_k1: np.ndarray
    kp_k1: np.ndarray
    kd_k1: np.ndarray


def decode_policy_action(
    motion_token: np.ndarray,
    action_isaac: np.ndarray,
    *,
    action_clip: float,
    ramp: float,
) -> PolicyResult:
    motion_token = validate_finite(
        "motion token",
        motion_token,
        (ENCODED_TOKEN_DIM,),
    )
    action = validate_finite(
        "policy action",
        action_isaac,
        (POLICY_OUTPUT_DIM,),
    )
    action = np.clip(action, -action_clip, action_clip)
    action = action * float(np.clip(ramp, 0.0, 1.0))
    target = DEFAULT_Q_K1 + ACTION_SCALE_K1 * action[ISAAC_TO_K1]
    return PolicyResult(
        motion_token=motion_token.copy(),
        action_isaac=action.astype(np.float32),
        target_position_k1=target.astype(np.float32),
        kp_k1=KP_K1.copy(),
        kd_k1=KD_K1.copy(),
    )


def build_decoder_input(
    motion_token: np.ndarray,
    proprioception: np.ndarray,
) -> np.ndarray:
    motion_token = validate_finite(
        "motion token",
        motion_token,
        (ENCODED_TOKEN_DIM,),
    )
    proprioception = validate_finite(
        "proprioception",
        proprioception,
        (PROPRIOCEPTION_DIM,),
    )
    result = np.concatenate([motion_token, proprioception]).astype(np.float32)
    if result.shape != (DECODER_INPUT_DIM,):
        raise RuntimeError(f"unexpected decoder input shape: {result.shape}")
    return result
