"""Fixed K1 policy ordering and deployment constants."""

import numpy as np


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

# Reorder an Isaac Lab policy vector into the K1 hardware joint order above.
ISAAC_TO_K1 = np.asarray(
    [0, 3, 7, 11, 15, 19, 1, 4, 8, 12, 16, 20, 2, 5, 9, 13, 17, 21, 6, 10, 14, 18, 22],
    dtype=np.int64,
)

# Reorder a K1 hardware joint vector into Isaac Lab policy order.
K1_TO_ISAAC = np.asarray(
    [0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22],
    dtype=np.int64,
)

DEFAULT_Q_K1 = np.asarray(
    [
        -0.186302,
        -0.010399,
        0.001839,
        0.399302,
        -0.223992,
        0.010398,
        -0.186302,
        0.010399,
        -0.001839,
        0.399302,
        -0.223992,
        -0.010398,
        0.0,
        0.347433,
        0.169561,
        0.000908,
        0.0,
        0.0,
        0.347433,
        -0.169561,
        -0.000908,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)

KP_K1 = np.asarray(
    [100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 200] + [40] * 10,
    dtype=np.float32,
)
KD_K1 = np.asarray(
    [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5] + [1] * 10,
    dtype=np.float32,
)
EFFORT_LIMIT_K1 = np.asarray(
    [96.864, 96.864, 96.864, 96.864, 96.864, 47.277]
    + [96.864, 96.864, 96.864, 96.864, 96.864, 47.277]
    + [96.864]
    + [47.277] * 10,
    dtype=np.float32,
)
ACTION_SCALE_K1 = 0.25 * EFFORT_LIMIT_K1 / KP_K1

POLICY_RATE_HZ = 50.0
HISTORY_LENGTH = 10
SMPL_TOKENIZER_DIM = 800
SMPL_REFERENCE_METADATA_DIM = 9
SMPL_REFERENCE_JOINTS_DIM = 10 * 24 * 3
SMPL_REFERENCE_ROOT_QUAT_DIM = 10 * 4
SMPL_REFERENCE_WRISTS_DIM = 10 * 2
SMPL_REFERENCE_DIM = (
    SMPL_REFERENCE_METADATA_DIM
    + SMPL_REFERENCE_JOINTS_DIM
    + SMPL_REFERENCE_ROOT_QUAT_DIM
    + SMPL_REFERENCE_WRISTS_DIM
)
PROPRIOCEPTION_DIM = 750
ENCODER_INPUT_DIM = 1591
ENCODED_TOKEN_DIM = 64
DECODER_INPUT_DIM = ENCODED_TOKEN_DIM + PROPRIOCEPTION_DIM
POLICY_OUTPUT_DIM = 23
ENCODER_SELECTOR_DIM = 3

G1_LEFT_WRIST_ROLL_INDEX = 23
G1_RIGHT_WRIST_ROLL_INDEX = 24
SMPL_LEFT_WRIST_INDEX = 20
SMPL_RIGHT_WRIST_INDEX = 21
SMPL_REFERENCE_PROTOCOL_VERSION = 1

SMPL_REFERENCE_ACTION_NAMES = (
    "reference.protocol_version",
    "reference.source_timestamp_s",
    "reference.sequence",
    "reference.stream_mode",
    "reference.active",
    "reference.planner",
    "reference.tracking_connected",
    "reference.tracking_frozen",
    "reference.tracking_age_s",
) + tuple(
    f"reference.smpl_joint.{frame:02d}.{joint:02d}.{axis}"
    for frame in range(10)
    for joint in range(24)
    for axis in ("x", "y", "z")
) + tuple(
    f"reference.root_quat_wxyz.{frame:02d}.{axis}"
    for frame in range(10)
    for axis in ("w", "x", "y", "z")
) + tuple(
    f"reference.wrist_roll.{frame:02d}.{side}"
    for frame in range(10)
    for side in ("left", "right")
)

# Required encoder observations in the exact model export order. The SMPL
# fields occupy the final 800 values.
ENCODER_REQUIRED_DIMS = (
    ENCODER_SELECTOR_DIM,  # encoder_index one-hot observation
    460,  # command_multi_future_nonflat
    6,    # motion_anchor_ori_b
    60,   # motion_anchor_ori_b_mf_nonflat
    240,  # command_multi_future_lower_body
    9,    # vr_3point_local_target
    12,   # vr_3point_local_orn_target
    720,  # smpl_joints_multi_future_local_nonflat
    60,   # smpl_root_ori_b_multi_future
    20,   # joint_pos_multi_future_wrist_for_smpl
)
