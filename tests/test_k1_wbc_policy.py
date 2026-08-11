import numpy as np

from lerobot_robot_ros2_zenoh.k1_wbc_constants import (
    DECODER_INPUT_DIM,
    ENCODER_INPUT_DIM,
    K1_TO_ISAAC,
    SMPL_REFERENCE_DIM,
)
from lerobot_robot_ros2_zenoh.k1_wbc_policy import (
    ProprioceptionHistory,
    YawHeadingAlignment,
    build_decoder_input,
    build_smpl_reference,
    build_smpl_encoder_input,
    build_smpl_tokenizer,
    build_smpl_tokenizer_from_reference,
    decode_smpl_reference,
    encode_smpl_reference,
    quaternion_to_matrix_wxyz,
    resolve_smpl_encoder_index,
    yaw_quaternion_wxyz,
)


def test_builds_exact_smpl_encoder_layout():
    tokenizer = np.arange(800, dtype=np.float32)
    values = build_smpl_encoder_input(tokenizer, encoder_index=1)
    assert values.shape == (ENCODER_INPUT_DIM,)
    assert values[0] == 1
    np.testing.assert_array_equal(values[1:4], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(values[-800:], tokenizer)
    assert np.count_nonzero(values[4:-800]) == 0


def test_resolves_model_specific_smpl_encoder_index():
    expected_index = 1

    def run_encoder(values):
        if int(values[0]) == expected_index:
            return values[-800:-736].copy()
        return np.zeros(64, dtype=np.float32)

    resolved, scores = resolve_smpl_encoder_index(run_encoder)

    assert resolved == expected_index
    assert scores[expected_index] > 0.0
    assert scores[0] == 0.0
    assert scores[2] == 0.0


def test_rejects_ambiguous_smpl_encoder_index():
    def run_encoder(_values):
        return np.zeros(64, dtype=np.float32)

    with np.testing.assert_raises_regex(
        RuntimeError,
        "could not uniquely resolve the SMPL encoder selector",
    ):
        resolve_smpl_encoder_index(run_encoder)


def test_smpl_tokenizer_accepts_short_window_and_left_pads():
    fields = {
        "smpl_joints": np.zeros((2, 24, 3), dtype=np.float32),
        "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        "joint_pos": np.zeros((2, 29), dtype=np.float32),
    }
    tokenizer = build_smpl_tokenizer(
        fields,
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert tokenizer.shape == (800,)
    assert np.all(np.isfinite(tokenizer))


def test_raw_smpl_reference_roundtrip_preserves_tokenizer_input():
    fields = {
        "smpl_joints": np.arange(10 * 24 * 3, dtype=np.float32).reshape(10, 24, 3)
        * 0.001,
        "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (10, 1)).astype(np.float32),
        "joint_pos": np.arange(10 * 29, dtype=np.float32).reshape(10, 29) * 0.001,
    }
    reference = build_smpl_reference(
        fields,
        source_timestamp_s=1_800_000_000.125,
        sequence=42,
        stream_mode=1,
        active=True,
        planner=False,
        tracking_connected=True,
        tracking_frozen=False,
        tracking_age_s=0.01,
    )
    encoded = encode_smpl_reference(reference)
    decoded = decode_smpl_reference(encoded)
    quaternion = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    assert encoded.shape == (SMPL_REFERENCE_DIM,)
    assert decoded.sequence == 42
    assert decoded.source_timestamp_s == reference.source_timestamp_s
    np.testing.assert_allclose(
        build_smpl_tokenizer_from_reference(decoded, quaternion),
        build_smpl_tokenizer(fields, quaternion),
    )


def test_proprioception_history_uses_isaac_order_and_expected_shape():
    history = ProprioceptionHistory()
    position = np.arange(23, dtype=np.float32) * 0.01
    velocity = np.arange(23, dtype=np.float32) * 0.02
    result = history.append(
        position,
        velocity,
        np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert result.shape == (750,)
    expected_joint_velocity = velocity[K1_TO_ISAAC]
    # Base velocity and joint position histories occupy the first 260 values.
    np.testing.assert_allclose(result[260:283], expected_joint_velocity)


def test_decoder_input_is_token_then_proprioception():
    token = np.arange(64, dtype=np.float32)
    proprioception = np.arange(750, dtype=np.float32) + 1000.0
    result = build_decoder_input(token, proprioception)
    assert result.shape == (DECODER_INPUT_DIM,)
    np.testing.assert_array_equal(result[:64], token)
    np.testing.assert_array_equal(result[64:], proprioception)


def test_heading_alignment_removes_initial_yaw_and_preserves_delta():
    alignment = YawHeadingAlignment()
    robot_initial = yaw_quaternion_wxyz(np.deg2rad(5.0))
    pico_initial = yaw_quaternion_wxyz(np.deg2rad(100.0))
    alignment.calibrate(robot_initial, pico_initial)

    assert alignment.calibrated
    assert np.isclose(
        alignment.relative_yaw(robot_initial, pico_initial),
        0.0,
        atol=1.0e-7,
    )
    pico_later = yaw_quaternion_wxyz(np.deg2rad(110.0))
    assert np.isclose(
        alignment.relative_yaw(robot_initial, pico_later),
        np.deg2rad(10.0),
        atol=1.0e-7,
    )


def test_heading_alignment_is_quaternion_sign_invariant():
    alignment = YawHeadingAlignment()
    robot = yaw_quaternion_wxyz(np.deg2rad(-20.0))
    pico = yaw_quaternion_wxyz(np.deg2rad(70.0))
    alignment.calibrate(-robot, -pico)
    assert np.isclose(
        alignment.relative_yaw(robot, pico),
        0.0,
        atol=1.0e-7,
    )


def test_yaw_alignment_preserves_body_tilt():
    alignment = YawHeadingAlignment()
    robot = yaw_quaternion_wxyz(np.deg2rad(5.0))
    pico = np.asarray([0.9, 0.2, -0.1, 0.35], dtype=np.float64)
    alignment.calibrate(robot, pico)
    before = quaternion_to_matrix_wxyz(pico)
    after = quaternion_to_matrix_wxyz(alignment.align(pico))
    assert np.isclose(before[2, 2], after[2, 2], atol=1.0e-7)


def test_smpl_tokenizer_applies_calibrated_pico_yaw_offset():
    fields = {
        "smpl_joints": np.zeros((10, 24, 3), dtype=np.float32),
        "body_quat_w": np.tile(
            yaw_quaternion_wxyz(np.deg2rad(100.0)),
            (10, 1),
        ).astype(np.float32),
        "joint_pos": np.zeros((10, 29), dtype=np.float32),
    }
    reference = build_smpl_reference(
        fields,
        source_timestamp_s=1.0,
        sequence=1,
        stream_mode=1,
        active=True,
        planner=False,
        tracking_connected=True,
        tracking_frozen=False,
        tracking_age_s=0.0,
    )
    robot = yaw_quaternion_wxyz(np.deg2rad(5.0))
    tokenizer = build_smpl_tokenizer_from_reference(
        reference,
        robot,
        pico_yaw_offset_rad=np.deg2rad(-95.0),
    )
    orientation_start = 10 * 24 * 3
    np.testing.assert_allclose(
        tokenizer[orientation_start : orientation_start + 6],
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        atol=1.0e-6,
    )
