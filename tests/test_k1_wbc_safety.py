import math

from lerobot_robot_ros2_zenoh.k1_wbc_safety import (
    CommandData,
    CommandValidator,
    K1_JOINT_NAMES,
    K1_SAFE_DAMPING,
)

READY_POSE = (
    -0.18,
    0.0,
    0.0,
    0.36,
    -0.18,
    0.0,
    -0.18,
    0.0,
    0.0,
    0.36,
    -0.18,
    0.0,
    0.0,
    0.2,
    0.25,
    0.0,
    0.95,
    0.15,
    0.2,
    -0.25,
    0.0,
    0.95,
    -0.15,
)

KP = (
    120.0,
    120.0,
    120.0,
    200.0,
    20.0,
    20.0,
    120.0,
    120.0,
    120.0,
    200.0,
    20.0,
    20.0,
    120.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
)

KD = (
    3.0,
    3.0,
    3.0,
    5.0,
    2.0,
    2.0,
    3.0,
    3.0,
    3.0,
    5.0,
    2.0,
    2.0,
    3.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
    2.0,
)


def make_command(**overrides):
    values = {
        "positions": READY_POSE,
        "feedforward": (0.0,) * len(K1_JOINT_NAMES),
        "kp": KP,
        "kd": KD,
    }
    values.update(overrides)
    return CommandData.from_sequences(**values)


def test_valid_command_matches_k1_contract():
    validator = CommandValidator()
    command = make_command()
    assert validator.validate(command, READY_POSE, (0.0,) * 23, arming=True) is None


def test_rejects_wrong_array_length():
    validator = CommandValidator()
    command = make_command(kd=KD[:-1])
    assert "kd length" in validator.validate_shape_and_values(command)


def test_rejects_non_finite_value():
    validator = CommandValidator()
    positions = list(READY_POSE)
    positions[0] = math.nan
    error = validator.validate_shape_and_values(make_command(positions=positions))
    assert "non-finite" in error


def test_rejects_position_outside_urdf_limit():
    validator = CommandValidator()
    positions = list(READY_POSE)
    positions[3] = -0.1
    error = validator.validate_shape_and_values(make_command(positions=positions))
    assert "left_knee_joint position" in error


def test_rejects_gain_above_cap():
    validator = CommandValidator()
    kp = list(KP)
    kp[0] = 251.0
    error = validator.validate_shape_and_values(make_command(kp=kp))
    assert "left_hip_pitch_joint kp" in error


def test_rejects_large_arming_pose_error():
    validator = CommandValidator(max_arm_position_error=0.35)
    measured = list(READY_POSE)
    measured[0] += 0.4
    error = validator.validate(
        make_command(),
        measured,
        (0.0,) * 23,
        arming=True,
    )
    assert "arming position error" in error


def test_rejects_estimated_effort_above_urdf_limit():
    validator = CommandValidator()
    measured = list(READY_POSE)
    measured[3] -= 0.6
    error = validator.validate(
        make_command(),
        measured,
        (0.0,) * 23,
        arming=False,
    )
    assert "estimated effort" in error


def test_safe_damping_holds_measured_pose():
    command = CommandValidator.make_safe_damping(READY_POSE)
    assert command.positions == READY_POSE
    assert command.feedforward == (0.0,) * 23
    assert command.kp == (0.0,) * 23
    assert command.kd == K1_SAFE_DAMPING


def test_collects_all_arming_failures_in_joint_order():
    validator = CommandValidator(max_arm_position_error=0.35)
    measured = list(READY_POSE)
    measured[0] += 0.4
    measured[13] -= 0.4
    errors = validator.validate_against_state_all(
        make_command(),
        measured,
        (0.0,) * 23,
        arming=True,
    )
    position_errors = [error for error in errors if "arming position error" in error]
    assert len(position_errors) == 2
    assert position_errors[0].startswith("left_hip_pitch_joint")
    assert position_errors[1].startswith("left_shoulder_pitch_joint")
