import time
import math
from types import SimpleNamespace

import pytest

from lerobot_robot_ros2_zenoh.a2_joint_states_teleop import (
    A2JointStatesTeleop,
    A2JointStatesTeleopConfig,
)
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1 import (
    AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
)
from lerobot_robot_ros2_zenoh.joint_states_teleop import (
    JointStatesTeleop,
    JointStatesTeleopConfig,
)


def make_connected_teleop() -> JointStatesTeleop:
    teleop = JointStatesTeleop(
        JointStatesTeleopConfig(
            id="test",
            joint_states_topic="/leader/k1_upper_body_action",
            joint_names=AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
        )
    )
    teleop._connected = True
    return teleop


def test_get_action_returns_final_ros_topic_values_unchanged() -> None:
    teleop = make_connected_teleop()
    expected_positions = {
        joint: -0.75 + index * 0.2
        for index, joint in enumerate(AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES)
    }
    teleop._joint_state_callback(
        SimpleNamespace(
            name=list(expected_positions),
            position=list(expected_positions.values()),
        )
    )

    assert teleop.get_action() == pytest.approx(
        {f"{joint}.pos": position for joint, position in expected_positions.items()}
    )


def test_incomplete_action_message_is_ignored() -> None:
    teleop = make_connected_teleop()
    complete = dict.fromkeys(AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES, 0.25)
    teleop._joint_state_callback(
        SimpleNamespace(name=list(complete), position=list(complete.values()))
    )
    sample_time = teleop._latest_sample_time

    teleop._joint_state_callback(
        SimpleNamespace(
            name=AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES[:-1],
            position=[10.0] * 9,
        )
    )

    assert teleop._latest_sample_time == sample_time
    assert teleop.get_action()["left_shoulder_pitch_joint.pos"] == 0.25


def test_get_action_reuses_latest_complete_sample_regardless_of_age() -> None:
    teleop = make_connected_teleop()
    teleop._latest_positions = dict.fromkeys(AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES, 0.5)
    teleop._latest_sample_time = time.monotonic() - 10.0

    action = teleop.get_action()

    assert set(action) == {
        f"{joint}.pos" for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    }
    assert set(action.values()) == {0.5}


def test_a2_preset_uses_generic_joint_state_implementation() -> None:
    config = A2JointStatesTeleopConfig(id="a2")
    teleop = A2JointStatesTeleop(config)

    assert isinstance(teleop, JointStatesTeleop)
    assert teleop.config.joint_states_topic == "/leader/joint_states"
    assert teleop.config.joint_names == AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES


def test_a2_preset_maps_raw_leader_joints_without_start_ramp() -> None:
    teleop = A2JointStatesTeleop(A2JointStatesTeleopConfig(id="a2"))
    teleop._connected = True
    source_names = [
        "arm_l_joint1",
        "arm_l_joint2",
        "arm_l_joint3",
        "arm_l_joint4",
        "arm_l_joint5",
        "arm_r_joint1",
        "arm_r_joint2",
        "arm_r_joint3",
        "arm_r_joint4",
        "arm_r_joint5",
    ]
    teleop._joint_state_callback(
        SimpleNamespace(name=source_names, position=[0.1 * i for i in range(10)])
    )

    action = teleop.get_action()
    assert action["left_shoulder_pitch_joint.pos"] == pytest.approx(0.0)
    assert action["left_elbow_joint.pos"] == pytest.approx(0.3 + math.pi / 2)
    assert action["left_wrist_roll_joint.pos"] == pytest.approx(-0.4)
    assert action["right_elbow_joint.pos"] == pytest.approx(0.8 + math.pi / 2)
    assert action["right_wrist_roll_joint.pos"] == pytest.approx(-0.9)
