import math
import time

import pytest

from lerobot_robot_ros2_zenoh.config_ffw_minileader import FFWMiniLeaderConfig
from lerobot_robot_ros2_zenoh.ffw_minileader import FFWMiniLeader


def make_connected_leader(elbow_offset_deg: float = 90.0) -> FFWMiniLeader:
    leader = FFWMiniLeader(
        FFWMiniLeaderConfig(id="test", elbow_offset_deg=elbow_offset_deg)
    )
    leader._connected = True
    return leader


def test_get_action_adds_90_degree_offset_only_to_elbows() -> None:
    leader = make_connected_leader()
    source_positions = {
        source_joint: -0.75 + index * 0.2
        for index, source_joint in enumerate(leader.config.joint_mapping)
    }
    leader._latest_positions = source_positions
    leader._latest_sample_time = time.monotonic()

    action = leader.get_action()

    expected = {
        f"{target_joint}.pos": source_positions[source_joint]
        + (
            math.pi / 2.0
            if target_joint in {"left_elbow_joint", "right_elbow_joint"}
            else 0.0
        )
        for source_joint, target_joint in leader.config.joint_mapping.items()
    }
    assert action == pytest.approx(expected)


def test_get_action_uses_configured_elbow_offset() -> None:
    leader = make_connected_leader(elbow_offset_deg=-30.0)
    leader._latest_positions = dict.fromkeys(leader.config.joint_mapping, 0.25)
    leader._latest_sample_time = time.monotonic()

    action = leader.get_action()

    assert action["left_elbow_joint.pos"] == pytest.approx(
        0.25 - math.pi / 6.0
    )
    assert action["right_elbow_joint.pos"] == pytest.approx(
        0.25 - math.pi / 6.0
    )
    assert action["left_shoulder_pitch_joint.pos"] == pytest.approx(0.25)


def test_get_action_reuses_latest_joint_state_regardless_of_age() -> None:
    leader = make_connected_leader()
    leader._latest_positions = dict.fromkeys(leader.config.joint_mapping, 0.0)
    leader._latest_sample_time = time.monotonic() - 10.0

    action = leader.get_action()

    assert action["left_shoulder_pitch_joint.pos"] == pytest.approx(0.0)
    assert action["left_elbow_joint.pos"] == pytest.approx(math.pi / 2.0)
