from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_robot_ros2_zenoh.ai_sapiens_k1_wbc import AISapiensK1WBC
from lerobot_robot_ros2_zenoh.camera_ros2 import ROS2Camera
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1 import (
    AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
    AISapiensK1Config,
)
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1_wbc import (
    AI_SAPIENS_K1_JOINT_NAMES,
    AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES,
    AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES,
    AISapiensK1WBCConfig,
    AISapiensK1WBCLatentConfig,
)
from lerobot_robot_ros2_zenoh.config_ros2_camera import ROS2CameraConfig
from lerobot_robot_ros2_zenoh.ros2_zenoh import ROS2Zenoh


def make_robot() -> ROS2Zenoh:
    return ROS2Zenoh(AISapiensK1Config(id="test"))


def test_k1_upper_body_act_dataset_schema() -> None:
    robot = make_robot()
    expected_names = [
        f"{joint}.pos" for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    ]

    assert list(robot._motors_ft) == expected_names
    assert robot._cameras_ft["k1_camera"] == (480, 640, 3)
    assert list(robot.action_features) == expected_names


def test_k1_wbc_dataset_schema_is_separate_from_legacy_schema() -> None:
    robot = ROS2Zenoh(AISapiensK1WBCConfig(id="test_wbc"))
    expected_positions = [
        f"{joint}.pos" for joint in AI_SAPIENS_K1_JOINT_NAMES
    ]
    expected_velocities = [
        f"{joint}.vel" for joint in AI_SAPIENS_K1_JOINT_NAMES
    ]

    assert list(robot._motors_ft) == expected_positions + expected_velocities
    assert list(robot.action_features) == (
        AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
    )
    assert (
        robot.config.float64_multi_array_topic
        == "/lerobot/k1/smpl_reference"
    )


def test_k1_wbc_smpl_reference_is_published_unchanged() -> None:
    robot = ROS2Zenoh(
        AISapiensK1WBCConfig(id="test_wbc", publish_actions=True)
    )
    robot._connected = True
    published: dict = {}
    robot._vector_action_publisher = SimpleNamespace(
        publish=lambda **kwargs: published.update(kwargs)
    )
    source_action = {
        name: -1.0 + index / 1000.0
        for index, name in enumerate(
            AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
        )
    }

    sent_action = robot.send_action(source_action)

    assert sent_action == source_action
    assert published["data"].dtype == np.float64
    assert published["data"].tolist() == pytest.approx(
        list(source_action.values())
    )


def test_k1_wbc_latent_profile_uses_64d_float32_action() -> None:
    robot = ROS2Zenoh(
        AISapiensK1WBCLatentConfig(
            id="test_wbc_latent",
            publish_actions=True,
        )
    )
    robot._connected = True
    published: dict = {}
    robot._vector_action_publisher = SimpleNamespace(
        publish=lambda **kwargs: published.update(kwargs)
    )
    source_action = {
        name: index / 100.0
        for index, name in enumerate(
            AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES
        )
    }

    sent_action = robot.send_action(source_action)

    assert sent_action == source_action
    assert robot.config.expected_input_source == "vla"
    assert robot.config.float32_multi_array_topic == "/lerobot/k1/action"
    assert published["data"].dtype == np.float32
    assert published["data"].tolist() == pytest.approx(
        list(source_action.values())
    )


def test_k1_wbc_client_requires_fresh_server_status() -> None:
    robot = AISapiensK1WBC(
        AISapiensK1WBCConfig(id="test_wbc", cameras={})
    )
    robot._connected = True
    robot._vector_action_publisher = SimpleNamespace(publish=lambda **_: None)
    action = {
        name: 0.0
        for name in AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
    }

    with pytest.raises(RuntimeError, match="No K1 LeRobot server status"):
        robot.send_action(action)

    robot._server_status_callback(
        SimpleNamespace(
            data=(
                '{"state":"DISARMED","fault_latched":false,'
                '"model_step":110000,"input_source":"smpl"}'
            )
        )
    )
    assert robot.send_action(action) == action


def test_k1_wbc_profile_publishes_to_server_by_default() -> None:
    robot = ROS2Zenoh(AISapiensK1WBCConfig(id="test_wbc"))
    robot._connected = True
    published: dict = {}
    robot._vector_action_publisher = SimpleNamespace(
        publish=lambda **kwargs: published.update(kwargs)
    )
    source_action = {
        name: 0.0
        for name in AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
    }

    assert robot.send_action(source_action) == source_action
    assert published["data"].tolist() == [0.0] * 789


def test_k1_action_is_published_and_recorded_unchanged() -> None:
    robot = make_robot()
    robot._connected = True
    published: dict = {}
    topic = robot.config.joint_trajectory_topic
    robot._joint_trajectory_publishers[topic] = SimpleNamespace(
        publish=lambda **kwargs: published.update(kwargs)
    )
    source_action = {
        f"{joint}.pos": 100.0 + index
        for index, joint in enumerate(
            AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
        )
    }

    sent_action = robot.send_action(source_action)

    assert sent_action == source_action
    assert published["joint_names"] == AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    assert published["points"][0].positions.tolist() == [
        100.0 + index for index in range(10)
    ]


def test_k1_action_rejects_missing_joint() -> None:
    robot = make_robot()
    robot._connected = True
    action = {
        f"{joint}.pos": 0.0
        for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES[:-1]
    }

    with pytest.raises(ValueError, match="missing required keys"):
        robot.send_action(action)


def test_k1_joint_state_callback_merges_partial_messages() -> None:
    robot = make_robot()
    joints = AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    robot._joint_state_callback(
        SimpleNamespace(name=joints[:5], position=[float(i) for i in range(5)])
    )
    robot._joint_state_callback(
        SimpleNamespace(
            name=joints[5:], position=[float(i) for i in range(5, 10)]
        )
    )

    assert robot._latest_joint_state == {
        joint: float(index) for index, joint in enumerate(joints)
    }


def test_k1_wbc_joint_state_callback_collects_position_and_velocity() -> None:
    robot = ROS2Zenoh(AISapiensK1WBCConfig(id="test_wbc"))
    joints = AI_SAPIENS_K1_JOINT_NAMES
    robot._joint_state_callback(
        SimpleNamespace(
            name=joints,
            position=[float(index) for index in range(len(joints))],
            velocity=[float(index) * 0.1 for index in range(len(joints))],
            effort=[],
        )
    )

    assert robot._latest_joint_state == {
        joint: float(index) for index, joint in enumerate(joints)
    }
    assert robot._latest_joint_velocity == {
        joint: pytest.approx(float(index) * 0.1)
        for index, joint in enumerate(joints)
    }


def test_k1_observation_rejects_missing_joint() -> None:
    robot = make_robot()
    robot._connected = True
    robot._latest_joint_state = {
        joint: 0.0
        for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES[:-1]
    }

    with pytest.raises(RuntimeError, match="missing joints"):
        robot.get_observation()


def test_k1_observation_rejects_camera_failure() -> None:
    robot = make_robot()
    robot._connected = True
    robot._latest_joint_state = {
        joint: 0.0 for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    }
    robot.cameras["k1_camera"] = SimpleNamespace(
        async_read=lambda: (_ for _ in ()).throw(TimeoutError("no frame"))
    )

    with pytest.raises(RuntimeError, match="required camera"):
        robot.get_observation()


def test_raw_rgb_camera_decoding_respects_row_padding() -> None:
    config = ROS2CameraConfig(
        topic="/camera/image_raw", fps=30, width=2, height=1
    )
    camera = ROS2Camera(config)
    camera._connected = True
    camera._subscriber = SimpleNamespace()
    message = SimpleNamespace(
        data=bytes([1, 2, 3, 4, 5, 6, 99, 99]),
        encoding="rgb8",
        height=1,
        width=2,
        step=8,
    )

    camera._image_callback(message)
    frame = camera.async_read(timeout_ms=1)

    assert frame.dtype == np.uint8
    assert frame.shape == (1, 2, 3)
    assert frame.tolist() == [[[1, 2, 3], [4, 5, 6]]]


def test_camera_rejects_frame_with_wrong_configured_shape() -> None:
    camera = ROS2Camera(
        ROS2CameraConfig(
            topic="/camera/image_raw", fps=30, width=2, height=2
        )
    )
    message = SimpleNamespace(
        data=bytes([0, 0, 0, 0, 0, 0]),
        encoding="rgb8",
        height=1,
        width=2,
        step=6,
    )

    camera._image_callback(message)

    assert not camera._new_frame_event.is_set()
    assert "height" in camera._last_frame_error
