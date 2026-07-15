from types import SimpleNamespace

import numpy as np
import pytest
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features

from lerobot_robot_ros2_zenoh.camera_ros2 import ROS2Camera
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1 import (
    AI_SAPIENS_K1_DEFAULT_JOINT_NAMES,
    AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
    AISapiensK1Config,
)
from lerobot_robot_ros2_zenoh.config_ros2_camera import ROS2CameraConfig
from lerobot_robot_ros2_zenoh.ros2_zenoh import ROS2Zenoh


def make_robot(feature_joint_scope: str = "all") -> ROS2Zenoh:
    return ROS2Zenoh(
        AISapiensK1Config(
            id="test",
            feature_joint_scope=feature_joint_scope,
        )
    )


def test_k1_act_dataset_schema() -> None:
    robot = make_robot()

    observation = hw_to_dataset_features(
        robot.observation_features, "observation", use_video=True
    )
    action = hw_to_dataset_features(
        robot.action_features, "action", use_video=True
    )

    assert observation["observation.state"]["shape"] == (23,)
    assert observation["observation.images.k1_camera"]["shape"] == (
        480,
        640,
        3,
    )
    assert observation["observation.images.k1_camera"]["dtype"] == "video"
    assert action["action"]["shape"] == (23,)


def test_k1_upper_body_act_dataset_schema() -> None:
    robot = make_robot("upper_body")

    observation = hw_to_dataset_features(
        robot.observation_features, "observation", use_video=True
    )
    action = hw_to_dataset_features(
        robot.action_features, "action", use_video=True
    )
    expected_names = [
        f"{joint}.pos" for joint in AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
    ]

    assert observation["observation.state"]["shape"] == (10,)
    assert observation["observation.state"]["names"] == expected_names
    assert observation["observation.images.k1_camera"]["shape"] == (
        480,
        640,
        3,
    )
    assert action["action"]["shape"] == (10,)
    assert action["action"]["names"] == expected_names


def test_k1_upper_body_action_expands_to_full_controller_command() -> None:
    robot = make_robot("upper_body")
    robot._connected = True
    robot._latest_joint_state = {
        joint: float(index)
        for index, joint in enumerate(AI_SAPIENS_K1_DEFAULT_JOINT_NAMES)
    }
    published: dict = {}
    topic = robot.config.joint_command_topic
    robot._joint_trajectory_publishers[topic] = SimpleNamespace(
        publish=lambda **kwargs: published.update(kwargs)
    )
    upper_action = {
        f"{joint}.pos": 100.0 + index
        for index, joint in enumerate(AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES)
    }

    sent_action = robot.send_action(upper_action)
    action_features = hw_to_dataset_features(
        robot.action_features, "action", use_video=True
    )
    action_frame = build_dataset_frame(
        action_features,
        sent_action,
        prefix="action",
    )

    assert len(sent_action) == 23
    assert action_frame["action"].shape == (10,)
    assert action_frame["action"].tolist() == [
        100.0 + index for index in range(10)
    ]
    assert published["positions"].shape == (23,)
    assert published["kp"].shape == (23,)
    assert published["kd"].shape == (23,)
    assert published["positions"][:13].tolist() == [
        float(index) for index in range(13)
    ]
    assert published["positions"][13:].tolist() == [
        100.0 + index for index in range(10)
    ]


def test_k1_rejects_unknown_feature_joint_scope() -> None:
    with pytest.raises(ValueError, match="feature_joint_scope"):
        AISapiensK1Config(id="test", feature_joint_scope="arms")


def test_k1_observation_rejects_missing_joint() -> None:
    robot = make_robot()
    robot._connected = True
    robot._latest_joint_state = {
        joint: 0.0 for joint in AI_SAPIENS_K1_DEFAULT_JOINT_NAMES[:-1]
    }

    with pytest.raises(RuntimeError, match="missing configured joints"):
        robot.get_observation()


def test_k1_observation_rejects_camera_failure() -> None:
    robot = make_robot()
    robot._connected = True
    robot._latest_joint_state = {
        joint: 0.0 for joint in AI_SAPIENS_K1_DEFAULT_JOINT_NAMES
    }
    robot.cameras["k1_camera"] = SimpleNamespace(
        async_read=lambda: (_ for _ in ()).throw(TimeoutError("no frame"))
    )

    with pytest.raises(RuntimeError, match="required camera"):
        robot.get_observation()


def test_raw_rgb_camera_decoding_respects_row_padding() -> None:
    config = ROS2CameraConfig(
        topic="/camera/image_raw",
        fps=30,
        width=2,
        height=1,
    )
    camera = ROS2Camera(config)
    camera._connected = True
    camera._subscriber = SimpleNamespace()
    pixels = bytes([1, 2, 3, 4, 5, 6, 99, 99])
    message = SimpleNamespace(
        data=pixels,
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
            topic="/camera/image_raw",
            fps=30,
            width=2,
            height=2,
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
