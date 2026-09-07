"""Smoke tests for the module loading performed by LeRobot plugin discovery."""

import importlib
import pkgutil

import lerobot_robot_ros2_zenoh
from lerobot.robots.utils import make_robot_from_config

from lerobot_robot_ros2_zenoh.ai_sapiens_k1 import AISapiensK1
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1 import AISapiensK1Config
from lerobot_robot_ros2_zenoh.config_ffw_bg2 import FFWBG2FollowerAIConfig
from lerobot_robot_ros2_zenoh.ffw_bg2 import FFWBG2FollowerAI
from lerobot_robot_ros2_zenoh.ros2_zenoh import ROS2Zenoh


def test_every_plugin_module_imports() -> None:
    module_names = [
        module.name
        for module in pkgutil.iter_modules(
            lerobot_robot_ros2_zenoh.__path__,
            f"{lerobot_robot_ros2_zenoh.__name__}.",
        )
    ]

    for module_name in module_names:
        importlib.import_module(module_name)


def test_k1_preset_resolves_to_concrete_device(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ROS2Zenoh, "_load_message_types", lambda _self: None)

    robot = make_robot_from_config(
        AISapiensK1Config(
            id="factory_test",
            calibration_dir=tmp_path,
            cameras={},
        )
    )

    assert isinstance(robot, AISapiensK1)
    assert robot.name == "ai_sapiens_k1"
    assert robot.config_class is AISapiensK1Config


def test_ffw_bg2_preset_resolves_to_concrete_device(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ROS2Zenoh, "_load_message_types", lambda _self: None)

    robot = make_robot_from_config(
        FFWBG2FollowerAIConfig(
            id="factory_test",
            calibration_dir=tmp_path,
            cameras={},
        )
    )

    assert isinstance(robot, FFWBG2FollowerAI)
    assert robot.name == "ffw_bg2_follower_ai"
    assert robot.config_class is FFWBG2FollowerAIConfig
