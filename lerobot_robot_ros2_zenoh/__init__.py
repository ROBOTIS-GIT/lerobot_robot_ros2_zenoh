"""
LeRobot ROS2 Zenoh Robot Integration

A LeRobot-compatible robot interface that communicates via ROS2 topics using Zenoh.
"""

from importlib import import_module


_LAZY_EXPORTS = {
    "ROS2ZenohConfig": (".config_ros2_zenoh", "ROS2ZenohConfig"),
    "ROS2Zenoh": (".ros2_zenoh", "ROS2Zenoh"),
    "ROS2CameraConfig": (".config_ros2_camera", "ROS2CameraConfig"),
    "ROS2Camera": (".camera_ros2", "ROS2Camera"),
    "FFWBG2FollowerAIConfig": (".config_ffw_bg2", "FFWBG2FollowerAIConfig"),
    "AISapiensK1Config": (".config_ai_sapiens_k1", "AISapiensK1Config"),
    "A2JointStatesTeleopConfig": (
        ".a2_joint_states_teleop",
        "A2JointStatesTeleopConfig",
    ),
    "A2JointStatesTeleop": (
        ".a2_joint_states_teleop",
        "A2JointStatesTeleop",
    ),
    "JointStatesTeleopConfig": (
        ".joint_states_teleop",
        "JointStatesTeleopConfig",
    ),
    "JointStatesTeleop": (".joint_states_teleop", "JointStatesTeleop"),
    "KeyboardJointTeleopConfig": (
        ".keyboard_joint_teleop",
        "KeyboardJointTeleopConfig",
    ),
    "KeyboardJointTeleop": (".keyboard_joint_teleop", "KeyboardJointTeleop"),
}


__all__ = [
    *_LAZY_EXPORTS,
]


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
