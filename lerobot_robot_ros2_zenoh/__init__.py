"""
LeRobot ROS2 Zenoh Robot Integration

A LeRobot-compatible robot interface that communicates via ROS2 topics using Zenoh.
"""

from importlib import import_module

# LeRobot plugin discovery otherwise imports every module in this package,
# including optional camera and keyboard adapters. Only these modules are
# required to register the camera-free A2 -> K1 teleoperation configuration.
__lerobot_plugin_modules__ = (
    "ai_sapiens_k1",
    "a2_joint_states_teleop",
    "ffw_bg2",
)


_LAZY_EXPORTS = {
    "ROS2ZenohConfig": (".config_ros2_zenoh", "ROS2ZenohConfig"),
    "ROS2Zenoh": (".ros2_zenoh", "ROS2Zenoh"),
    "ROS2CameraConfig": (".config_ros2_camera", "ROS2CameraConfig"),
    "ROS2Camera": (".camera_ros2", "ROS2Camera"),
    "FFWBG2FollowerAIConfig": (".config_ffw_bg2", "FFWBG2FollowerAIConfig"),
    "FFWBG2FollowerAI": (".ffw_bg2", "FFWBG2FollowerAI"),
    "AISapiensK1Config": (".config_ai_sapiens_k1", "AISapiensK1Config"),
    "AISapiensK1": (".ai_sapiens_k1", "AISapiensK1"),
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
