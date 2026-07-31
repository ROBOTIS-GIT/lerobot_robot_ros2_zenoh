"""
LeRobot ROS2 Zenoh Robot Integration

A LeRobot-compatible robot interface that communicates via ROS2 topics using Zenoh.
"""

from importlib import import_module

# Older Accelerate releases still reference the NumPy 1.x compatibility
# location. Restore the alias before LeRobot imports Accelerate.
try:
    import numpy.core.multiarray as _numpy_multiarray
    import numpy._core as _numpy_core

    if not hasattr(_numpy_core, "multiarray"):
        _numpy_core.multiarray = _numpy_multiarray
except (AttributeError, ImportError):
    pass

# Import K1 configs eagerly so current LeRobot plugin discovery registers them.
from .config_ai_sapiens_k1 import AISapiensK1Config
from .config_ai_sapiens_k1_wbc import (
    AISapiensK1WBCConfig,
    AISapiensK1WBCLatentConfig,
)
from .config_ros2_zenoh import ROS2ZenohConfig
from .float32_multi_array_teleop import Float32MultiArrayTeleopConfig
from .k1_wbc_motion_token_teleop import K1WBCMotionTokenTeleopConfig
from .pico_smpl_teleop import PicoSMPLTeleopConfig


_LAZY_EXPORTS = {
    "ROS2Zenoh": (".ros2_zenoh", "ROS2Zenoh"),
    "ROS2CameraConfig": (".config_ros2_camera", "ROS2CameraConfig"),
    "ROS2Camera": (".camera_ros2", "ROS2Camera"),
    "FFWBG2FollowerAIConfig": (".config_ffw_bg2", "FFWBG2FollowerAIConfig"),
    "AISapiensK1": (".ai_sapiens_k1", "AISapiensK1"),
    "AISapiensK1WBC": (".ai_sapiens_k1_wbc", "AISapiensK1WBC"),
    "AISapiensK1WBCLatent": (
        ".ai_sapiens_k1_wbc",
        "AISapiensK1WBCLatent",
    ),
    "Float32MultiArrayTeleop": (
        ".float32_multi_array_teleop",
        "Float32MultiArrayTeleop",
    ),
    "K1WBCMotionTokenTeleop": (
        ".k1_wbc_motion_token_teleop",
        "K1WBCMotionTokenTeleop",
    ),
    "PicoSMPLTeleop": (".pico_smpl_teleop", "PicoSMPLTeleop"),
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
    "ROS2ZenohConfig",
    "AISapiensK1Config",
    "AISapiensK1WBCConfig",
    "AISapiensK1WBCLatentConfig",
    "Float32MultiArrayTeleopConfig",
    "K1WBCMotionTokenTeleopConfig",
    "PicoSMPLTeleopConfig",
    *_LAZY_EXPORTS,
]


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
