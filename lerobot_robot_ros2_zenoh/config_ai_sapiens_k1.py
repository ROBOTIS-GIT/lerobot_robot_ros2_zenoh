"""LeRobot-facing ROS 2 topic preset for the AI Sapiens K1 upper body."""

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig

from .config_ros2_camera import ROS2CameraConfig
from .config_ros2_zenoh import ROS2ZenohConfig


AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]


def _ai_sapiens_k1_default_cameras() -> dict[str, CameraConfig]:
    """Return the default K1-mounted RealSense color camera."""
    return {
        "k1_camera": ROS2CameraConfig(
            topic="/camera/camera/color/image_raw",
            fps=30,
            width=640,
            height=480,
            warmup_s=5.0,
        )
    }


@RobotConfig.register_subclass("ai_sapiens_k1")
@dataclass
class AISapiensK1Config(ROS2ZenohConfig):
    """K1 upper-body observation and standard ROS 2 trajectory command preset."""

    joint_states_topic: str = "/joint_states"
    joint_trajectory_topic: str = "/lerobot/k1/upper_body_command"
    joint_state_timeout_s: float = 5.0
    require_all_joints: bool = True
    raise_on_camera_error: bool = True
    joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES.copy()
    )
    cameras: dict[str, CameraConfig] = field(
        default_factory=_ai_sapiens_k1_default_cameras
    )
