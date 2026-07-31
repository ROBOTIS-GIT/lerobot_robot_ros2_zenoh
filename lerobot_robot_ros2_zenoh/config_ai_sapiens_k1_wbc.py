"""LeRobot presets for K1 GR00T-WBC SMPL and latent inputs."""

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig

from .config_ai_sapiens_k1 import (
    _ai_sapiens_k1_default_cameras,
)
from .config_ros2_zenoh import ROS2ZenohConfig
from .k1_wbc_constants import SMPL_REFERENCE_ACTION_NAMES


AI_SAPIENS_K1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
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

AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES = [
    f"motion_token.{index:02d}" for index in range(64)
]
AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES = list(
    SMPL_REFERENCE_ACTION_NAMES
)


@RobotConfig.register_subclass("ai_sapiens_k1_wbc")
@dataclass
class AISapiensK1WBCConfig(ROS2ZenohConfig):
    """Connect LeRobot to the K1 WBC token server."""

    joint_states_topic: str = "/joint_states"
    action_transport: str = "float64_multi_array"
    publish_actions: bool = True
    float32_multi_array_topic: str = "/lerobot/k1/action"
    float64_multi_array_topic: str = "/lerobot/k1/smpl_reference"
    vector_action_names: list[str] = field(
        default_factory=lambda: (
            AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES.copy()
        )
    )
    server_status_topic: str = "/lerobot/k1/status"
    server_connect_timeout_s: float = 5.0
    server_status_timeout_s: float = 0.5
    require_server_status: bool = True
    expected_model_step: int = 110000
    expected_input_source: str = "smpl"
    enable_service: str = "/lerobot/k1/enable"
    reset_fault_service: str = "/lerobot/k1/reset_fault"
    service_timeout_s: float = 2.0
    joint_state_timeout_s: float = 0.5
    require_all_joints: bool = True
    raise_on_camera_error: bool = True
    joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_JOINT_NAMES.copy()
    )
    observation_joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_JOINT_NAMES.copy()
    )
    observation_joint_fields: list[str] = field(
        default_factory=lambda: ["pos", "vel"]
    )
    cameras: dict[str, CameraConfig] = field(
        default_factory=_ai_sapiens_k1_default_cameras
    )


@RobotConfig.register_subclass("ai_sapiens_k1_wbc_latent")
@dataclass
class AISapiensK1WBCLatentConfig(AISapiensK1WBCConfig):
    """Connect a VLA latent-action client to the common K1 decoder."""

    action_transport: str = "float32_multi_array"
    vector_action_names: list[str] = field(
        default_factory=lambda: (
            AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES.copy()
        )
    )
    expected_input_source: str = "vla"
