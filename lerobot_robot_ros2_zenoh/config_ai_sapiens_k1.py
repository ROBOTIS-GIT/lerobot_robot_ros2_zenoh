"""Preset configuration for the AI Sapiens K1 humanoid."""

from dataclasses import dataclass, field

from lerobot.robots import RobotConfig

from .config_ros2_zenoh import ROS2ZenohConfig


AI_SAPIENS_K1_JOINT_COMMAND_TYPE = (
    "ai_sapiens_controller_msgs/msg/JointPositionGainsCommand"
)
AI_SAPIENS_K1_JOINT_COMMAND_DEFINITION = """\
std_msgs/Header header

float64[] positions
float64[] feedforward
float64[] kp
float64[] kd
"""

# Keep this order synchronized with ai_sapiens_sim2real/config/k1_config.yaml.
AI_SAPIENS_K1_DEFAULT_JOINT_NAMES = [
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

# Match the direct A3-to-K1 publisher for the 13 uncommanded lower-body and
# waist joints: their gains are zero. Upper-body gains remain the K1 ReadyPose
# values from ai_sapiens_sim2real/config/k1_config.yaml.
AI_SAPIENS_K1_DEFAULT_KP = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
    40.0,
]
AI_SAPIENS_K1_DEFAULT_KD = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
    10.0,
]


@RobotConfig.register_subclass("ai_sapiens_k1")
@dataclass
class AISapiensK1Config(ROS2ZenohConfig):
    """Direct 23-DoF K1 state and position-gains command configuration.

    Commands are published in the controller joint order. This directly drives
    the K1 joint-group position controller and therefore bypasses the
    ``ai_sapiens_sim2real`` state machine.
    """

    joint_states_topic: str = "/joint_states"
    joint_command_topic: str = "/joint_group_position_controller/commands"
    joint_command_message_type: str = AI_SAPIENS_K1_JOINT_COMMAND_TYPE
    joint_command_message_definition: str = AI_SAPIENS_K1_JOINT_COMMAND_DEFINITION
    joint_kp: list[float] = field(
        default_factory=lambda: AI_SAPIENS_K1_DEFAULT_KP.copy()
    )
    joint_kd: list[float] = field(
        default_factory=lambda: AI_SAPIENS_K1_DEFAULT_KD.copy()
    )
    joint_feedforward: float = 0.0
    hold_uncommanded_joints: bool = True
    partial_action_timeout_s: float = 2.0
    joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_DEFAULT_JOINT_NAMES.copy()
    )
    domain_id: int = 0
    router_ip: str = "127.0.0.1"
    router_port: int = 7447
