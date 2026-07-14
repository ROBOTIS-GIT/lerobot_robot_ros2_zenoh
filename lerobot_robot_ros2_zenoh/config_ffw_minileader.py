"""Configuration for the FFW A3 mini leader ROS 2 teleoperator."""

from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig


FFW_MINILEADER_JOINT_NAMES = [
    "arm_l_joint1",
    "arm_l_joint2",
    "arm_l_joint3",
    "arm_l_joint4",
    "arm_l_joint5",
    "arm_l_joint6",
    "arm_l_joint7",
    "gripper_l_joint1",
    "arm_r_joint1",
    "arm_r_joint2",
    "arm_r_joint3",
    "arm_r_joint4",
    "arm_r_joint5",
    "arm_r_joint6",
    "arm_r_joint7",
    "gripper_r_joint1",
]

FFW_MINILEADER_TO_K1 = {
    "arm_l_joint1": "left_shoulder_pitch_joint",
    "arm_l_joint2": "left_shoulder_roll_joint",
    "arm_l_joint3": "left_shoulder_yaw_joint",
    "arm_l_joint4": "left_elbow_joint",
    "arm_l_joint5": "left_wrist_roll_joint",
    "arm_r_joint1": "right_shoulder_pitch_joint",
    "arm_r_joint2": "right_shoulder_roll_joint",
    "arm_r_joint3": "right_shoulder_yaw_joint",
    "arm_r_joint4": "right_elbow_joint",
    "arm_r_joint5": "right_wrist_roll_joint",
}


@TeleoperatorConfig.register_subclass("ffw_minileader")
@dataclass
class FFWMiniLeaderConfig(TeleoperatorConfig):
    """Read A3 joint states and map them to K1 upper-body targets."""

    joint_states_topic: str = "/leader/joint_states"
    elbow_offset_deg: float = 90.0
    connect_timeout_s: float = 5.0
    joint_mapping: dict[str, str] = field(
        default_factory=lambda: FFW_MINILEADER_TO_K1.copy()
    )
