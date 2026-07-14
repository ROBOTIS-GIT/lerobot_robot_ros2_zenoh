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

# K1 ReadyPose upper-body targets from ai_sapiens_sim2real/config/k1_config.yaml.
FFW_MINILEADER_K1_TARGET_NEUTRALS = {
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.25,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.95,
    "left_wrist_roll_joint": 0.15,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.25,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.95,
    "right_wrist_roll_joint": -0.15,
}


@TeleoperatorConfig.register_subclass("ffw_minileader")
@dataclass
class FFWMiniLeaderConfig(TeleoperatorConfig):
    """Read the A3 leader from ROS 2 and map it to K1 upper-body targets."""

    joint_states_topic: str = "/leader/joint_states"
    domain_id: int = 0
    router_ip: str = "127.0.0.1"
    router_port: int = 7447
    connect_timeout_s: float = 5.0
    sample_timeout_s: float = 0.2
    use_first_sample_as_zero: bool = True
    joint_mapping: dict[str, str] = field(
        default_factory=lambda: FFW_MINILEADER_TO_K1.copy()
    )
    target_neutrals: dict[str, float] = field(
        default_factory=lambda: FFW_MINILEADER_K1_TARGET_NEUTRALS.copy()
    )
    joint_scales: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(FFW_MINILEADER_TO_K1, 1.0)
    )
    joint_offsets: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(FFW_MINILEADER_TO_K1, 0.0)
    )
