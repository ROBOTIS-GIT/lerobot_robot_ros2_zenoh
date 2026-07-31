"""Configuration for the generic LeRobot ROS 2-over-Zenoh adapter."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("ros2_zenoh")
@dataclass
class ROS2ZenohConfig(RobotConfig):
    """Map ROS 2 JointState/JointTrajectory and image topics to LeRobot."""

    domain_id: int = 30
    router_ip: str = "127.0.0.1"
    router_port: int = 7447
    joint_states_topic: str = "/joint_states"
    joint_trajectory_topic: Union[str, Dict[str, str]] = (
        "/leader/joint_trajectory"
    )
    action_transport: str = "joint_trajectory"
    publish_actions: bool = True
    float32_multi_array_topic: str = ""
    float64_multi_array_topic: str = ""
    vector_action_names: List[str] = field(default_factory=list)
    joint_state_timeout_s: float = 2.0
    require_all_joints: bool = False
    raise_on_camera_error: bool = False
    joint_names: List[str] = field(default_factory=list)
    observation_joint_names: Optional[List[str]] = None
    observation_joint_fields: List[str] = field(default_factory=lambda: ["pos"])
    action_joint_names: Optional[List[str]] = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
