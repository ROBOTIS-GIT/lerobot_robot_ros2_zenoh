"""Configuration for the generic LeRobot ROS 2-over-Zenoh adapter."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("ros2_zenoh")
@dataclass
class ROS2ZenohConfig(RobotConfig):
    """Map ROS 2 JointState/JointTrajectory and image topics to LeRobot."""

    joint_states_topic: str = "/joint_states"
    joint_trajectory_topic: Union[str, Dict[str, str]] = (
        "/leader/joint_trajectory"
    )
    joint_state_timeout_s: float = 2.0
    require_all_joints: bool = False
    raise_on_camera_error: bool = False
    joint_names: List[str] = field(default_factory=list)
    observation_joint_names: Optional[List[str]] = None
    action_joint_names: Optional[List[str]] = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
