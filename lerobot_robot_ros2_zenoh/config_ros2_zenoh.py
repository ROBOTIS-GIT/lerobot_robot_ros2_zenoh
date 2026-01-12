"""
Configuration class for ROS2 Zenoh robot integration.
"""
from dataclasses import dataclass, field
from typing import List

from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("ros2_zenoh")
@dataclass
class ROS2ZenohConfig(RobotConfig):
    """
    Configuration for ROS2 Zenoh robot integration.

    Args:
        joint_states_topic: ROS2 topic to subscribe to for joint states (default: "/joint_states")
        joint_trajectory_topic: ROS2 topic to publish joint trajectory commands (default: "/arm_controller/joint_trajectory")
        joint_names: List of joint names in the order expected by the robot
        domain_id: ROS2 domain ID (default: 0)
        router_ip: Zenoh router IP address (default: "127.0.0.1")
        router_port: Zenoh router port (default: 7447)
    """
    joint_states_topic: str = "/joint_states"
    joint_trajectory_topic: str = "/leader/joint_trajectory"
    joint_names: List[str] = field(default_factory=list)
    domain_id: int = 30
    router_ip: str = "127.0.0.1"
    router_port: int = 7447
