"""Concrete LeRobot device for the FFW BG2 follower preset."""

from .config_ffw_bg2 import FFWBG2FollowerAIConfig
from .ros2_zenoh import ROS2Zenoh


class FFWBG2FollowerAI(ROS2Zenoh):
    """FFW BG2 adapter using the generic ROS 2-over-Zenoh transport."""

    config_class = FFWBG2FollowerAIConfig
    name = "ffw_bg2_follower_ai"
