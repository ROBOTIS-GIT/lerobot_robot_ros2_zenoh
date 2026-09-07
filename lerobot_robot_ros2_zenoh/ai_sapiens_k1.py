"""Concrete LeRobot device for the AI Sapiens K1 preset."""

from .config_ai_sapiens_k1 import AISapiensK1Config
from .ros2_zenoh import ROS2Zenoh


class AISapiensK1(ROS2Zenoh):
    """K1 upper-body adapter using the generic ROS 2-over-Zenoh transport."""

    config_class = AISapiensK1Config
    name = "ai_sapiens_k1"
