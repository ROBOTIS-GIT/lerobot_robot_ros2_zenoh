"""LeRobot device class for the existing AI Sapiens K1 preset."""

from .config_ai_sapiens_k1 import AISapiensK1Config
from .ros2_zenoh import ROS2Zenoh


class AISapiensK1(ROS2Zenoh):
    """Use the generic ROS 2-over-Zenoh adapter with the K1 preset."""

    config_class = AISapiensK1Config
    name = "ai_sapiens_k1"
