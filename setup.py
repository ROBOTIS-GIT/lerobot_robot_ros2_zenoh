"""
Setup script for lerobot-robot-ros2-zenoh package.
"""
from setuptools import setup, find_packages

setup(
    name="lerobot_robot_ros2_zenoh",
    version="0.1.0",
    description="LeRobot integration for ROS2 robots via Zenoh",
    author="Woojin Wie",
    author_email="wwj@robotis.com",
    packages=find_packages(),
    install_requires=[
        "lerobot",
        "zenoh-ros2-sdk",
    ],
    entry_points={
        "console_scripts": [
            "lerobot-test-joint-states-teleop=lerobot_robot_ros2_zenoh.test_joint_states_teleop:main",
            "lerobot-check-k1-recording=lerobot_robot_ros2_zenoh.check_k1_recording:main",
        ]
    },
    python_requires=">=3.10",
)
