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
    packages=find_packages(include=["lerobot_robot_ros2_zenoh*"]),
    install_requires=[
        "numpy>=1.24,<3",
        "zenoh-ros2-sdk==0.1.8",
    ],
    entry_points={
        "console_scripts": [
            "lerobot-test-joint-states-teleop="
            "lerobot_robot_ros2_zenoh.test_joint_states_teleop:main",
            "lerobot-check-k1-recording="
            "lerobot_robot_ros2_zenoh.check_k1_recording:main",
            "k1-decoupled-wbc=lerobot_robot_ros2_zenoh.k1_decoupled_wbc_zenoh:main",
        ]
    },
    package_data={"lerobot_robot_ros2_zenoh": ["config/*.yaml", "interfaces/*.msg"]},
    extras_require={
        "lerobot": ["lerobot==0.6.1"],
        "wbc": ["PyYAML>=6.0"],
        "all": ["lerobot==0.6.1", "PyYAML>=6.0"],
        "dev": [
            "lerobot==0.6.1",
            "PyYAML>=6.0",
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
    },
    python_requires=">=3.10",
)
