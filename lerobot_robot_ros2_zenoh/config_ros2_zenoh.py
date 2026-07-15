"""
Configuration class for ROS2 Zenoh robot integration.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("ros2_zenoh")
@dataclass
class ROS2ZenohConfig(RobotConfig):
    """
    Configuration for ROS2 Zenoh robot integration.

    Args:
        joint_states_topic: ROS2 topic to subscribe to for joint states (default: "/joint_states")
        joint_trajectory_topic: ROS2 topic(s) to publish joint trajectory commands.
            Can be:
            - A string: Single topic for all joints (default: "/leader/joint_trajectory")
            - A dict: Mapping of joint names to topics, e.g. {"arm_l_joint1": "/left/topic", ...}
        joint_command_topic: Optional single topic for non-trajectory command
            messages. When set, it takes precedence over joint_trajectory_topic.
        joint_command_message_type: ROS2 message type used for commands. The default
            is JointTrajectory; AI Sapiens K1 uses JointPositionGainsCommand.
        joint_command_message_definition: Optional inline .msg definition for custom
            command messages that are not part of the standard ROS 2 interfaces.
        joint_kp: Scalar or per-joint proportional gains for position-gains commands.
        joint_kd: Scalar or per-joint derivative gains for position-gains commands.
        joint_feedforward: Scalar or per-joint feedforward torques for position-gains commands.
        hold_uncommanded_joints: Fill omitted position-gains action keys from
            the latest joint state instead of rejecting a partial action.
        partial_action_timeout_s: Maximum wait for joint feedback needed to
            complete a partial position-gains action.
        joint_state_timeout_s: Maximum wait for the first joint-state sample.
        require_all_joints: Reject observations that omit configured joints
            instead of silently filling them with zero.
        raise_on_camera_error: Stop collection when a configured camera cannot
            provide a frame instead of silently inserting a black image.
        joint_names: Full list of joint names in the order expected by the
            robot controller.
        observation_joint_names: Optional subset and order stored in
            ``observation.state``. ``None`` uses all ``joint_names``.
        action_joint_names: Optional subset and order stored in ``action`` and
            produced by a policy. ``None`` uses all ``joint_names``.
        cameras: Dictionary of camera configurations keyed by camera name
    """
    joint_states_topic: str = "/joint_states"
    joint_trajectory_topic: Union[str, Dict[str, str]] = "/leader/joint_trajectory"
    joint_command_topic: Optional[str] = None
    joint_command_message_type: str = "trajectory_msgs/msg/JointTrajectory"
    joint_command_message_definition: Optional[str] = None
    joint_kp: Union[float, List[float]] = 0.0
    joint_kd: Union[float, List[float]] = 0.0
    joint_feedforward: Union[float, List[float]] = 0.0
    hold_uncommanded_joints: bool = False
    partial_action_timeout_s: float = 2.0
    joint_state_timeout_s: float = 2.0
    require_all_joints: bool = False
    raise_on_camera_error: bool = False
    joint_names: List[str] = field(default_factory=list)
    observation_joint_names: Optional[List[str]] = None
    action_joint_names: Optional[List[str]] = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
