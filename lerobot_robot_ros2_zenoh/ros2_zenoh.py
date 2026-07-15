"""
ROS2 Zenoh Robot Integration for LeRobot

This robot interface communicates with ROS2 via Zenoh, subscribing to joint states
and publishing joint trajectory commands.
"""
import logging
import math
import threading
import time
from typing import Any, Dict, Optional
import numpy as np

from zenoh_ros2_sdk import ROS2Publisher, ROS2Subscriber, load_message_type, get_message_class

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots import Robot

from .camera_ros2 import ROS2Camera
from .config_ros2_camera import ROS2CameraConfig
from .config_ros2_zenoh import ROS2ZenohConfig

logger = logging.getLogger(__name__)

JOINT_TRAJECTORY_TYPE = "trajectory_msgs/msg/JointTrajectory"
JOINT_POSITION_GAINS_TYPE = (
    "ai_sapiens_controller_msgs/msg/JointPositionGainsCommand"
)


class ROS2Zenoh(Robot):
    """
    LeRobot-compatible robot interface for ROS2 communication via Zenoh.

    Subscribes to /joint_states for observations and publishes to
    /arm_controller/joint_trajectory for control commands.
    """

    config_class = ROS2ZenohConfig
    name = "ros2_zenoh"

    def __init__(self, config: ROS2ZenohConfig):
        super().__init__(config)
        self.config = config

        # Validate joint names
        if not self.config.joint_names:
            raise ValueError("joint_names must be provided in config")
        self._observation_joint_names = self._resolve_feature_joint_names(
            self.config.observation_joint_names,
            "observation_joint_names",
        )
        self._action_joint_names = self._resolve_feature_joint_names(
            self.config.action_joint_names,
            "action_joint_names",
        )
        self._validate_config()

        # State storage
        self._latest_joint_state: Optional[Dict[str, float]] = None
        self._state_lock = threading.Lock()
        self._connected = False

        # ROS2 publishers and subscribers (initialized in connect)
        self._joint_state_subscriber: Optional[ROS2Subscriber] = None
        # Support multiple publishers for different joint groups
        self._joint_trajectory_publishers: Dict[str, ROS2Publisher] = {}
        # Mapping of joint names to their topic
        self._joint_to_topic: Dict[str, str] = {}
        self._build_joint_topic_mapping()

        # Initialize ROS 2 cameras locally because LeRobot's built-in factory
        # only handles its built-in OpenCV and RealSense camera types.
        self.cameras = {}
        for key, camera_config in config.cameras.items():
            if isinstance(camera_config, ROS2CameraConfig):
                self.cameras[key] = ROS2Camera(camera_config)
            else:
                self.cameras.update(
                    make_cameras_from_configs({key: camera_config})
                )

        # Load message types
        self._load_message_types()

    def _resolve_feature_joint_names(
        self,
        configured_names: list[str] | None,
        field_name: str,
    ) -> list[str]:
        """Resolve and validate a dataset/policy joint feature list."""
        names = (
            list(self.config.joint_names)
            if configured_names is None
            else list(configured_names)
        )
        if not names:
            raise ValueError(f"{field_name} must not be empty")
        if len(set(names)) != len(names):
            raise ValueError(f"{field_name} must not contain duplicates")
        unknown = [name for name in names if name not in self.config.joint_names]
        if unknown:
            raise ValueError(
                f"{field_name} contains joints outside controller joint_names: "
                f"{unknown}"
            )
        return names

    def _validate_config(self) -> None:
        if len(set(self.config.joint_names)) != len(self.config.joint_names):
            raise ValueError("joint_names must not contain duplicates")
        if self.config.joint_state_timeout_s <= 0.0:
            raise ValueError("joint_state_timeout_s must be positive")
        if self.config.partial_action_timeout_s <= 0.0:
            raise ValueError("partial_action_timeout_s must be positive")
        if (
            self._action_joint_names != self.config.joint_names
            and self.config.joint_command_message_type
            != JOINT_POSITION_GAINS_TYPE
        ):
            raise ValueError(
                "Partial action features currently require a "
                "JointPositionGainsCommand controller"
            )

        joint_count = len(self.config.joint_names)
        for value, name in (
            (self.config.joint_kp, "joint_kp"),
            (self.config.joint_kd, "joint_kd"),
            (self.config.joint_feedforward, "joint_feedforward"),
        ):
            expanded = self._expand_joint_parameter(value, joint_count, name)
            if not np.all(np.isfinite(expanded)):
                raise ValueError(f"{name} must contain only finite values")

        for camera_name, camera_config in self.config.cameras.items():
            if camera_config.width is None or camera_config.height is None:
                raise ValueError(
                    f"Camera '{camera_name}' requires width and height so the "
                    "dataset schema can be created before connection"
                )

    def _build_joint_topic_mapping(self):
        """Build mapping from joint names to trajectory topics."""
        configured_topics = (
            self.config.joint_command_topic
            if self.config.joint_command_topic is not None
            else self.config.joint_trajectory_topic
        )
        if isinstance(configured_topics, str):
            # Single topic for all joints
            topic = configured_topics
            self._joint_to_topic = {joint: topic for joint in self.config.joint_names}
        elif isinstance(configured_topics, dict):
            # Dict mapping joint names to topics
            self._joint_to_topic = configured_topics.copy()
            # Fill in any missing joints with the first topic found (or raise error)
            if not self._joint_to_topic:
                raise ValueError("joint_trajectory_topic dict cannot be empty")
            default_topic = next(iter(self._joint_to_topic.values()))
            for joint in self.config.joint_names:
                if joint not in self._joint_to_topic:
                    logger.warning(
                        f"Joint '{joint}' not in joint_trajectory_topic mapping, "
                        f"using default topic '{default_topic}'"
                    )
                    self._joint_to_topic[joint] = default_topic
        else:
            raise ValueError(
                "Configured joint command topic must be str or dict, "
                f"got {type(configured_topics)}"
            )

    def _load_message_types(self):
        """Load required ROS2 message types."""
        # Load JointState message type
        if not load_message_type("sensor_msgs/msg/JointState"):
            raise RuntimeError("Failed to load sensor_msgs/msg/JointState message type")

        command_type = self.config.joint_command_message_type
        if command_type == JOINT_TRAJECTORY_TYPE:
            if not load_message_type(JOINT_TRAJECTORY_TYPE):
                raise RuntimeError(
                    "Failed to load trajectory_msgs/msg/JointTrajectory message type"
                )
            if not load_message_type("trajectory_msgs/msg/JointTrajectoryPoint"):
                raise RuntimeError(
                    "Failed to load trajectory_msgs/msg/JointTrajectoryPoint message type"
                )
        elif command_type == JOINT_POSITION_GAINS_TYPE:
            configured_topic = (
                self.config.joint_command_topic
                if self.config.joint_command_topic is not None
                else self.config.joint_trajectory_topic
            )
            if not isinstance(configured_topic, str):
                raise ValueError(
                    "JointPositionGainsCommand requires one string command topic"
                )
            if not self.config.joint_command_message_definition:
                raise ValueError(
                    "JointPositionGainsCommand requires joint_command_message_definition"
                )
        else:
            raise ValueError(f"Unsupported joint command message type: {command_type}")

        # Both command messages contain a std_msgs/Header.
        if not load_message_type("std_msgs/msg/Header"):
            raise RuntimeError("Failed to load std_msgs/msg/Header message type")
        if not load_message_type("builtin_interfaces/msg/Time"):
            raise RuntimeError("Failed to load builtin_interfaces/msg/Time message type")

    def _joint_state_callback(self, msg):
        """Callback for joint state messages."""
        try:
            # Create a dictionary mapping joint names to positions
            joint_positions = {}
            if hasattr(msg, 'name') and hasattr(msg, 'position'):
                for name, position in zip(msg.name, msg.position):
                    position = float(position)
                    if math.isfinite(position):
                        joint_positions[name] = position

            # Store the latest state
            with self._state_lock:
                self._latest_joint_state = joint_positions
        except Exception as e:
            logger.error(f"Error processing joint state message: {e}", exc_info=True)

    @property
    def _motors_ft(self) -> Dict[str, type]:
        """Motor/joint features."""
        return {
            f"{joint_name}.pos": float
            for joint_name in self._observation_joint_names
        }

    @property
    def _cameras_ft(self) -> Dict[str, tuple]:
        """Camera features."""
        return {
            cam_key: (
                self.config.cameras[cam_key].height,
                self.config.cameras[cam_key].width,
                3,
            )
            for cam_key in self.cameras
        }

    @property
    def observation_features(self) -> Dict[str, type | tuple]:
        """
        Define the observation features structure.

        Includes ``joint_name.pos`` for each configured joint and an
        ``(height, width, 3)`` tuple for each camera.
        """
        return {**self._motors_ft, **self._cameras_ft}

    @property
    def action_features(self) -> Dict[str, type]:
        """
        Define the action features structure.

        Returns a dictionary with joint position features in the format:
        {joint_name.pos: float for each joint in joint_names}
        """
        return {
            f"{joint_name}.pos": float
            for joint_name in self._action_joint_names
        }

    @property
    def is_connected(self) -> bool:
        """Check if the robot is connected."""
        cameras_connected = (
            all(cam.is_connected for cam in self.cameras.values())
            if self.cameras
            else True
        )
        return self._connected and cameras_connected

    @property
    def is_calibrated(self) -> bool:
        """
        ROS2 robots typically don't require calibration in the LeRobot sense.
        Always return True.
        """
        return True

    def connect(self, calibrate: bool = True) -> None:
        """
        Connect to the ROS2 robot via Zenoh.

        Args:
            calibrate: Ignored for ROS2 robots (no calibration needed)
        """
        if self._connected:
            logger.warning("Robot is already connected")
            return

        try:
            # Create subscriber for joint states
            self._joint_state_subscriber = ROS2Subscriber(
                topic=self.config.joint_states_topic,
                msg_type="sensor_msgs/msg/JointState",
                callback=self._joint_state_callback,
            )

            # Create publishers for joint trajectory (one per unique topic)
            unique_topics = set(self._joint_to_topic.values())
            for topic in unique_topics:
                if topic not in self._joint_trajectory_publishers:
                    self._joint_trajectory_publishers[topic] = ROS2Publisher(
                        topic=topic,
                        msg_type=self.config.joint_command_message_type,
                        msg_definition=self.config.joint_command_message_definition,
                    )
                    logger.info(f"Created publisher for trajectory topic: {topic}")

            # Connect cameras
            for cam_key, cam in self.cameras.items():
                try:
                    cam.connect(warmup=True)
                    logger.info(f"Connected camera '{cam_key}' to topic {cam.config.topic}")
                except Exception as e:
                    logger.error(f"Failed to connect camera '{cam_key}': {e}", exc_info=True)
                    raise

            self._connected = True
            logger.info("Connected to ROS2 robot via Zenoh")

            # Configure the robot (no-op for ROS2, but required by interface)
            self.configure()

        except Exception as e:
            logger.error(f"Failed to connect to ROS2 robot: {e}", exc_info=True)
            self.disconnect()
            raise

    def disconnect(self) -> None:
        """Disconnect from the ROS2 robot and cleanup resources."""
        try:
            # Disconnect cameras
            for cam_key, cam in self.cameras.items():
                try:
                    cam.disconnect()
                    logger.info(f"Disconnected camera '{cam_key}'")
                except Exception as e:
                    logger.warning(f"Error disconnecting camera '{cam_key}': {e}")

            if self._joint_state_subscriber is not None:
                self._joint_state_subscriber.close()
                self._joint_state_subscriber = None

            # Close all trajectory publishers
            for topic, publisher in self._joint_trajectory_publishers.items():
                try:
                    publisher.close()
                    logger.info(f"Closed publisher for trajectory topic: {topic}")
                except Exception as e:
                    logger.warning(f"Error closing publisher for {topic}: {e}")
            self._joint_trajectory_publishers.clear()

            self._connected = False
            logger.info("Disconnected from ROS2 robot")

        except Exception as e:
            logger.error(f"Error during disconnect: {e}", exc_info=True)
            self._connected = False

    def configure(self) -> None:
        """
        Configure the robot. For ROS2 robots, this is typically a no-op
        as configuration is handled by the ROS2 controller.
        """
        # No configuration needed for ROS2 robots
        pass

    def calibrate(self) -> None:
        """
        Calibrate the robot. For ROS2 robots, calibration is typically
        handled by the ROS2 controller, so this is a no-op.
        """
        # No calibration needed for ROS2 robots
        pass

    def get_observation(self) -> Dict[str, Any]:
        """
        Get the current observation from the robot.

        Returns:
            Dictionary with joint positions in the format:
            {joint_name.pos: float for each joint in joint_names}

        Raises:
            ConnectionError: If the robot is not connected
            RuntimeError: If no joint state has been received after waiting
        """
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        # Wait for the first joint state to arrive (topic discovery).
        max_wait_time = self.config.joint_state_timeout_s
        wait_interval = 0.1  # seconds
        waited = 0.0

        while waited < max_wait_time:
            with self._state_lock:
                if self._latest_joint_state is not None:
                    break
            time.sleep(wait_interval)
            waited += wait_interval

        with self._state_lock:
            latest_joint_state = (
                self._latest_joint_state.copy()
                if self._latest_joint_state is not None
                else None
            )

        if latest_joint_state is None:
            raise RuntimeError(
                f"No joint state received after {max_wait_time}s. "
                f"Make sure the joint_states topic "
                f"({self.config.joint_states_topic}) is publishing."
            )

        missing_joints = [
            joint_name
            for joint_name in self._observation_joint_names
            if joint_name not in latest_joint_state
        ]
        if missing_joints and self.config.require_all_joints:
            raise RuntimeError(
                f"Joint state from {self.config.joint_states_topic} is missing "
                f"configured joints: {missing_joints}"
            )

        observation = {}
        for joint_name in self._observation_joint_names:
            if joint_name in latest_joint_state:
                observation[f"{joint_name}.pos"] = latest_joint_state[joint_name]
            else:
                logger.warning(
                    "Joint '%s' not found in joint state; using 0.0",
                    joint_name,
                )
                observation[f"{joint_name}.pos"] = 0.0

        # Camera reads may block, so do not hold the joint-state callback lock.
        for cam_key, cam in self.cameras.items():
            try:
                observation[cam_key] = cam.async_read()
            except Exception as e:
                if self.config.raise_on_camera_error:
                    raise RuntimeError(
                        f"Failed to read required camera '{cam_key}'"
                    ) from e
                logger.warning(f"Failed to read from camera '{cam_key}': {e}")
                cfg = self.config.cameras[cam_key]
                observation[cam_key] = np.zeros(
                    (cfg.height, cfg.width, 3), dtype=np.uint8
                )

        return observation

    def send_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Send an action command to the robot.

        Args:
            action: Dictionary with joint positions in the format:
                   {joint_name.pos: float for each joint in joint_names}

        Returns:
            The action that was sent (potentially modified)

        Raises:
            ConnectionError: If the robot is not connected
        """
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        if self.config.joint_command_message_type == JOINT_POSITION_GAINS_TYPE:
            return self._send_position_gains_action(action)

        try:
            # Get message classes for JointTrajectoryPoint, Duration, Header, and Time
            JointTrajectoryPoint = get_message_class("trajectory_msgs/msg/JointTrajectoryPoint")
            Duration = get_message_class("builtin_interfaces/msg/Duration")
            Header = get_message_class("std_msgs/msg/Header")
            Time = get_message_class("builtin_interfaces/msg/Time")

            if JointTrajectoryPoint is None:
                raise RuntimeError("Failed to get message class for JointTrajectoryPoint")
            if Duration is None:
                raise RuntimeError("Failed to get message class for Duration")
            if Header is None:
                raise RuntimeError("Failed to get message class for Header")
            if Time is None:
                raise RuntimeError("Failed to get message class for Time")

            # Create header with timestamp 0,0
            header = Header(
                stamp=Time(sec=0, nanosec=0),
                frame_id=""
            )

            # Create time_from_start (0 seconds, 0 nanoseconds)
            time_from_start = Duration(sec=0, nanosec=0)

            # Group joints by their trajectory topic
            joints_by_topic: Dict[str, list[tuple[str, float]]] = {}
            for joint_name in self.config.joint_names:
                key = f"{joint_name}.pos"
                if key in action:
                    position = float(action[key])
                else:
                    position = 0.0

                topic = self._joint_to_topic.get(joint_name)
                if topic is None:
                    logger.warning(f"Joint '{joint_name}' not in topic mapping, skipping")
                    continue

                if topic not in joints_by_topic:
                    joints_by_topic[topic] = []
                joints_by_topic[topic].append((joint_name, position))

            # Publish trajectory for each topic
            for topic, joint_data in joints_by_topic.items():
                if topic not in self._joint_trajectory_publishers:
                    logger.error(f"No publisher for topic '{topic}', skipping")
                    continue

                # Extract joint names and positions for this topic
                joint_names_for_topic = [name for name, _ in joint_data]
                joint_positions_for_topic = [pos for _, pos in joint_data]

                # Create trajectory point
                trajectory_point = JointTrajectoryPoint(
                    positions=np.array(joint_positions_for_topic, dtype=np.float64),
                    velocities=np.array([], dtype=np.float64),  # Empty for position control
                    accelerations=np.array([], dtype=np.float64),  # Empty for position control
                    effort=np.array([], dtype=np.float64),  # Empty for position control
                    time_from_start=time_from_start
                )

                # Publish the trajectory
                self._joint_trajectory_publishers[topic].publish(
                    header=header,
                    joint_names=joint_names_for_topic,
                    points=[trajectory_point]
                )

            return action

        except Exception as e:
            logger.error(f"Error sending action: {e}", exc_info=True)
            raise

    def _send_position_gains_action(
        self, action: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Publish a controller-ordered JointPositionGainsCommand."""
        try:
            missing_joints = [
                joint_name
                for joint_name in self.config.joint_names
                if f"{joint_name}.pos" not in action
            ]
            completed_action = self._complete_position_action(
                action, missing_joints
            )

            Header = get_message_class("std_msgs/msg/Header")
            Time = get_message_class("builtin_interfaces/msg/Time")
            if Header is None or Time is None:
                raise RuntimeError("Failed to get Header or Time message class")

            topic = next(iter(self._joint_to_topic.values()))
            publisher = self._joint_trajectory_publishers.get(topic)
            if publisher is None:
                raise RuntimeError(f"No publisher for command topic '{topic}'")

            joint_count = len(self.config.joint_names)
            positions = np.asarray(
                [
                    float(completed_action[f"{joint_name}.pos"])
                    for joint_name in self.config.joint_names
                ],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(positions)):
                raise ValueError("Action positions must contain only finite values")
            feedforward = self._expand_joint_parameter(
                self.config.joint_feedforward, joint_count, "joint_feedforward"
            )
            kp = self._expand_joint_parameter(
                self.config.joint_kp, joint_count, "joint_kp"
            )
            kd = self._expand_joint_parameter(
                self.config.joint_kd, joint_count, "joint_kd"
            )

            publisher.publish(
                header=Header(stamp=Time(sec=0, nanosec=0), frame_id=""),
                positions=positions,
                feedforward=feedforward,
                kp=kp,
                kd=kd,
            )
            return completed_action
        except Exception as e:
            logger.error(f"Error sending position-gains action: {e}", exc_info=True)
            raise

    def _complete_position_action(
        self, action: Dict[str, Any], missing_joints: list[str]
    ) -> Dict[str, Any]:
        """Fill omitted joints from live feedback when partial actions are enabled."""
        completed_action = dict(action)
        if not missing_joints:
            return completed_action
        if not self.config.hold_uncommanded_joints:
            missing_keys = [f"{joint}.pos" for joint in missing_joints]
            raise ValueError(
                "JointPositionGainsCommand requires every configured joint; "
                f"missing action keys: {missing_keys}"
            )
        if self.config.partial_action_timeout_s <= 0.0:
            raise ValueError("partial_action_timeout_s must be positive")

        deadline = time.monotonic() + self.config.partial_action_timeout_s
        while True:
            with self._state_lock:
                latest_state = (
                    self._latest_joint_state.copy()
                    if self._latest_joint_state is not None
                    else {}
                )

            unavailable = [
                joint for joint in missing_joints if joint not in latest_state
            ]
            if not unavailable:
                for joint in missing_joints:
                    completed_action[f"{joint}.pos"] = latest_state[joint]
                return completed_action

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Cannot hold uncommanded joints without current feedback; "
                    f"missing from {self.config.joint_states_topic}: {unavailable}"
                )
            time.sleep(0.01)

    @staticmethod
    def _expand_joint_parameter(
        value: Any, joint_count: int, parameter_name: str
    ) -> np.ndarray:
        """Expand a scalar gain or validate a per-joint gain sequence."""
        if np.isscalar(value):
            return np.full(joint_count, float(value), dtype=np.float64)

        result = np.asarray(value, dtype=np.float64)
        if result.ndim != 1 or len(result) != joint_count:
            raise ValueError(
                f"{parameter_name} must be a scalar or contain {joint_count} values, "
                f"got shape {result.shape}"
            )
        return result
