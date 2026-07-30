"""Generic LeRobot robot adapter for ROS 2 topics transported by Zenoh."""

import logging
import math
import threading
import time
from typing import Any

import numpy as np
from lerobot.cameras import make_cameras_from_configs
from lerobot.robots import Robot
from zenoh_ros2_sdk import (
    ROS2Publisher,
    ROS2Subscriber,
    get_message_class,
    load_message_type,
)

from .camera_ros2 import ROS2Camera
from .config_ros2_camera import ROS2CameraConfig
from .config_ros2_zenoh import ROS2ZenohConfig


logger = logging.getLogger(__name__)

JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
JOINT_TRAJECTORY_TYPE = "trajectory_msgs/msg/JointTrajectory"
JOINT_TRAJECTORY_POINT_TYPE = "trajectory_msgs/msg/JointTrajectoryPoint"
HEADER_TYPE = "std_msgs/msg/Header"
TIME_TYPE = "builtin_interfaces/msg/Time"
DURATION_TYPE = "builtin_interfaces/msg/Duration"


class ROS2Zenoh(Robot):
    """Expose ROS 2 JointState, JointTrajectory, and image topics to LeRobot."""

    config_class = ROS2ZenohConfig
    name = "ros2_zenoh"

    def __init__(self, config: ROS2ZenohConfig):
        super().__init__(config)
        self.config = config
        self._validate_config()

        self._observation_joint_names = self._resolve_joint_names(
            config.observation_joint_names, "observation_joint_names"
        )
        self._action_joint_names = self._resolve_joint_names(
            config.action_joint_names, "action_joint_names"
        )

        self._connected = False
        self._state_lock = threading.Lock()
        self._latest_joint_state: dict[str, float] | None = None
        self._joint_state_subscriber: ROS2Subscriber | None = None
        self._joint_trajectory_publishers: dict[str, ROS2Publisher] = {}
        self._joint_to_topic = self._build_joint_topic_mapping()

        self.cameras = {}
        for key, camera_config in config.cameras.items():
            if isinstance(camera_config, ROS2CameraConfig):
                self.cameras[key] = ROS2Camera(camera_config)
            else:
                self.cameras.update(
                    make_cameras_from_configs({key: camera_config})
                )

        self._load_message_types()

    def _validate_config(self) -> None:
        if not self.config.joint_names:
            raise ValueError("joint_names must be provided in config")
        if len(set(self.config.joint_names)) != len(self.config.joint_names):
            raise ValueError("joint_names must not contain duplicates")
        if self.config.joint_state_timeout_s <= 0.0:
            raise ValueError("joint_state_timeout_s must be positive")
        for camera_name, camera_config in self.config.cameras.items():
            if camera_config.width is None or camera_config.height is None:
                raise ValueError(
                    f"Camera '{camera_name}' requires width and height"
                )

    def _resolve_joint_names(
        self, configured_names: list[str] | None, field_name: str
    ) -> list[str]:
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
                f"{field_name} contains joints outside joint_names: {unknown}"
            )
        return names

    def _build_joint_topic_mapping(self) -> dict[str, str]:
        configured = self.config.joint_trajectory_topic
        if isinstance(configured, str):
            if not configured:
                raise ValueError("joint_trajectory_topic cannot be empty")
            return {joint: configured for joint in self.config.joint_names}
        if not isinstance(configured, dict) or not configured:
            raise ValueError(
                "joint_trajectory_topic must be a non-empty string or mapping"
            )

        unknown = [
            joint for joint in configured if joint not in self.config.joint_names
        ]
        if unknown:
            raise ValueError(
                "joint_trajectory_topic contains unknown joints: "
                f"{unknown}"
            )
        missing = [
            joint for joint in self.config.joint_names if joint not in configured
        ]
        if missing:
            raise ValueError(
                "joint_trajectory_topic mapping is missing joints: "
                f"{missing}"
            )
        if any(not topic for topic in configured.values()):
            raise ValueError("joint_trajectory_topic values cannot be empty")
        return dict(configured)

    def _load_message_types(self) -> None:
        for msg_type in (
            JOINT_STATE_TYPE,
            JOINT_TRAJECTORY_TYPE,
            JOINT_TRAJECTORY_POINT_TYPE,
            HEADER_TYPE,
            TIME_TYPE,
            DURATION_TYPE,
        ):
            if not load_message_type(msg_type):
                raise RuntimeError(f"Failed to load ROS 2 message type {msg_type}")

    def _joint_state_callback(self, msg: Any) -> None:
        try:
            positions = {}
            for name, position in zip(msg.name, msg.position):
                value = float(position)
                if math.isfinite(value):
                    positions[name] = value
            with self._state_lock:
                if self._latest_joint_state is None:
                    self._latest_joint_state = {}
                self._latest_joint_state.update(positions)
        except Exception:
            logger.exception("Failed to process ROS 2 joint state")

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            f"{joint_name}.pos": float
            for joint_name in self._observation_joint_names
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple[int, int, int]]:
        return {
            key: (
                self.config.cameras[key].height,
                self.config.cameras[key].width,
                3,
            )
            for key in self.cameras
        }

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        return {**self._motors_ft, **self._cameras_ft}

    @property
    def action_features(self) -> dict[str, type]:
        return {
            f"{joint_name}.pos": float
            for joint_name in self._action_joint_names
        }

    @property
    def is_connected(self) -> bool:
        cameras_connected = all(
            camera.is_connected for camera in self.cameras.values()
        )
        return self._connected and cameras_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            logger.warning("Robot is already connected")
            return

        with self._state_lock:
            self._latest_joint_state = None
        try:
            self._joint_state_subscriber = ROS2Subscriber(
                topic=self.config.joint_states_topic,
                msg_type=JOINT_STATE_TYPE,
                callback=self._joint_state_callback,
            )
            for topic in set(self._joint_to_topic.values()):
                self._joint_trajectory_publishers[topic] = ROS2Publisher(
                    topic=topic,
                    msg_type=JOINT_TRAJECTORY_TYPE,
                )
                logger.info("Created JointTrajectory publisher for %s", topic)

            for key, camera in self.cameras.items():
                camera.connect(warmup=True)
                logger.info(
                    "Connected camera '%s' to %s", key, camera.config.topic
                )

            self._connected = True
            self.configure()
            logger.info("Connected generic ROS 2-over-Zenoh robot adapter")
        except Exception:
            logger.exception("Failed to connect ROS 2-over-Zenoh robot adapter")
            self.disconnect()
            raise

    def disconnect(self) -> None:
        for key, camera in self.cameras.items():
            try:
                camera.disconnect()
                logger.info("Disconnected camera '%s'", key)
            except Exception:
                logger.exception("Failed to disconnect camera '%s'", key)

        if self._joint_state_subscriber is not None:
            self._joint_state_subscriber.close()
            self._joint_state_subscriber = None

        for topic, publisher in self._joint_trajectory_publishers.items():
            try:
                publisher.close()
                logger.info("Closed JointTrajectory publisher for %s", topic)
            except Exception:
                logger.exception("Failed to close publisher for %s", topic)
        self._joint_trajectory_publishers.clear()

        with self._state_lock:
            self._latest_joint_state = None
        self._connected = False

    def configure(self) -> None:
        pass

    def calibrate(self) -> None:
        pass

    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        deadline = time.monotonic() + self.config.joint_state_timeout_s
        while True:
            with self._state_lock:
                state = (
                    None
                    if self._latest_joint_state is None
                    else self._latest_joint_state.copy()
                )
            if state is not None:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "No joint state received from "
                    f"{self.config.joint_states_topic} within "
                    f"{self.config.joint_state_timeout_s:.1f}s"
                )
            time.sleep(0.01)

        missing = [
            joint
            for joint in self._observation_joint_names
            if joint not in state
        ]
        if missing and self.config.require_all_joints:
            raise RuntimeError(
                f"{self.config.joint_states_topic} is missing joints: {missing}"
            )

        observation: dict[str, Any] = {}
        for joint in self._observation_joint_names:
            if joint not in state:
                logger.warning(
                    "Joint '%s' is missing; using 0.0 in observation", joint
                )
            observation[f"{joint}.pos"] = state.get(joint, 0.0)

        for key, camera in self.cameras.items():
            try:
                observation[key] = camera.async_read()
            except Exception as error:
                if self.config.raise_on_camera_error:
                    raise RuntimeError(
                        f"Failed to read required camera '{key}'"
                    ) from error
                logger.warning("Failed to read camera '%s': %s", key, error)
                camera_config = self.config.cameras[key]
                observation[key] = np.zeros(
                    (camera_config.height, camera_config.width, 3),
                    dtype=np.uint8,
                )
        return observation

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        """Publish the supplied action unchanged as standard JointTrajectory."""
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        expected_keys = [
            f"{joint}.pos" for joint in self._action_joint_names
        ]
        missing = [key for key in expected_keys if key not in action]
        if missing:
            raise ValueError(f"Action is missing required keys: {missing}")

        sent_action = {}
        for key in expected_keys:
            value = float(action[key])
            if not math.isfinite(value):
                raise ValueError(f"Action value for '{key}' must be finite")
            sent_action[key] = value

        extra = [key for key in action if key not in expected_keys]
        if extra:
            logger.debug("Ignoring non-action keys: %s", extra)

        Header = get_message_class(HEADER_TYPE)
        Time = get_message_class(TIME_TYPE)
        Duration = get_message_class(DURATION_TYPE)
        JointTrajectoryPoint = get_message_class(JOINT_TRAJECTORY_POINT_TYPE)
        if any(
            message_class is None
            for message_class in (Header, Time, Duration, JointTrajectoryPoint)
        ):
            raise RuntimeError("Failed to resolve JointTrajectory message classes")

        joints_by_topic: dict[str, list[str]] = {}
        for joint in self._action_joint_names:
            topic = self._joint_to_topic[joint]
            joints_by_topic.setdefault(topic, []).append(joint)

        header = Header(stamp=Time(sec=0, nanosec=0), frame_id="")
        duration = Duration(sec=0, nanosec=0)
        for topic, joints in joints_by_topic.items():
            publisher = self._joint_trajectory_publishers.get(topic)
            if publisher is None:
                raise RuntimeError(f"No publisher for action topic '{topic}'")
            point = JointTrajectoryPoint(
                positions=np.asarray(
                    [sent_action[f"{joint}.pos"] for joint in joints],
                    dtype=np.float64,
                ),
                velocities=np.asarray([], dtype=np.float64),
                accelerations=np.asarray([], dtype=np.float64),
                effort=np.asarray([], dtype=np.float64),
                time_from_start=duration,
            )
            publisher.publish(
                header=header,
                joint_names=joints,
                points=[point],
            )

        return sent_action
