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
from zenoh_ros2_sdk.qos import QosProfile, QosReliability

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
FLOAT32_MULTI_ARRAY_TYPE = "std_msgs/msg/Float32MultiArray"
FLOAT64_MULTI_ARRAY_TYPE = "std_msgs/msg/Float64MultiArray"
MULTI_ARRAY_LAYOUT_TYPE = "std_msgs/msg/MultiArrayLayout"
SUPPORTED_JOINT_STATE_FIELDS = ("pos", "vel", "effort")
SUPPORTED_ACTION_TRANSPORTS = (
    "joint_trajectory",
    "float32_multi_array",
    "float64_multi_array",
)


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
        self._action_joint_names = (
            self._resolve_joint_names(
                config.action_joint_names, "action_joint_names"
            )
            if config.action_transport == "joint_trajectory"
            else []
        )

        self._connected = False
        self._state_lock = threading.Lock()
        self._latest_joint_state: dict[str, float] | None = None
        self._latest_joint_velocity: dict[str, float] | None = None
        self._latest_joint_effort: dict[str, float] | None = None
        self._joint_state_subscriber: ROS2Subscriber | None = None
        self._joint_trajectory_publishers: dict[str, ROS2Publisher] = {}
        self._vector_action_publisher: ROS2Publisher | None = None
        self._joint_to_topic = (
            self._build_joint_topic_mapping()
            if config.action_transport == "joint_trajectory"
            else {}
        )

        self.cameras = {}
        for key, camera_config in config.cameras.items():
            if isinstance(camera_config, ROS2CameraConfig):
                camera_config.domain_id = config.domain_id
                camera_config.router_ip = config.router_ip
                camera_config.router_port = config.router_port
                self.cameras[key] = ROS2Camera(camera_config)
            else:
                self.cameras.update(
                    make_cameras_from_configs({key: camera_config})
                )

        self._load_message_types()

    def _validate_config(self) -> None:
        if not self.config.joint_names:
            raise ValueError("joint_names must be provided in config")
        if not 0 <= self.config.domain_id <= 232:
            raise ValueError("domain_id must be in [0, 232]")
        if not self.config.router_ip:
            raise ValueError("router_ip cannot be empty")
        if not 0 < self.config.router_port <= 65535:
            raise ValueError("router_port must be in [1, 65535]")
        if len(set(self.config.joint_names)) != len(self.config.joint_names):
            raise ValueError("joint_names must not contain duplicates")
        if self.config.joint_state_timeout_s <= 0.0:
            raise ValueError("joint_state_timeout_s must be positive")
        if self.config.action_transport not in SUPPORTED_ACTION_TRANSPORTS:
            raise ValueError(
                "action_transport must be one of "
                f"{SUPPORTED_ACTION_TRANSPORTS}"
            )
        if self.config.action_transport in (
            "float32_multi_array",
            "float64_multi_array",
        ):
            topic = (
                self.config.float32_multi_array_topic
                if self.config.action_transport == "float32_multi_array"
                else self.config.float64_multi_array_topic
            )
            if not topic:
                raise ValueError(
                    f"{self.config.action_transport}_topic is required "
                    "for vector actions"
                )
            if not self.config.vector_action_names:
                raise ValueError(
                    "vector_action_names is required for vector actions"
                )
            if len(set(self.config.vector_action_names)) != len(
                self.config.vector_action_names
            ):
                raise ValueError(
                    "vector_action_names must not contain duplicates"
                )
        if not self.config.observation_joint_fields:
            raise ValueError("observation_joint_fields must not be empty")
        if len(set(self.config.observation_joint_fields)) != len(
            self.config.observation_joint_fields
        ):
            raise ValueError("observation_joint_fields must not contain duplicates")
        unsupported_fields = [
            field
            for field in self.config.observation_joint_fields
            if field not in SUPPORTED_JOINT_STATE_FIELDS
        ]
        if unsupported_fields:
            raise ValueError(
                "observation_joint_fields contains unsupported fields: "
                f"{unsupported_fields}"
            )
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
        message_types = [JOINT_STATE_TYPE]
        if self.config.action_transport == "joint_trajectory":
            message_types.extend(
                [
                    JOINT_TRAJECTORY_TYPE,
                    JOINT_TRAJECTORY_POINT_TYPE,
                    HEADER_TYPE,
                    TIME_TYPE,
                    DURATION_TYPE,
                ]
            )
        elif self.config.action_transport == "float32_multi_array":
            message_types.extend(
                [FLOAT32_MULTI_ARRAY_TYPE, MULTI_ARRAY_LAYOUT_TYPE]
            )
        else:
            message_types.extend(
                [FLOAT64_MULTI_ARRAY_TYPE, MULTI_ARRAY_LAYOUT_TYPE]
            )
        for msg_type in message_types:
            if not load_message_type(msg_type):
                raise RuntimeError(f"Failed to load ROS 2 message type {msg_type}")

    def _joint_state_callback(self, msg: Any) -> None:
        try:
            updates = {
                "pos": self._finite_joint_values(
                    msg.name, getattr(msg, "position", [])
                ),
                "vel": self._finite_joint_values(
                    msg.name, getattr(msg, "velocity", [])
                ),
                "effort": self._finite_joint_values(
                    msg.name, getattr(msg, "effort", [])
                ),
            }
            with self._state_lock:
                self._latest_joint_state = self._merge_joint_values(
                    self._latest_joint_state, updates["pos"]
                )
                self._latest_joint_velocity = self._merge_joint_values(
                    self._latest_joint_velocity, updates["vel"]
                )
                self._latest_joint_effort = self._merge_joint_values(
                    self._latest_joint_effort, updates["effort"]
                )
        except Exception:
            logger.exception("Failed to process ROS 2 joint state")

    @staticmethod
    def _finite_joint_values(
        names: Any, values: Any
    ) -> dict[str, float]:
        result = {}
        for name, raw_value in zip(names, values):
            value = float(raw_value)
            if math.isfinite(value):
                result[name] = value
        return result

    @staticmethod
    def _merge_joint_values(
        current: dict[str, float] | None,
        update: dict[str, float],
    ) -> dict[str, float] | None:
        if not update:
            return current
        merged = {} if current is None else current
        merged.update(update)
        return merged

    def _joint_state_fields(
        self,
    ) -> dict[str, dict[str, float] | None]:
        return {
            "pos": self._latest_joint_state,
            "vel": self._latest_joint_velocity,
            "effort": self._latest_joint_effort,
        }

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            f"{joint_name}.{field}": float
            for field in self.config.observation_joint_fields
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
        if self.config.action_transport in (
            "float32_multi_array",
            "float64_multi_array",
        ):
            return dict.fromkeys(self.config.vector_action_names, float)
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
            self._latest_joint_velocity = None
            self._latest_joint_effort = None
        try:
            self._joint_state_subscriber = ROS2Subscriber(
                topic=self.config.joint_states_topic,
                msg_type=JOINT_STATE_TYPE,
                callback=self._joint_state_callback,
                domain_id=self.config.domain_id,
                router_ip=self.config.router_ip,
                router_port=self.config.router_port,
                qos=QosProfile(
                    reliability=QosReliability.BEST_EFFORT,
                    history_depth=1,
                ),
            )
            if (
                self.config.publish_actions
                and self.config.action_transport == "joint_trajectory"
            ):
                for topic in set(self._joint_to_topic.values()):
                    self._joint_trajectory_publishers[topic] = ROS2Publisher(
                        topic=topic,
                        msg_type=JOINT_TRAJECTORY_TYPE,
                        domain_id=self.config.domain_id,
                        router_ip=self.config.router_ip,
                        router_port=self.config.router_port,
                    )
                    logger.info(
                        "Created JointTrajectory publisher for %s", topic
                    )
            elif self.config.publish_actions:
                vector_type = (
                    FLOAT32_MULTI_ARRAY_TYPE
                    if self.config.action_transport
                    == "float32_multi_array"
                    else FLOAT64_MULTI_ARRAY_TYPE
                )
                vector_topic = (
                    self.config.float32_multi_array_topic
                    if self.config.action_transport
                    == "float32_multi_array"
                    else self.config.float64_multi_array_topic
                )
                self._vector_action_publisher = ROS2Publisher(
                    topic=vector_topic,
                    msg_type=vector_type,
                    domain_id=self.config.domain_id,
                    router_ip=self.config.router_ip,
                    router_port=self.config.router_port,
                )
                logger.info(
                    "Created %s publisher for %s",
                    vector_type,
                    vector_topic,
                )
            else:
                logger.info("Action publishing is disabled by configuration")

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
        if self._vector_action_publisher is not None:
            try:
                self._vector_action_publisher.close()
                logger.info(
                    "Closed vector action publisher",
                )
            except Exception:
                logger.exception("Failed to close vector action publisher")
            self._vector_action_publisher = None

        with self._state_lock:
            self._latest_joint_state = None
            self._latest_joint_velocity = None
            self._latest_joint_effort = None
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
                state_by_field = {
                    field: (
                        None if values is None else values.copy()
                    )
                    for field, values in self._joint_state_fields().items()
                }
            if all(
                state_by_field[field] is not None
                for field in self.config.observation_joint_fields
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Required joint state fields were not received from "
                    f"{self.config.joint_states_topic} within "
                    f"{self.config.joint_state_timeout_s:.1f}s"
                )
            time.sleep(0.01)

        missing = {
            field: [
                joint
                for joint in self._observation_joint_names
                if joint not in state_by_field[field]
            ]
            for field in self.config.observation_joint_fields
        }
        missing = {
            field: joints for field, joints in missing.items() if joints
        }
        if missing and self.config.require_all_joints:
            raise RuntimeError(
                f"{self.config.joint_states_topic} is missing joints or fields: "
                f"{missing}"
            )

        observation: dict[str, Any] = {}
        for field in self.config.observation_joint_fields:
            values = state_by_field[field]
            for joint in self._observation_joint_names:
                if joint not in values:
                    logger.warning(
                        "Joint field '%s.%s' is missing; using 0.0 in observation",
                        joint,
                        field,
                    )
                observation[f"{joint}.{field}"] = values.get(joint, 0.0)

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
        """Publish the supplied action unchanged using the configured transport."""
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        expected_keys = list(self.action_features)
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

        if not self.config.publish_actions:
            return sent_action

        if self.config.action_transport in (
            "float32_multi_array",
            "float64_multi_array",
        ):
            self._publish_vector_action(sent_action, expected_keys)
            return sent_action

        self._publish_joint_trajectory(sent_action)
        return sent_action

    def _publish_vector_action(
        self,
        sent_action: dict[str, float],
        expected_keys: list[str],
    ) -> None:
        publisher = self._vector_action_publisher
        if publisher is None:
            vector_topic = (
                self.config.float32_multi_array_topic
                if self.config.action_transport
                == "float32_multi_array"
                else self.config.float64_multi_array_topic
            )
            raise RuntimeError(
                "No publisher for vector action topic "
                f"'{vector_topic}'"
            )
        MultiArrayLayout = get_message_class(MULTI_ARRAY_LAYOUT_TYPE)
        if MultiArrayLayout is None:
            raise RuntimeError("Failed to resolve MultiArrayLayout message class")
        publisher.publish(
            layout=MultiArrayLayout(dim=[], data_offset=0),
            data=np.asarray(
                [sent_action[key] for key in expected_keys],
                dtype=(
                    np.float32
                    if self.config.action_transport
                    == "float32_multi_array"
                    else np.float64
                ),
            ),
        )

    def _publish_joint_trajectory(
        self, sent_action: dict[str, float]
    ) -> None:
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
