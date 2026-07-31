"""Generic ROS 2 JointState topic teleoperator for LeRobot."""

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

try:
    from lerobot.utils.errors import (
        DeviceAlreadyConnectedError,
        DeviceNotConnectedError,
    )
except ImportError:
    from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from zenoh_ros2_sdk import ROS2Subscriber, load_message_type


logger = logging.getLogger(__name__)


@TeleoperatorConfig.register_subclass("joint_states")
@dataclass
class JointStatesTeleopConfig(TeleoperatorConfig):
    """Select complete joint positions from a ROS 2 JointState topic."""

    joint_states_topic: str = "/joint_states"
    connect_timeout_s: float = 5.0
    joint_names: list[str] = field(default_factory=list)


class JointStatesTeleop(Teleoperator):
    """Expose selected ROS 2 JointState positions as a LeRobot action."""

    config_class = JointStatesTeleopConfig
    name = "joint_states"

    def __init__(self, config: JointStatesTeleopConfig):
        super().__init__(config)
        self.config = config
        self._subscriber: ROS2Subscriber | None = None
        self._connected = False
        self._state_lock = threading.Lock()
        self._first_sample = threading.Event()
        self._latest_positions: dict[str, float] = {}
        self._latest_sample_time: float | None = None
        self._validate_config()

    def _validate_config(self) -> None:
        if not self.config.joint_states_topic:
            raise ValueError("joint_states_topic cannot be empty")
        if self.config.connect_timeout_s <= 0.0:
            raise ValueError("connect_timeout_s must be positive")
        if not self.config.joint_names:
            raise ValueError("joint_names cannot be empty")
        if len(set(self.config.joint_names)) != len(self.config.joint_names):
            raise ValueError("joint_names cannot contain duplicates")

    @property
    def action_features(self) -> dict[str, type]:
        return {
            f"{joint_name}.pos": float
            for joint_name in self.config.joint_names
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected")
        if not load_message_type("sensor_msgs/msg/JointState"):
            raise RuntimeError("Failed to load sensor_msgs/msg/JointState")

        self._first_sample.clear()
        try:
            self._subscriber = ROS2Subscriber(
                topic=self.config.joint_states_topic,
                msg_type="sensor_msgs/msg/JointState",
                callback=self._joint_state_callback,
            )
        except Exception:
            self._close_subscriber()
            raise

        if not self._first_sample.wait(timeout=self.config.connect_timeout_s):
            self._close_subscriber()
            raise RuntimeError(
                "No complete joint-state action received from "
                f"{self.config.joint_states_topic} within "
                f"{self.config.connect_timeout_s:.1f}s"
            )

        self._connected = True
        self.configure()
        logger.info(
            "Connected JointStatesTeleop to %s",
            self.config.joint_states_topic,
        )

    def _joint_state_callback(self, message: Any) -> None:
        try:
            positions = {
                name: float(position)
                for name, position in zip(message.name, message.position)
                if math.isfinite(float(position))
            }
            if not all(
                joint in positions for joint in self.config.joint_names
            ):
                return
            with self._state_lock:
                self._latest_positions = {
                    joint: positions[joint]
                    for joint in self.config.joint_names
                }
                self._latest_sample_time = time.monotonic()
            self._first_sample.set()
        except Exception:
            logger.exception("Failed to process JointState teleoperator input")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        positions, _ = self.get_joint_states_snapshot()
        return {
            f"{joint}.pos": positions[joint]
            for joint in self.config.joint_names
        }

    def get_joint_states_snapshot(
        self,
    ) -> tuple[dict[str, float], float]:
        """Return the selected positions and latest message age."""
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "JointStatesTeleop is not connected. Call connect() first."
            )
        with self._state_lock:
            positions = self._latest_positions.copy()
            sample_time = self._latest_sample_time
        if sample_time is None:
            raise RuntimeError("No complete JointState sample is available")
        return positions, time.monotonic() - sample_time

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._close_subscriber()
        self._connected = False
        logger.info("Disconnected JointStatesTeleop")

    def _close_subscriber(self) -> None:
        if self._subscriber is not None:
            self._subscriber.close()
            self._subscriber = None
