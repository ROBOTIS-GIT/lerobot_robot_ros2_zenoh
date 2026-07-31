"""Generic ROS 2 Float32MultiArray teleoperator for LeRobot."""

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
FLOAT32_MULTI_ARRAY_TYPE = "std_msgs/msg/Float32MultiArray"


@TeleoperatorConfig.register_subclass("float32_multi_array")
@dataclass
class Float32MultiArrayTeleopConfig(TeleoperatorConfig):
    """Expose a fixed-length float array as named LeRobot actions."""

    domain_id: int = 30
    router_ip: str = "127.0.0.1"
    router_port: int = 7447
    topic: str = "/lerobot/vector_action"
    action_names: list[str] = field(default_factory=list)
    connect_timeout_s: float = 5.0
    max_sample_age_s: float = 0.2


class Float32MultiArrayTeleop(Teleoperator):
    """Read finite, fixed-length actions from a Float32MultiArray topic."""

    config_class = Float32MultiArrayTeleopConfig
    name = "float32_multi_array"

    def __init__(self, config: Float32MultiArrayTeleopConfig):
        super().__init__(config)
        self.config = config
        self._subscriber: ROS2Subscriber | None = None
        self._connected = False
        self._state_lock = threading.Lock()
        self._first_sample = threading.Event()
        self._latest_values: list[float] | None = None
        self._latest_sample_time: float | None = None
        self._validate_config()

    def _validate_config(self) -> None:
        if not self.config.topic:
            raise ValueError("topic cannot be empty")
        if not 0 <= self.config.domain_id <= 232:
            raise ValueError("domain_id must be in [0, 232]")
        if not self.config.router_ip:
            raise ValueError("router_ip cannot be empty")
        if not 0 < self.config.router_port <= 65535:
            raise ValueError("router_port must be in [1, 65535]")
        if not self.config.action_names:
            raise ValueError("action_names cannot be empty")
        if len(set(self.config.action_names)) != len(
            self.config.action_names
        ):
            raise ValueError("action_names cannot contain duplicates")
        if self.config.connect_timeout_s <= 0.0:
            raise ValueError("connect_timeout_s must be positive")
        if self.config.max_sample_age_s <= 0.0:
            raise ValueError("max_sample_age_s must be positive")

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.config.action_names, float)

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
        if not load_message_type(FLOAT32_MULTI_ARRAY_TYPE):
            raise RuntimeError(f"Failed to load {FLOAT32_MULTI_ARRAY_TYPE}")

        self._first_sample.clear()
        try:
            self._subscriber = ROS2Subscriber(
                topic=self.config.topic,
                msg_type=FLOAT32_MULTI_ARRAY_TYPE,
                callback=self._message_callback,
                domain_id=self.config.domain_id,
                router_ip=self.config.router_ip,
                router_port=self.config.router_port,
            )
        except Exception:
            self._close_subscriber()
            raise

        if not self._first_sample.wait(timeout=self.config.connect_timeout_s):
            self._close_subscriber()
            raise RuntimeError(
                f"No valid vector action received from {self.config.topic} "
                f"within {self.config.connect_timeout_s:.1f}s"
            )

        self._connected = True
        self.configure()
        logger.info(
            "Connected Float32MultiArrayTeleop to %s", self.config.topic
        )

    def _message_callback(self, message: Any) -> None:
        try:
            values = [float(value) for value in message.data]
            if len(values) != len(self.config.action_names):
                logger.warning(
                    "Ignoring vector action with length %d; expected %d",
                    len(values),
                    len(self.config.action_names),
                )
                return
            if not all(math.isfinite(value) for value in values):
                logger.warning("Ignoring vector action with non-finite values")
                return
            with self._state_lock:
                self._latest_values = values
                self._latest_sample_time = time.monotonic()
            self._first_sample.set()
        except Exception:
            logger.exception("Failed to process Float32MultiArray input")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "Float32MultiArrayTeleop is not connected. Call connect() first."
            )
        with self._state_lock:
            values = (
                None
                if self._latest_values is None
                else self._latest_values.copy()
            )
            sample_time = self._latest_sample_time
        if values is None or sample_time is None:
            raise RuntimeError("No valid vector action sample is available")
        sample_age = time.monotonic() - sample_time
        if sample_age > self.config.max_sample_age_s:
            raise RuntimeError(
                f"Vector action sample is stale: {sample_age:.3f}s old "
                f"(limit {self.config.max_sample_age_s:.3f}s)"
            )
        return dict(zip(self.config.action_names, values))

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._close_subscriber()
        self._connected = False
        logger.info("Disconnected Float32MultiArrayTeleop")

    def _close_subscriber(self) -> None:
        if self._subscriber is not None:
            self._subscriber.close()
            self._subscriber = None
