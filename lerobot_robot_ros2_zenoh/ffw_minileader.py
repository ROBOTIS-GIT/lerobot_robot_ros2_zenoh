"""FFW A3 mini leader teleoperator using ROS 2 topics over Zenoh."""

import logging
import math
import threading
import time
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.teleoperators.teleoperator import Teleoperator
from zenoh_ros2_sdk import ROS2Subscriber, load_message_type

from .config_ffw_minileader import FFWMiniLeaderConfig


logger = logging.getLogger(__name__)
_K1_ELBOW_JOINTS = frozenset({"left_elbow_joint", "right_elbow_joint"})
_K1_REVERSED_JOINTS = frozenset(
    {"left_wrist_roll_joint", "right_wrist_roll_joint"}
)


class FFWMiniLeader(Teleoperator):
    """Map A3 positions to K1 with elbow offsets and reversed wrist rolls."""

    config_class = FFWMiniLeaderConfig
    name = "ffw_minileader"

    def __init__(self, config: FFWMiniLeaderConfig):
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
        if self.config.connect_timeout_s <= 0.0:
            raise ValueError("connect_timeout_s must be positive")
        if not math.isfinite(self.config.elbow_offset_deg):
            raise ValueError("elbow_offset_deg must be finite")
        if not self.config.joint_mapping:
            raise ValueError("joint_mapping cannot be empty")

    @property
    def action_features(self) -> dict[str, type]:
        return {
            f"{target_joint}.pos": float
            for target_joint in self.config.joint_mapping.values()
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
        self._subscriber = ROS2Subscriber(
            topic=self.config.joint_states_topic,
            msg_type="sensor_msgs/msg/JointState",
            callback=self._joint_state_callback,
        )

        if not self._first_sample.wait(timeout=self.config.connect_timeout_s):
            self._close_subscriber()
            raise RuntimeError(
                "No complete FFW mini leader joint state received from "
                f"{self.config.joint_states_topic} within "
                f"{self.config.connect_timeout_s:.1f}s"
            )

        self._connected = True
        self.configure()
        logger.info(
            "Connected FFW mini leader on %s",
            self.config.joint_states_topic,
        )

    def _joint_state_callback(self, msg: Any) -> None:
        try:
            positions = {
                name: float(position)
                for name, position in zip(msg.name, msg.position)
                if math.isfinite(float(position))
            }
            required = self.config.joint_mapping.keys()
            if not all(joint in positions for joint in required):
                return

            with self._state_lock:
                self._latest_positions = {
                    joint: positions[joint] for joint in required
                }
                self._latest_sample_time = time.monotonic()
            self._first_sample.set()
        except Exception:
            logger.exception("Failed to process FFW mini leader joint state")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "FFWMiniLeader is not connected. Call connect() first."
            )

        positions, _ = self.get_leader_snapshot()

        elbow_offset_rad = math.radians(self.config.elbow_offset_deg)
        action = {}
        for source_joint, target_joint in self.config.joint_mapping.items():
            target_position = positions[source_joint]
            if target_joint in _K1_REVERSED_JOINTS:
                target_position = -target_position
            if target_joint in _K1_ELBOW_JOINTS:
                target_position += elbow_offset_rad
            action[f"{target_joint}.pos"] = target_position
        return action

    def get_leader_snapshot(
        self,
    ) -> tuple[dict[str, float], float]:
        """Return raw positions and sample age."""
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "FFWMiniLeader is not connected. Call connect() first."
            )

        with self._state_lock:
            positions = self._latest_positions.copy()
            sample_time = self._latest_sample_time

        if sample_time is None:
            raise RuntimeError("No FFW mini leader sample is available")
        return positions, time.monotonic() - sample_time

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._close_subscriber()
        self._connected = False
        logger.info("Disconnected FFW mini leader")

    def _close_subscriber(self) -> None:
        if self._subscriber is not None:
            self._subscriber.close()
            self._subscriber = None
