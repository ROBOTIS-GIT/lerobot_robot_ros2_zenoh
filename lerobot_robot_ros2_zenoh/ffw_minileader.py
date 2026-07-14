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


class FFWMiniLeader(Teleoperator):
    """Map A3 leader joint states to K1 upper-body position targets."""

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
        self._neutral_positions: dict[str, float] = {}
        self._latest_sample_time: float | None = None
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.connect_timeout_s <= 0.0:
            raise ValueError("connect_timeout_s must be positive")
        if self.config.sample_timeout_s <= 0.0:
            raise ValueError("sample_timeout_s must be positive")

        source_joints = set(self.config.joint_mapping)
        if source_joints != set(self.config.joint_scales):
            raise ValueError("joint_scales keys must match joint_mapping keys")
        if source_joints != set(self.config.joint_offsets):
            raise ValueError("joint_offsets keys must match joint_mapping keys")

        target_joints = set(self.config.joint_mapping.values())
        if target_joints != set(self.config.target_neutrals):
            raise ValueError(
                "target_neutrals keys must match joint_mapping target joints"
            )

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
            domain_id=self.config.domain_id,
            router_ip=self.config.router_ip,
            router_port=self.config.router_port,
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
            "Connected FFW mini leader on %s (domain_id=%s)",
            self.config.joint_states_topic,
            self.config.domain_id,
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
                if not self._neutral_positions:
                    self._neutral_positions = self._latest_positions.copy()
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

        positions, neutrals, sample_age = self.get_leader_snapshot()
        if sample_age > self.config.sample_timeout_s:
            raise RuntimeError(
                f"FFW mini leader sample is stale ({sample_age:.3f}s > "
                f"{self.config.sample_timeout_s:.3f}s)"
            )

        action = {}
        for source_joint, target_joint in self.config.joint_mapping.items():
            neutral = (
                neutrals[source_joint]
                if self.config.use_first_sample_as_zero
                else 0.0
            )
            target = (
                self.config.target_neutrals[target_joint]
                + self.config.joint_offsets[source_joint]
                + self.config.joint_scales[source_joint]
                * (positions[source_joint] - neutral)
            )
            action[f"{target_joint}.pos"] = target
        return action

    def get_leader_snapshot(
        self,
    ) -> tuple[dict[str, float], dict[str, float], float]:
        """Return raw positions, captured neutrals, and sample age."""
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "FFWMiniLeader is not connected. Call connect() first."
            )

        with self._state_lock:
            positions = self._latest_positions.copy()
            neutrals = self._neutral_positions.copy()
            sample_time = self._latest_sample_time

        if sample_time is None:
            raise RuntimeError("No FFW mini leader sample is available")
        return positions, neutrals, time.monotonic() - sample_time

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
