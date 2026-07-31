"""PICO raw-SMPL teleoperator for SBC-side GR00T-WBC encoding."""

import logging
from dataclasses import dataclass, field
import time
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

from .config_ai_sapiens_k1_wbc import (
    AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES,
)
from .k1_wbc_policy import (
    build_smpl_reference,
    encode_smpl_reference,
)


logger = logging.getLogger(__name__)


@TeleoperatorConfig.register_subclass("pico_smpl")
@dataclass
class PicoSMPLTeleopConfig(TeleoperatorConfig):
    """Relay the official PICO stream without running a model locally."""

    endpoint: str = "tcp://127.0.0.1:5556"
    connect_timeout_s: float = 10.0
    pico_timeout_s: float = 0.12
    action_names: list[str] = field(
        default_factory=lambda: (
            AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES.copy()
        )
    )


class PicoSMPLTeleop(Teleoperator):
    """Convert PICO packets into a timestamped raw-SMPL LeRobot action."""

    config_class = PicoSMPLTeleopConfig
    name = "pico_smpl"

    def __init__(self, config: PicoSMPLTeleopConfig):
        super().__init__(config)
        self.config = config
        self._connected = False
        self._receiver = None
        self._last_pose_sequence = -1
        self._validate_config()

    def _validate_config(self) -> None:
        if not self.config.endpoint:
            raise ValueError("endpoint cannot be empty")
        if (
            self.config.connect_timeout_s <= 0.0
            or self.config.pico_timeout_s <= 0.0
        ):
            raise ValueError("all timeouts must be positive")
        if self.config.action_names != (
            AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
        ):
            raise ValueError(
                "action_names must use the fixed raw-SMPL reference schema"
            )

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
        from .pico_protocol import PicoZMQReceiver

        self._receiver = PicoZMQReceiver(self.config.endpoint)
        deadline = time.monotonic() + self.config.connect_timeout_s
        try:
            while time.monotonic() < deadline:
                self._receiver.poll()
                if self._receiver.pose is not None:
                    self._connected = True
                    self.configure()
                    logger.info(
                        "Connected raw PICO SMPL relay to %s",
                        self.config.endpoint,
                    )
                    return
                time.sleep(0.01)
        except Exception:
            self.disconnect()
            raise
        self.disconnect()
        raise RuntimeError(
            "PICO pose stream was unavailable within "
            f"{self.config.connect_timeout_s:.1f}s"
        )

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "PicoSMPLTeleop is not connected. Call connect() first."
            )
        assert self._receiver is not None
        while self.is_connected:
            for error in self._receiver.poll():
                logger.warning(error)
            now = time.monotonic()
            if not self._pose_ready(now):
                time.sleep(0.002)
                continue
            if self._receiver.pose_sequence == self._last_pose_sequence:
                time.sleep(0.001)
                continue

            local_age = now - self._receiver.last_pose_monotonic
            tracking_age = (
                local_age
                if (
                    self._receiver.input_age_s is None
                    or self._receiver.input_age_s < 0.0
                )
                else self._receiver.input_age_s
            )
            reference = build_smpl_reference(
                self._receiver.pose,
                source_timestamp_s=self._receiver.last_pose_wall_time_s,
                sequence=self._receiver.pose_sequence,
                stream_mode=self._receiver.stream_mode,
                active=self._receiver.active,
                planner=self._receiver.planner_mode,
                tracking_connected=(
                    self._receiver.input_connected is not False
                ),
                tracking_frozen=self._receiver.input_tracking_frozen,
                tracking_age_s=tracking_age,
            )
            values = encode_smpl_reference(reference)
            self._last_pose_sequence = self._receiver.pose_sequence
            return {
                name: float(value)
                for name, value in zip(self.config.action_names, values)
            }
        raise DeviceNotConnectedError("PicoSMPLTeleop was disconnected")

    def _pose_ready(self, now: float) -> bool:
        receiver = self._receiver
        if (
            not receiver.active
            or receiver.stream_mode != 1
            or receiver.planner_mode
            or receiver.input_tracking_frozen
            or receiver.pose is None
            or receiver.last_pose_monotonic is None
            or receiver.last_pose_wall_time_s is None
        ):
            return False
        if (
            receiver.input_connected is False
            or (
                receiver.input_age_s is not None
                and receiver.input_age_s > self.config.pico_timeout_s
            )
            or now - receiver.last_pose_monotonic
            > self.config.pico_timeout_s
        ):
            return False
        return True

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
        if self._receiver is not None:
            self._receiver.close()
            self._receiver = None
        self._last_pose_sequence = -1
        logger.info("Disconnected raw PICO SMPL relay")
