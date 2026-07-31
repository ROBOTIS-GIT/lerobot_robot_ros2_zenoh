"""LeRobot client for the K1 whole-body-control server."""

import json
import logging
import threading
import time
from typing import Any

from zenoh_ros2_sdk import (
    ROS2ServiceClient,
    ROS2Subscriber,
    load_message_type,
)

from .config_ai_sapiens_k1_wbc import (
    AISapiensK1WBCConfig,
    AISapiensK1WBCLatentConfig,
)
from .k1_wbc_ros_types import service_definitions
from .ros2_zenoh import ROS2Zenoh


logger = logging.getLogger(__name__)
STRING_TYPE = "std_msgs/msg/String"


class AISapiensK1WBC(ROS2Zenoh):
    """Publish K1 WBC inputs and require a live server status stream."""

    config_class = AISapiensK1WBCConfig
    name = "ai_sapiens_k1_wbc"

    def __init__(self, config: AISapiensK1WBCConfig):
        super().__init__(config)
        if config.server_connect_timeout_s <= 0.0:
            raise ValueError("server_connect_timeout_s must be positive")
        if config.server_status_timeout_s <= 0.0:
            raise ValueError("server_status_timeout_s must be positive")
        if config.service_timeout_s <= 0.0:
            raise ValueError("service_timeout_s must be positive")
        if config.expected_input_source not in ("smpl", "vla"):
            raise ValueError("expected_input_source must be smpl or vla")
        self._server_status_subscriber: ROS2Subscriber | None = None
        self._server_status_lock = threading.Lock()
        self._server_status_event = threading.Event()
        self._server_status: dict[str, Any] | None = None
        self._server_status_monotonic: float | None = None

    @property
    def server_status(self) -> dict[str, Any] | None:
        with self._server_status_lock:
            return (
                None
                if self._server_status is None
                else self._server_status.copy()
            )

    def connect(self, calibrate: bool = True) -> None:
        if not load_message_type(STRING_TYPE):
            raise RuntimeError(f"Failed to load {STRING_TYPE}")
        self._server_status_event.clear()
        self._server_status_subscriber = ROS2Subscriber(
            topic=self.config.server_status_topic,
            msg_type=STRING_TYPE,
            callback=self._server_status_callback,
            domain_id=self.config.domain_id,
            router_ip=self.config.router_ip,
            router_port=self.config.router_port,
        )
        try:
            super().connect(calibrate=calibrate)
            if (
                self.config.require_server_status
                and not self._server_status_event.wait(
                    timeout=self.config.server_connect_timeout_s
                )
            ):
                raise RuntimeError(
                    "No K1 LeRobot server status received from "
                    f"{self.config.server_status_topic} within "
                    f"{self.config.server_connect_timeout_s:.1f}s"
                )
            self._validate_server_status()
        except Exception:
            self.disconnect()
            raise
        logger.info(
            "Connected to K1 LeRobot server status on %s",
            self.config.server_status_topic,
        )

    def _server_status_callback(self, message: Any) -> None:
        try:
            status = json.loads(str(message.data))
            if not isinstance(status, dict) or "state" not in status:
                raise ValueError("status must be an object containing state")
            with self._server_status_lock:
                self._server_status = status
                self._server_status_monotonic = time.monotonic()
            self._server_status_event.set()
        except (TypeError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring invalid K1 LeRobot server status")

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        if self.config.require_server_status:
            with self._server_status_lock:
                status_time = self._server_status_monotonic
            if status_time is None:
                raise RuntimeError("No K1 LeRobot server status is available")
            status_age = time.monotonic() - status_time
            if status_age > self.config.server_status_timeout_s:
                raise RuntimeError(
                    f"K1 LeRobot server status is stale: {status_age:.3f}s "
                    f"(limit {self.config.server_status_timeout_s:.3f}s)"
                )
            self._validate_server_status()
        return super().send_action(action)

    def _validate_server_status(self) -> None:
        status = self.server_status
        if status is None:
            if self.config.require_server_status:
                raise RuntimeError("No K1 LeRobot server status is available")
            return
        model_step = int(status.get("model_step", -1))
        if (
            self.config.expected_model_step > 0
            and model_step != self.config.expected_model_step
        ):
            raise RuntimeError(
                "K1 LeRobot model mismatch: "
                f"client expects step {self.config.expected_model_step}, "
                f"server reports {model_step}"
            )
        input_source = str(status.get("input_source", ""))
        if (
            self.config.expected_input_source
            and input_source != self.config.expected_input_source
        ):
            raise RuntimeError(
                "K1 LeRobot input-source mismatch: "
                f"client expects {self.config.expected_input_source}, "
                f"server reports {input_source}"
            )

    def set_enabled(self, enabled: bool) -> str:
        """Arm the server or request its safe-damping state."""
        response = self._call_service(
            self.config.enable_service,
            "std_srvs/srv/SetBool",
            data=bool(enabled),
        )
        if response is None:
            raise RuntimeError("K1 LeRobot enable service timed out")
        if not bool(response.success):
            raise RuntimeError(str(response.message))
        return str(response.message)

    def reset_fault(self) -> str:
        """Clear a latched fault without arming the server."""
        response = self._call_service(
            self.config.reset_fault_service,
            "std_srvs/srv/Trigger",
        )
        if response is None:
            raise RuntimeError("K1 LeRobot reset service timed out")
        if not bool(response.success):
            raise RuntimeError(str(response.message))
        return str(response.message)

    def _call_service(self, name: str, service_type: str, **request):
        request_definition, response_definition = service_definitions(
            service_type
        )
        client = ROS2ServiceClient(
            service_name=name,
            srv_type=service_type,
            request_definition=request_definition,
            response_definition=response_definition,
            domain_id=self.config.domain_id,
            router_ip=self.config.router_ip,
            router_port=self.config.router_port,
            timeout=self.config.service_timeout_s,
        )
        try:
            return client.call(**request)
        finally:
            client.close()

    def disconnect(self) -> None:
        super().disconnect()
        if self._server_status_subscriber is not None:
            try:
                self._server_status_subscriber.close()
            finally:
                self._server_status_subscriber = None
        with self._server_status_lock:
            self._server_status = None
            self._server_status_monotonic = None
        self._server_status_event.clear()


class AISapiensK1WBCLatent(AISapiensK1WBC):
    """LeRobot client for checkpoint-specific 64D VLA actions."""

    config_class = AISapiensK1WBCLatentConfig
    name = "ai_sapiens_k1_wbc_latent"
