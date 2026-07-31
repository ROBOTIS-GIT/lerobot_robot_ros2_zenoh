"""K1 GR00T-WBC motion-token source preset."""

from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig

from .config_ai_sapiens_k1_wbc import (
    AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES,
)
from .float32_multi_array_teleop import (
    Float32MultiArrayTeleop,
    Float32MultiArrayTeleopConfig,
)


@TeleoperatorConfig.register_subclass("k1_wbc_motion_token")
@dataclass
class K1WBCMotionTokenTeleopConfig(Float32MultiArrayTeleopConfig):
    """Read a PICO encoder or other 64D teleoperation action source."""

    topic: str = "/pico/k1/action"
    action_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES.copy()
    )
    connect_timeout_s: float = 2.0
    max_sample_age_s: float = 0.1


class K1WBCMotionTokenTeleop(Float32MultiArrayTeleop):
    """LeRobot teleoperator for a live K1 WBC token source."""

    config_class = K1WBCMotionTokenTeleopConfig
    name = "k1_wbc_motion_token"
