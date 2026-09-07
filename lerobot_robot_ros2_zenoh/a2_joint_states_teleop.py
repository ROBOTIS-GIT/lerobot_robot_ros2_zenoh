"""Raw A2 leader to K1 upper-body LeRobot teleoperator."""

import math
import time
from dataclasses import dataclass, field
from typing import Any

from lerobot.teleoperators.config import TeleoperatorConfig

from .a2_k1_mapping import map_a2_to_k1
from .config_ai_sapiens_k1 import AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
from .joint_states_teleop import JointStatesTeleop, JointStatesTeleopConfig


@TeleoperatorConfig.register_subclass("a2_joint_states")
@dataclass
class A2JointStatesTeleopConfig(JointStatesTeleopConfig):
    """Read raw A2 joints and expose mapped K1 upper-body targets.

    ``input_is_k1_target`` preserves compatibility with a pre-mapped
    ``/leader/k1_upper_body_action`` publisher when explicitly requested.
    The default works directly with a raw A2 ``JointState`` publisher and
    does not add trigger gating or adaptive/slow-start behavior.
    """

    joint_states_topic: str = "/leader/joint_states"
    joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES.copy()
    )
    input_is_k1_target: bool = False
    elbow_offset_deg: float = 90.0


class A2JointStatesTeleop(JointStatesTeleop):
    """Map raw A2 joint feedback into the canonical K1 action order."""

    config_class = A2JointStatesTeleopConfig
    name = "a2_joint_states"

    def _validate_config(self) -> None:
        super()._validate_config()
        if not math.isfinite(self.config.elbow_offset_deg):
            raise ValueError("elbow_offset_deg must be finite")

    def _joint_state_callback(self, message: Any) -> None:
        if self.config.input_is_k1_target:
            super()._joint_state_callback(message)
            return

        try:
            source_positions = {
                name: float(position)
                for name, position in zip(message.name, message.position)
                if math.isfinite(float(position))
            }
            mapped = map_a2_to_k1(
                source_positions,
                elbow_offset_deg=self.config.elbow_offset_deg,
            )
            if not all(joint in mapped for joint in self.config.joint_names):
                return
            with self._state_lock:
                self._latest_positions = {
                    joint: mapped[joint] for joint in self.config.joint_names
                }
                self._latest_sample_time = time.monotonic()
            self._first_sample.set()
        except (KeyError, ValueError):
            # Partial JointState messages are normal while broadcasters start.
            return
