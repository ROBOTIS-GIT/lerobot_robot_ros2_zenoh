"""A2-produced K1 upper-body action preset for JointStatesTeleop."""

from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig

from .config_ai_sapiens_k1 import AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
from .joint_states_teleop import JointStatesTeleop, JointStatesTeleopConfig


@TeleoperatorConfig.register_subclass("a2_joint_states")
@dataclass
class A2JointStatesTeleopConfig(JointStatesTeleopConfig):
    """Read the final K1 targets published by the A2 operator package."""

    joint_states_topic: str = "/leader/k1_upper_body_action"
    joint_names: list[str] = field(
        default_factory=lambda: AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES.copy()
    )


class A2JointStatesTeleop(JointStatesTeleop):
    """A2 preset backed entirely by the generic JointStatesTeleop."""

    config_class = A2JointStatesTeleopConfig
    name = "a2_joint_states"
