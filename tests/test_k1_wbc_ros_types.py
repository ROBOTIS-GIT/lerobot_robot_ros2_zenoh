from lerobot_robot_ros2_zenoh.k1_wbc_ros_types import (
    JOINT_IMPEDANCE_COMMAND_TYPE,
)
from lerobot_robot_ros2_zenoh.k1_wbc_server import _build_parser


def test_k1_command_contract_matches_ai_sapiens_public() -> None:
    assert (
        JOINT_IMPEDANCE_COMMAND_TYPE
        == "ai_sapiens_interfaces/msg/JointImpedanceCommand"
    )


def test_default_command_topic_matches_ai_sapiens_public(monkeypatch) -> None:
    monkeypatch.delenv("K1_WBC_COMMAND_TOPIC", raising=False)
    args = _build_parser().parse_args([])
    assert args.command_topic == "/joint_group_impedance_controller/commands"
