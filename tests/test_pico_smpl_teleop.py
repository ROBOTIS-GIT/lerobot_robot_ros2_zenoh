from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1_wbc import (
    AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES,
)
from lerobot_robot_ros2_zenoh.pico_smpl_teleop import (
    PicoSMPLTeleop,
    PicoSMPLTeleopConfig,
)


def test_pico_smpl_schema_matches_k1_server_action() -> None:
    teleop = PicoSMPLTeleop(PicoSMPLTeleopConfig(id="pico"))

    assert teleop.name == "pico_smpl"
    assert list(teleop.action_features) == (
        AI_SAPIENS_K1_WBC_SMPL_REFERENCE_NAMES
    )
    assert len(teleop.action_features) == 789
    assert not hasattr(teleop.config, "encoder_model")
