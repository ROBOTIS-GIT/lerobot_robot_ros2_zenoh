from lerobot_robot_ros2_zenoh.ai_sapiens_k1 import AISapiensK1
from lerobot_robot_ros2_zenoh.ai_sapiens_k1_wbc import (
    AISapiensK1WBC,
    AISapiensK1WBCLatent,
)
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1 import AISapiensK1Config
from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1_wbc import (
    AISapiensK1WBCConfig,
    AISapiensK1WBCLatentConfig,
)
from lerobot_robot_ros2_zenoh.pico_smpl_teleop import (
    PicoSMPLTeleop,
    PicoSMPLTeleopConfig,
)
from lerobot.robots.utils import make_robot_from_config


def test_k1_config_and_device_class_names_match_lerobot_convention() -> None:
    assert AISapiensK1.config_class is AISapiensK1Config
    assert AISapiensK1.name == "ai_sapiens_k1"


def test_k1_wbc_config_and_device_class_names_match_lerobot_convention() -> None:
    assert AISapiensK1WBC.config_class is AISapiensK1WBCConfig
    assert AISapiensK1WBC.name == "ai_sapiens_k1_wbc"
    assert AISapiensK1WBCLatent.config_class is AISapiensK1WBCLatentConfig
    assert AISapiensK1WBCLatent.name == "ai_sapiens_k1_wbc_latent"


def test_current_lerobot_factory_discovers_k1_devices() -> None:
    legacy = make_robot_from_config(
        AISapiensK1Config(id="legacy", cameras={})
    )
    wbc = make_robot_from_config(
        AISapiensK1WBCConfig(id="wbc", cameras={})
    )
    latent = make_robot_from_config(
        AISapiensK1WBCLatentConfig(id="latent", cameras={})
    )

    assert isinstance(legacy, AISapiensK1)
    assert isinstance(wbc, AISapiensK1WBC)
    assert type(latent) is AISapiensK1WBCLatent


def test_pico_smpl_class_matches_lerobot_convention() -> None:
    assert PicoSMPLTeleop.config_class is PicoSMPLTeleopConfig
    assert PicoSMPLTeleop.name == "pico_smpl"
