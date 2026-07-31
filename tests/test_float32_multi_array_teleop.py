import time
from types import SimpleNamespace

import pytest

from lerobot_robot_ros2_zenoh.config_ai_sapiens_k1_wbc import (
    AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES,
)
from lerobot_robot_ros2_zenoh.float32_multi_array_teleop import (
    Float32MultiArrayTeleop,
    Float32MultiArrayTeleopConfig,
)
from lerobot_robot_ros2_zenoh.k1_wbc_motion_token_teleop import (
    K1WBCMotionTokenTeleop,
    K1WBCMotionTokenTeleopConfig,
)


def test_k1_wbc_motion_token_preset() -> None:
    teleop = K1WBCMotionTokenTeleop(K1WBCMotionTokenTeleopConfig(id="test"))

    assert teleop.config.topic == "/pico/k1/action"
    assert (
        teleop.config.action_names
        == AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES
    )
    assert list(teleop.action_features) == AI_SAPIENS_K1_WBC_MOTION_TOKEN_NAMES


def test_vector_teleop_accepts_exact_finite_vector() -> None:
    teleop = Float32MultiArrayTeleop(
        Float32MultiArrayTeleopConfig(
            id="test",
            action_names=["token.0", "token.1"],
            max_sample_age_s=0.2,
        )
    )
    teleop._connected = True
    teleop._message_callback(SimpleNamespace(data=[0.25, -0.5]))

    assert teleop.get_action() == {"token.0": 0.25, "token.1": -0.5}


def test_vector_teleop_ignores_wrong_length() -> None:
    teleop = Float32MultiArrayTeleop(
        Float32MultiArrayTeleopConfig(
            id="test",
            action_names=["token.0", "token.1"],
        )
    )
    teleop._connected = True
    teleop._message_callback(SimpleNamespace(data=[0.25]))

    with pytest.raises(RuntimeError, match="No valid vector"):
        teleop.get_action()


def test_vector_teleop_rejects_stale_sample() -> None:
    teleop = Float32MultiArrayTeleop(
        Float32MultiArrayTeleopConfig(
            id="test",
            action_names=["token.0"],
            max_sample_age_s=0.1,
        )
    )
    teleop._connected = True
    teleop._latest_values = [0.25]
    teleop._latest_sample_time = time.monotonic() - 0.2

    with pytest.raises(RuntimeError, match="stale"):
        teleop.get_action()
