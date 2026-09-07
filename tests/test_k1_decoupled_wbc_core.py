import os
from pathlib import Path

import numpy as np
import pytest

from lerobot_robot_ros2_zenoh import k1_decoupled_wbc_core as core

CONFIG_PATH = Path(core.__file__).with_name("config") / "k1_decoupled_wbc.yaml"


def test_deployment_config_has_exact_policy_contract() -> None:
    config = core.load_config(CONFIG_PATH)

    assert config["policy"]["observation_dim"] == 390
    assert config["policy"]["action_dim"] == 13
    assert len(config["joints"]["lower"] + config["joints"]["upper"]) == 23
    assert config["joints"]["soft_position_limit_factor"] == pytest.approx(0.9)
    assert config["topics"]["joint_command"] == (
        "/joint_group_impedance_controller/commands"
    )


def test_term_history_is_term_major_and_replicates_first_frame() -> None:
    history = core.TermMajorHistory(history_length=5)
    first = {
        name: np.full(dim, index + 1, dtype=np.float32)
        for index, (name, dim) in enumerate(core.TERM_DIMS.items())
    }
    observation = history.append(first)

    assert observation.shape == (390,)
    cursor = 0
    for index, dim in enumerate(core.TERM_DIMS.values()):
        width = dim * 5
        assert np.all(observation[cursor : cursor + width] == index + 1)
        cursor += width

    second = {name: values + 10.0 for name, values in first.items()}
    observation = history.append(second)
    first_term = observation[:15].reshape(5, 3)
    assert np.all(first_term[:4] == 1.0)
    assert np.all(first_term[4] == 11.0)


def test_a2_gimbals_scale_to_asymmetric_policy_ranges() -> None:
    mapper = core.A2JoystickVelocityMapper(core.load_config(CONFIG_PATH)["joystick"])
    command = mapper.map([0.5, -0.5, 0.0, 0.5, 0.0, 0.0])

    # Match RadioMaster Pocket physical directions after accounting for the
    # A2 publisher's upstream reversal of both left joystick axes.
    assert command == pytest.approx([0.5, 0.15, -0.5])
    assert mapper.map([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])[0] == pytest.approx(1.0)


def test_projected_gravity_matches_ai_sapiens_convention() -> None:
    assert core.projected_gravity_from_xyzw([0.0, 0.0, 0.0, 1.0]) == pytest.approx(
        [0.0, 0.0, -1.0]
    )
    half = np.sqrt(0.5)
    assert core.projected_gravity_from_xyzw([half, 0.0, 0.0, half]) == pytest.approx(
        [0.0, -1.0, 0.0], abs=1.0e-6
    )


def test_upper_rate_limiter_enforces_training_speed() -> None:
    limiter = core.UpperBodyRateLimiter(1.5, size=2)
    limiter.reset([0.0, 0.0])

    assert limiter.update([1.0, -1.0], 0.02) == pytest.approx([0.03, -0.03])


def test_wbc_merges_lower_policy_and_upper_target() -> None:
    config = core.load_config(CONFIG_PATH)

    def fake_policy(observation: np.ndarray) -> np.ndarray:
        assert observation.shape == (390,)
        return np.arange(13, dtype=np.float32) * 0.01

    wbc = core.DecoupledWBC(config, fake_policy)
    default_q = np.asarray(config["joints"]["default_positions"], dtype=np.float32)
    upper = default_q[13:].copy()
    observation, action, command = wbc.step(
        base_ang_vel=[0.0, 0.0, 0.0],
        projected_gravity=[0.0, 0.0, -1.0],
        velocity_command=[0.1, -0.1, 0.2],
        upper_body_target=upper,
        joint_position=default_q,
        joint_velocity=np.zeros(23),
    )

    assert observation.shape == (390,)
    assert action.shape == (13,)
    assert command.positions[:13] == pytest.approx(default_q[:13] + 0.25 * action)
    assert command.positions[13:] == pytest.approx(upper)
    assert command.feedforward == pytest.approx(np.zeros(23))
    assert len(command.kp) == len(command.kd) == 23


def test_wbc_clamps_policy_target_to_soft_limit_and_reports_diagnostics() -> None:
    config = core.load_config(CONFIG_PATH)

    def saturating_policy(_observation: np.ndarray) -> np.ndarray:
        action = np.zeros(13, dtype=np.float32)
        action[5] = 3.0
        return action

    wbc = core.DecoupledWBC(config, saturating_policy)
    default_q = np.asarray(config["joints"]["default_positions"], dtype=np.float32)

    _, _, command = wbc.step(
        base_ang_vel=[0.0, 0.0, 0.0],
        projected_gravity=[0.0, 0.0, -1.0],
        velocity_command=[0.5, -0.1, 0.25],
        upper_body_target=default_q[13:],
        joint_position=default_q,
        joint_velocity=np.zeros(23),
    )

    assert command.positions[5] == pytest.approx(0.47124)
    assert wbc.last_saturation_message is not None
    message = wbc.last_saturation_message
    assert "left_ankle_roll_joint" in message
    assert "policy_action=+3.000000" in message
    assert "raw_target=+0.750000 rad/+42.97 deg" in message
    assert "clamped_target=+0.471240 rad/+27.00 deg" in message
    assert "soft_allowed=[-0.471240, +0.471240] rad" in message
    assert "excess=0.278760 rad/15.97 deg" in message
    assert "all_policy_actions=" in message
    assert "velocity_command=[ 0.5 ,-0.1 , 0.25]" in message


def test_supplied_torchscript_policy_checksum_and_shape() -> None:
    config = core.load_config(CONFIG_PATH)
    configured_model = os.environ.get("K1_WBC_MODEL")
    if not configured_model:
        pytest.skip("set K1_WBC_MODEL to validate the external policy artifact")
    model_path = Path(configured_model).expanduser()
    if not model_path.exists():
        pytest.skip("K1_WBC_MODEL does not exist")
    pytest.importorskip("torch")

    policy = core.TorchScriptPolicy(
        model_path,
        expected_sha256=config["policy"]["model_sha256"],
    )
    output = policy(np.zeros(390, dtype=np.float32))

    assert output.shape == (13,)
    assert np.all(np.isfinite(output))
