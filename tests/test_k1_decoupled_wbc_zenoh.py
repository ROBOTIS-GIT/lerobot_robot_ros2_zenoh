from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot_robot_ros2_zenoh import k1_decoupled_wbc_zenoh as runtime_module
from lerobot_robot_ros2_zenoh.k1_decoupled_wbc_core import load_config

CONFIG_PATH = (
    Path(runtime_module.__file__).with_name("config") / "k1_decoupled_wbc.yaml"
)


def _runtime() -> runtime_module.K1DecoupledWBCZenohRuntime:
    config = load_config(CONFIG_PATH)
    return runtime_module.K1DecoupledWBCZenohRuntime(
        config,
        model_path="/tmp/policy.pt",
        device="cpu",
        publish_commands=True,
        router_ip="127.0.0.1",
        router_port=7447,
        domain_id=30,
        policy=lambda observation: np.zeros(13, dtype=np.float32),
    )


def test_custom_message_definition_is_exact_ai_sapiens_contract() -> None:
    bundled = runtime_module.joint_impedance_definition_path().read_text(
        encoding="utf-8"
    )
    assert "std_msgs/Header header" in bundled
    assert [line.split("#", 1)[0].strip() for line in bundled.splitlines()] == [
        "std_msgs/Header header",
        "",
        "float64[] positions",
        "float64[] feedforward",
        "float64[] kp",
        "float64[] kd",
    ]
    config = load_config(CONFIG_PATH)
    assert config["zenoh"]["joint_impedance_type_hash"] == (
        "RIHS01_edf990e14e4e0f41ad9b11df2a65a7983f326e7198e312f069c23fc342ff4139"
    )


def test_runtime_module_has_no_rclpy_dependency() -> None:
    source = Path(runtime_module.__file__).read_text(encoding="utf-8")
    assert "import rclpy" not in source
    assert "from rclpy" not in source


def test_callbacks_and_tick_merge_23_joint_command() -> None:
    runtime = _runtime()
    config = runtime.config
    q = np.asarray(config["joints"]["default_positions"], dtype=np.float64)
    names = config["joints"]["lower"] + config["joints"]["upper"]

    runtime._joint_state_callback(
        SimpleNamespace(name=names, position=q, velocity=np.zeros(23))
    )
    runtime._imu_callback(
        SimpleNamespace(
            angular_velocity=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
    )
    runtime._upper_body_callback(
        SimpleNamespace(
            joint_names=config["joints"]["upper"],
            points=[SimpleNamespace(positions=q[13:])],
        )
    )
    runtime._joystick_callback(SimpleNamespace(data=[0.0] * 6))

    commands = []
    states = []
    runtime._publish_command = commands.append
    runtime._publish_velocity = lambda command: None
    runtime._publish_state = states.append
    runtime.control_tick()

    assert states == ["ACTIVE"]
    assert len(commands) == 1
    assert commands[0].positions.shape == (23,)
    assert commands[0].feedforward.shape == (23,)
    assert commands[0].kp.shape == (23,)
    assert commands[0].kd.shape == (23,)


def test_cli_exposes_router_and_ros_domain_without_ros_args() -> None:
    options = runtime_module._parse_args(
        ["--router-ip", "192.168.1.2", "--router-port", "7448", "--domain-id", "30"]
    )

    assert options.router_ip == "192.168.1.2"
    assert options.router_port == 7448
    assert options.domain_id == 30


def test_model_path_uses_cli_then_environment(monkeypatch, tmp_path) -> None:
    config = load_config(CONFIG_PATH)
    environment_model = tmp_path / "environment-policy.pt"
    cli_model = tmp_path / "cli-policy.pt"
    monkeypatch.setenv("K1_WBC_MODEL", str(environment_model))

    assert runtime_module._resolve_model_path(None, config) == environment_model
    assert runtime_module._resolve_model_path(str(cli_model), config) == cli_model


def test_model_path_is_required(monkeypatch) -> None:
    config = load_config(CONFIG_PATH)
    monkeypatch.delenv("K1_WBC_MODEL", raising=False)

    with np.testing.assert_raises_regex(ValueError, "--model"):
        runtime_module._resolve_model_path(None, config)
