from pathlib import Path
from types import SimpleNamespace

from lerobot_robot_ros2_zenoh.k1_wbc_safety import (
    ArbiterState,
    CommandData,
)
from lerobot_robot_ros2_zenoh.k1_wbc_server import (
    DecodedCandidate,
    SafetyStateMachine,
    ServerConfig,
)


READY_POSE = (
    -0.18, 0.0, 0.0, 0.36, -0.18, 0.0,
    -0.18, 0.0, 0.0, 0.36, -0.18, 0.0,
    0.0,
    0.2, 0.25, 0.0, 0.95, 0.15,
    0.2, -0.25, 0.0, 0.95, -0.15,
)


def make_config(*, actuation_enabled=True):
    return ServerConfig(
        domain_id=30,
        router_ip="127.0.0.1",
        router_port=7447,
        model_dir=Path("/tmp"),
        model_step=110000,
        backend="onnxruntime",
        precision="fp32",
        input_source="vla",
        engine_cache_dir=Path("/tmp"),
        actuation_enabled=actuation_enabled,
        policy_rate_hz=50.0,
        control_rate_hz=100.0,
        token_timeout_s=0.12,
        joint_state_timeout_s=0.10,
        imu_timeout_s=0.10,
        source_timestamp_timeout_s=0.25,
        action_clip=20.0,
        ramp_seconds=1.5,
        max_tilt_rad=0.80,
        readiness_samples=5,
        action_topic="/lerobot/k1/action",
        smpl_reference_topic="/lerobot/k1/smpl_reference",
        joint_states_topic="/joint_states",
        imu_topic="/imu",
        command_topic="/commands",
        selected_command_topic="/selected",
        status_topic="/status",
        applied_action_topic="/applied",
        enable_service="/enable",
        reset_fault_service="/reset",
    )


def make_joint_state():
    from lerobot_robot_ros2_zenoh.k1_wbc_constants import K1_JOINT_NAMES

    return SimpleNamespace(
        name=list(K1_JOINT_NAMES),
        position=list(READY_POSE),
        velocity=[0.0] * 23,
    )


def make_imu():
    return SimpleNamespace(
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    )


def make_candidate(sequence):
    return DecodedCandidate(
        sequence=sequence,
        produced_monotonic=0.0,
        motion_token=(0.0,) * 64,
        command=CommandData(
            positions=READY_POSE,
            feedforward=(0.0,) * 23,
            kp=(20.0,) * 23,
            kd=(2.0,) * 23,
        ),
        inference_ms=1.0,
    )


def prepare_machine(*, actuation_enabled=True):
    machine = SafetyStateMachine(
        make_config(actuation_enabled=actuation_enabled)
    )
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence))
    return machine


def test_arming_requires_the_safety_worker_to_be_sole_publisher():
    machine = prepare_machine()
    success, message = machine.set_enabled(
        True,
        publisher_count=2,
        owner_matches=True,
    )
    assert not success
    assert "2 publishers" in message
    assert machine.state == ArbiterState.DISARMED


def test_arming_rejects_an_uninitialized_inference_worker():
    machine = prepare_machine()
    machine.inference_ready = False

    success, message = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )

    assert not success
    assert message == "inference worker is not ready"
    assert machine.state == ArbiterState.DISARMED


def test_active_candidate_becomes_safe_damping_when_stale():
    machine = prepare_machine()
    success, message = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    assert message == "ACTIVE"

    selected, applied = machine.tick(
        machine.last_candidate_time,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert applied == (0.0,) * 64

    machine.last_candidate_time -= 1.0
    selected, applied = machine.tick(
        machine.last_candidate_time + 1.0,
        publisher_count=1,
        owner_matches=True,
    )
    assert machine.state == ArbiterState.SAFE_DAMPING
    assert selected is not None
    assert selected.kp == (0.0,) * 23
    assert applied is None


def test_dry_run_cannot_arm():
    machine = prepare_machine(actuation_enabled=False)
    success, message = machine.set_enabled(
        True,
        publisher_count=0,
        owner_matches=False,
    )
    assert not success
    assert message == "actuation is disabled"


def test_decoder_failure_is_visible_and_latches_active_control():
    machine = prepare_machine()
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    machine.mark_decoder_failed()
    assert machine.state == ArbiterState.SAFE_DAMPING
    assert not machine.status(
        machine.last_candidate_time,
        publisher_count=1,
    )["decoder_alive"]
