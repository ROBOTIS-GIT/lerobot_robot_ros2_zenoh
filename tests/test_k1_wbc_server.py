from pathlib import Path
import logging
import queue
from types import SimpleNamespace

from lerobot_robot_ros2_zenoh.k1_wbc_safety import (
    ArbiterState,
    CommandData,
)
from lerobot_robot_ros2_zenoh.k1_wbc_server import (
    DecodedCandidate,
    SafetyStateMachine,
    ServerConfig,
    _queue_latest,
)

READY_POSE = (
    -0.18,
    0.0,
    0.0,
    0.36,
    -0.18,
    0.0,
    -0.18,
    0.0,
    0.0,
    0.36,
    -0.18,
    0.0,
    0.0,
    0.2,
    0.25,
    0.0,
    0.95,
    0.15,
    0.2,
    -0.25,
    0.0,
    0.95,
    -0.15,
)


def test_queue_latest_replaces_a_stale_candidate():
    output_queue = queue.Queue(maxsize=1)
    output_queue.put_nowait("old")

    assert _queue_latest(output_queue, "new")
    assert output_queue.get_nowait() == "new"


def test_queue_latest_drops_frame_if_multiprocessing_queue_stays_full():
    class FeederRaceQueue:
        def __init__(self):
            self.put_count = 0
            self.get_count = 0

        def put_nowait(self, _candidate):
            self.put_count += 1
            raise queue.Full

        def get_nowait(self):
            self.get_count += 1
            return "old"

    # Regression: the decoder previously propagated queue.Full and exited.
    output_queue = FeederRaceQueue()
    assert not _queue_latest(output_queue, "new")
    assert output_queue.get_count == 1
    assert output_queue.put_count == 2


def make_config(
    *,
    actuation_enabled=True,
    limits_log_only=False,
    position_limit_mode="reject",
    enforce_estimated_effort=True,
    enforce_transition_rate_limits=True,
):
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
        limits_log_only=limits_log_only,
        position_limit_mode=position_limit_mode,
        enforce_estimated_effort=enforce_estimated_effort,
        enforce_transition_rate_limits=enforce_transition_rate_limits,
        policy_rate_hz=50.0,
        control_rate_hz=100.0,
        token_timeout_s=0.12,
        joint_state_timeout_s=0.10,
        imu_timeout_s=0.10,
        source_timestamp_timeout_s=0.25,
        action_clip=20.0,
        ramp_seconds=1.5,
        transition_seconds=3.0,
        velocity_limit_scale=1.0,
        acceleration_limit_scale=1.0,
        arming_handshake_timeout_s=1.0,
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
    return SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))


def make_candidate(sequence, *, positions=READY_POSE):
    return DecodedCandidate(
        sequence=sequence,
        produced_monotonic=0.0,
        motion_token=(0.0,) * 64,
        command=CommandData(
            positions=positions,
            feedforward=(0.0,) * 23,
            kp=(20.0,) * 23,
            kd=(2.0,) * 23,
        ),
        inference_ms=1.0,
    )


def prepare_machine(*, actuation_enabled=True):
    machine = SafetyStateMachine(make_config(actuation_enabled=actuation_enabled))
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence))
    return machine


def test_simulation_position_limit_mode_clamps_without_latching():
    machine = SafetyStateMachine(make_config(position_limit_mode="clamp"))
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success

    out_of_range = list(READY_POSE)
    out_of_range[10] = 1.2
    machine.accept_candidate(make_candidate(6, positions=tuple(out_of_range)))

    assert machine.state == ArbiterState.ACTIVE
    assert not machine.fault_latched
    assert machine.latest_candidate is not None
    assert machine.latest_candidate.command.positions[10] == 0.7754
    status = machine.status(machine.last_candidate_time, publisher_count=1)
    assert status["position_limit_mode"] == "clamp"
    assert status["last_position_clamps"] == [
        {
            "index": 10,
            "name": "right_ankle_pitch_joint",
            "raw_target": 1.2,
            "clamped_target": 0.7754,
        }
    ]
    assert status["joint_diagnostics"][10]["raw_policy_target"] == 1.2


def test_simulation_position_limit_mode_clamps_trajectory_overshoot():
    machine = SafetyStateMachine(make_config(position_limit_mode="clamp"))
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    target = list(READY_POSE)
    target[10] = 1.2
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(target)))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    start = machine.transition_started_monotonic
    assert start is not None

    positions = list(READY_POSE)
    positions[10] = 0.774
    velocities = [0.0] * 23
    velocities[10] = 1.0
    machine.command_positions = tuple(positions)
    machine.command_velocities = tuple(velocities)
    machine.command_accelerations = (0.0,) * 23
    machine.command_time_monotonic = start
    now = start + 0.01
    machine.last_candidate_time = now
    machine.last_joint_time = now
    machine.last_imu_time = now

    selected, _ = machine.tick(
        now,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert selected.positions[10] == 0.7754
    assert machine.command_velocities is not None
    assert machine.command_velocities[10] == 0.0
    assert machine.state == ArbiterState.ACTIVE
    assert not machine.fault_latched


def test_simulation_can_disable_estimated_effort_faults():
    machine = SafetyStateMachine(
        make_config(enforce_estimated_effort=False)
    )
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence))

    high_velocity_state = make_joint_state()
    high_velocity_state.velocity[0] = 100.0
    machine.update_joint_state(high_velocity_state)
    success, message = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )

    assert success
    assert message == "ACTIVE"
    assert machine.state == ArbiterState.ACTIVE
    assert not machine.fault_latched
    status = machine.status(machine.last_candidate_time, publisher_count=1)
    assert not status["enforce_estimated_effort"]


def test_simulation_can_disable_transition_rate_limits():
    machine = SafetyStateMachine(
        make_config(enforce_transition_rate_limits=False)
    )
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    target = list(READY_POSE)
    target[13] += 2.0
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(target)))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    start = machine.transition_started_monotonic
    assert start is not None

    now = start + 1.5
    machine.last_candidate_time = now
    machine.last_joint_time = now
    machine.last_imu_time = now
    selected, _ = machine.tick(
        now,
        publisher_count=1,
        owner_matches=True,
    )

    assert selected is not None
    assert abs(selected.positions[13] - (READY_POSE[13] + 1.0)) < 1.0e-12
    status = machine.status(now, publisher_count=1)
    assert not status["transition"]["enforce_rate_limits"]


def test_log_only_mode_passes_position_and_effort_and_warns(caplog):
    machine = SafetyStateMachine(
        make_config(
            limits_log_only=True,
            position_limit_mode="reject",
        )
    )
    machine.update_joint_state(make_joint_state())
    positions = list(READY_POSE)
    positions[10] = 1.2
    feedforward = [0.0] * 23
    feedforward[10] = 120.0
    candidate = make_candidate(1, positions=tuple(positions))
    candidate = DecodedCandidate(
        sequence=candidate.sequence,
        produced_monotonic=candidate.produced_monotonic,
        motion_token=candidate.motion_token,
        command=CommandData(
            positions=candidate.command.positions,
            feedforward=tuple(feedforward),
            kp=candidate.command.kp,
            kd=candidate.command.kd,
        ),
        inference_ms=candidate.inference_ms,
    )

    with caplog.at_level(logging.WARNING):
        machine.accept_candidate(candidate)

    assert machine.latest_candidate is not None
    assert machine.latest_candidate.command.positions[10] == 1.2
    assert machine.latest_candidate.command.feedforward[10] == 120.0
    assert not machine.fault_latched
    assert "position_target" in caplog.text
    assert "feedforward_effort" in caplog.text
    assert "MONITOR_ONLY" in caplog.text
    status = machine.status(machine.last_candidate_time, publisher_count=1)
    assert status["limits_log_only"]
    assert not status["enforce_estimated_effort"]
    assert not status["transition"]["enforce_rate_limits"]
    assert status["limit_warning_count"] >= 2


def test_log_only_mode_warns_for_estimated_effort_velocity_and_acceleration(caplog):
    machine = SafetyStateMachine(make_config(limits_log_only=True))
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    target = list(READY_POSE)
    target[0] += 100.0
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(target)))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    start = machine.transition_started_monotonic
    assert start is not None
    now = start + 1.5
    machine.last_candidate_time = now
    machine.last_joint_time = now
    machine.last_imu_time = now

    with caplog.at_level(logging.WARNING):
        selected, _ = machine.tick(
            now,
            publisher_count=1,
            owner_matches=True,
        )

    assert selected is not None
    assert abs(selected.positions[0] - (READY_POSE[0] + 50.0)) < 1.0e-12
    assert "estimated_effort" in caplog.text
    assert "command_velocity" in caplog.text
    assert "command_acceleration" in caplog.text
    assert not machine.fault_latched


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


def test_enable_starts_from_measured_pose_then_smoothly_blends_to_policy():
    machine = SafetyStateMachine(make_config())
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    raw_target = list(READY_POSE)
    raw_target[13] += 0.5
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(raw_target)))

    success, message = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    assert message == "ACTIVE"
    assert machine.transition_started_monotonic is not None

    start = machine.transition_started_monotonic
    selected, _ = machine.tick(
        start,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert selected.positions == READY_POSE

    # The production transition requires all sources to remain fresh.
    machine.last_candidate_time = start + 1.5
    machine.last_joint_time = start + 1.5
    machine.last_imu_time = start + 1.5
    selected, _ = machine.tick(
        start + 1.5,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert READY_POSE[13] < selected.positions[13] < raw_target[13]

    machine.last_candidate_time = start + 3.0
    machine.last_joint_time = start + 3.0
    machine.last_imu_time = start + 3.0
    selected, _ = machine.tick(
        start + 3.0,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert selected.positions == tuple(raw_target)


def test_disarmed_status_reports_all_joint_raw_and_hold_diagnostics():
    machine = SafetyStateMachine(make_config(actuation_enabled=False))
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    raw_target = list(READY_POSE)
    raw_target[13] += 0.5
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(raw_target)))
    status = machine.status(machine.last_candidate_time, publisher_count=0)

    diagnostics = status["joint_diagnostics"]
    assert len(diagnostics) == 23
    assert diagnostics[13]["name"] == "left_shoulder_pitch_joint"
    assert diagnostics[13]["command_target"] == READY_POSE[13]
    assert diagnostics[13]["raw_policy_target"] == raw_target[13]
    assert diagnostics[13]["velocity_limit"] == 20.9
    assert diagnostics[13]["acceleration_limit"] == 20.9 / 3.0


def test_transition_respects_per_joint_velocity_and_acceleration_limits():
    machine = SafetyStateMachine(make_config())
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    raw_target = list(READY_POSE)
    raw_target[13] += 2.0
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(raw_target)))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    start = machine.transition_started_monotonic
    assert start is not None

    dt = 0.01
    machine.last_candidate_time = start + dt
    machine.last_joint_time = start + dt
    machine.last_imu_time = start + dt
    selected, _ = machine.tick(
        start + dt,
        publisher_count=1,
        owner_matches=True,
    )
    assert selected is not None
    assert machine.command_velocities is not None
    acceleration_limit = 20.9 / 3.0
    assert abs(machine.command_velocities[13]) <= acceleration_limit * dt
    assert abs(machine.command_velocities[13]) <= 20.9


def test_rate_limits_hold_for_repeated_100hz_updates_and_target_reversal():
    machine = SafetyStateMachine(make_config())
    machine.mark_inference_ready()
    machine.update_joint_state(make_joint_state())
    machine.update_imu(make_imu())
    target = list(READY_POSE)
    target[13] += 1.0
    for sequence in range(1, 6):
        machine.accept_candidate(make_candidate(sequence, positions=tuple(target)))
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    start = machine.transition_started_monotonic
    assert start is not None

    dt = 0.01
    for step in range(1, 301):
        if step == 100:
            target[13] = READY_POSE[13] - 1.0
            machine.accept_candidate(make_candidate(6, positions=tuple(target)))
        now = start + step * dt
        machine.last_candidate_time = now
        machine.last_joint_time = now
        machine.last_imu_time = now
        selected, _ = machine.tick(
            now,
            publisher_count=1,
            owner_matches=True,
        )
        assert selected is not None
        assert machine.command_velocities is not None
        assert machine.command_accelerations is not None
        assert abs(machine.command_velocities[13]) <= 20.9 + 1.0e-9
        assert abs(machine.command_accelerations[13]) <= 20.9 / 3.0 + 1.0e-9


def test_transition_rate_state_is_cleared_on_disable():
    machine = prepare_machine()
    success, _ = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    success, _ = machine.set_enabled(
        False,
        publisher_count=1,
        owner_matches=True,
    )
    assert success
    assert machine.command_positions is None
    assert machine.command_velocities is None
    assert machine.command_accelerations is None
    assert machine.command_time_monotonic is None


def test_enable_error_reports_every_failing_joint():
    machine = prepare_machine()
    state = make_joint_state()
    state.velocity[13] = 30.0
    state.velocity[18] = -30.0
    machine.update_joint_state(state)
    success, message = machine.set_enabled(
        True,
        publisher_count=1,
        owner_matches=True,
    )
    assert not success
    assert "2 failures" in message
    assert "left_shoulder_pitch_joint estimated effort" in message
    assert "right_shoulder_pitch_joint estimated effort" in message
