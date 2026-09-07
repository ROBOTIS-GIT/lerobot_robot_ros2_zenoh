"""Pure K1 decoupled WBC observation, mapping, and command logic."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

TERM_DIMS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_command": 3,
    "upper_body_target": 10,
    "joint_pos_rel": 23,
    "joint_vel_rel": 23,
    "previous_lower_action": 13,
}


@dataclass(frozen=True)
class JointCommand:
    """Arrays matching ai_sapiens_interfaces/JointImpedanceCommand."""

    positions: np.ndarray
    feedforward: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


def load_config(path: str | Path) -> dict:
    """Load and validate the fixed deployment metadata."""
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError(
            "PyYAML is required for the WBC runtime; install the 'wbc' extra"
        ) from error

    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    policy = config["policy"]
    joints = config["joints"]
    lower = list(joints["lower"])
    upper = list(joints["upper"])
    if len(lower) != 13 or len(upper) != 10:
        raise ValueError("expected 13 lower and 10 upper joints")
    if len(set(lower + upper)) != 23:
        raise ValueError("joint names must be unique")
    for key in ("default_positions", "kp", "kd", "position_lower", "position_upper"):
        if len(joints[key]) != 23:
            raise ValueError(f"joints.{key} must contain 23 values")
    for key in ("upper_command_lower", "upper_command_upper"):
        if len(joints[key]) != 10:
            raise ValueError(f"joints.{key} must contain 10 values")
    soft_limit_factor = float(joints["soft_position_limit_factor"])
    if not 0.0 < soft_limit_factor <= 1.0:
        raise ValueError("joints.soft_position_limit_factor must be in (0, 1]")
    expected_dim = int(policy["history_length"]) * sum(TERM_DIMS.values())
    if int(policy["observation_dim"]) != expected_dim:
        raise ValueError(
            f"observation_dim must be {expected_dim}, got {policy['observation_dim']}"
        )
    if int(policy["action_dim"]) != len(lower):
        raise ValueError("policy action_dim must match lower joint count")
    return config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reorder_named_values(
    names: Sequence[str],
    values: Sequence[float],
    expected_names: Sequence[str],
) -> np.ndarray:
    """Reorder values by joint name and reject missing/non-finite data."""
    if len(values) < len(names):
        raise ValueError("value array is shorter than the name array")
    lookup = {name: float(values[index]) for index, name in enumerate(names)}
    missing = [name for name in expected_names if name not in lookup]
    if missing:
        raise KeyError(f"missing joints: {missing}")
    result = np.asarray([lookup[name] for name in expected_names], dtype=np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("joint values contain NaN or infinity")
    return result


def projected_gravity_from_xyzw(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    """Project world [0, 0, -1] into body frame, matching AI Sapiens."""
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm([w, x, y, z]))
    if not np.isfinite(norm) or norm < 1.0e-8:
        raise ValueError("IMU quaternion is invalid")
    w, x, y, z = (np.asarray([w, x, y, z]) / norm).tolist()
    result = np.asarray(
        [
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ],
        dtype=np.float32,
    )
    return result


def scale_unit_to_range(value: float, limits: Sequence[float]) -> float:
    """Scale [-1, 1] to an asymmetric [min, max] policy range."""
    lower, upper = (float(limits[0]), float(limits[1]))
    normalized = float(np.clip(value, -1.0, 1.0))
    return normalized * upper if normalized >= 0.0 else -normalized * lower


class A2JoystickVelocityMapper:
    """YAML-driven A2 gimbal mapping equivalent to Radiomaster channels."""

    OUTPUT_KEYS = ("linear_x", "linear_y", "angular_z")

    def __init__(self, config: Mapping) -> None:
        self.layout = {key: int(value) for key, value in config["layout"].items()}
        velocity = config["velocity_command"]
        self.channels = velocity["channels"]
        self.ranges = velocity["ranges"]
        self.deadzone = float(config.get("axis_deadzone", 0.0))
        if not 0.0 <= self.deadzone < 1.0:
            raise ValueError("joystick axis_deadzone must be in [0, 1)")
        for key in self.OUTPUT_KEYS:
            axis = self.channels[key]["axis"]
            if axis not in self.layout:
                raise ValueError(f"unknown joystick axis {axis!r}")

    def map(self, sample: Sequence[float]) -> np.ndarray:
        values = np.asarray(sample, dtype=np.float64)
        required_size = max(self.layout.values()) + 1
        if values.size < required_size or not np.all(np.isfinite(values)):
            raise ValueError("A2 joystick sample is incomplete or non-finite")
        output = []
        for key in self.OUTPUT_KEYS:
            channel = self.channels[key]
            value = float(values[self.layout[channel["axis"]]])
            if bool(channel.get("invert", False)):
                value = -value
            if abs(value) <= self.deadzone:
                value = 0.0
            elif self.deadzone > 0.0:
                value = (
                    np.sign(value)
                    * (abs(value) - self.deadzone)
                    / (1.0 - self.deadzone)
                )
            output.append(scale_unit_to_range(value, self.ranges[key]))
        return np.asarray(output, dtype=np.float32)


class TermMajorHistory:
    """Isaac Lab term-major, oldest-to-newest observation history."""

    def __init__(self, history_length: int = 5) -> None:
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        self.history_length = int(history_length)
        self._values: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._values.clear()

    def append(self, terms: Mapping[str, Sequence[float]]) -> np.ndarray:
        for name, dim in TERM_DIMS.items():
            value = np.asarray(terms[name], dtype=np.float32).reshape(-1)
            if value.shape != (dim,) or not np.all(np.isfinite(value)):
                raise ValueError(
                    f"observation term {name} must be finite shape ({dim},)"
                )
            if name not in self._values:
                self._values[name] = np.repeat(
                    value[None, :], self.history_length, axis=0
                )
            else:
                self._values[name][:-1] = self._values[name][1:]
                self._values[name][-1] = value
        return np.concatenate(
            [self._values[name].reshape(-1) for name in TERM_DIMS]
        ).astype(np.float32, copy=False)


class UpperBodyRateLimiter:
    """Apply the training-time 1.5 rad/s A2 target speed contract."""

    def __init__(self, max_rate_rad_s: float, size: int = 10) -> None:
        if max_rate_rad_s <= 0.0:
            raise ValueError("max_rate_rad_s must be positive")
        self.max_rate_rad_s = float(max_rate_rad_s)
        self.size = int(size)
        self.value: np.ndarray | None = None

    def reset(self, value: Sequence[float] | None = None) -> None:
        self.value = (
            None if value is None else np.asarray(value, dtype=np.float32).copy()
        )

    def update(self, target: Sequence[float], dt_s: float) -> np.ndarray:
        target_array = np.asarray(target, dtype=np.float32).reshape(-1)
        if target_array.shape != (self.size,) or not np.all(np.isfinite(target_array)):
            raise ValueError(f"upper target must be finite shape ({self.size},)")
        if self.value is None:
            self.value = target_array.copy()
            return self.value.copy()
        max_delta = self.max_rate_rad_s * float(dt_s)
        self.value += np.clip(target_array - self.value, -max_delta, max_delta)
        return self.value.copy()


class TorchScriptPolicy:
    """Deterministic policy.pt runner with artifact checksum validation."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_sha256: str,
        input_dim: int = 390,
        output_dim: int = 13,
        device: str = "cpu",
    ) -> None:
        model_path = Path(path).expanduser().resolve()
        actual_sha256 = sha256_file(model_path)
        if actual_sha256 != expected_sha256:
            mismatch = (
                f"policy checksum mismatch: expected {expected_sha256}, "
                f"got {actual_sha256}"
            )
            raise ValueError(mismatch)
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required to load policy.pt") from error
        self._torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        probe = self(np.zeros(self.input_dim, dtype=np.float32))
        if probe.shape != (self.output_dim,):
            raise ValueError(
                f"policy output shape is {probe.shape}, expected ({self.output_dim},)"
            )

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float32).reshape(-1)
        if values.shape != (self.input_dim,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"policy observation must be finite shape ({self.input_dim},)"
            )
        with self._torch.inference_mode():
            tensor = self._torch.from_numpy(values[None, :]).to(self.device)
            output = self.model(tensor).detach().to("cpu").numpy().reshape(-1)
        output = output.astype(np.float32, copy=False)
        if output.shape != (self.output_dim,) or not np.all(np.isfinite(output)):
            raise ValueError("policy produced invalid actions")
        return output


class DecoupledWBC:
    """Build 390-D observations and merge 13-D policy + 10-D A2 targets."""

    def __init__(
        self, config: Mapping, policy: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        self.config = config
        policy_config = config["policy"]
        joint_config = config["joints"]
        self.joint_names = tuple(joint_config["lower"] + joint_config["upper"])
        self.default_q = np.asarray(joint_config["default_positions"], dtype=np.float32)
        self.kp = np.asarray(joint_config["kp"], dtype=np.float64)
        self.kd = np.asarray(joint_config["kd"], dtype=np.float64)
        self.position_lower = np.asarray(
            joint_config["position_lower"], dtype=np.float32
        )
        self.position_upper = np.asarray(
            joint_config["position_upper"], dtype=np.float32
        )
        self.lower_count = len(joint_config["lower"])
        soft_limit_factor = float(joint_config["soft_position_limit_factor"])
        lower_midpoint = 0.5 * (
            self.position_lower[: self.lower_count]
            + self.position_upper[: self.lower_count]
        )
        lower_half_range = (
            0.5
            * soft_limit_factor
            * (
                self.position_upper[: self.lower_count]
                - self.position_lower[: self.lower_count]
            )
        )
        self.lower_soft_position_lower = lower_midpoint - lower_half_range
        self.lower_soft_position_upper = lower_midpoint + lower_half_range
        self.action_scale = float(policy_config["action_scale"])
        self.policy = policy
        self.history = TermMajorHistory(int(policy_config["history_length"]))
        self.previous_action = np.zeros(
            int(policy_config["action_dim"]), dtype=np.float32
        )
        self.last_saturation_message: str | None = None

    def reset(self) -> None:
        self.history.reset()
        self.previous_action.fill(0.0)
        self.last_saturation_message = None

    def step(
        self,
        *,
        base_ang_vel: Sequence[float],
        projected_gravity: Sequence[float],
        velocity_command: Sequence[float],
        upper_body_target: Sequence[float],
        joint_position: Sequence[float],
        joint_velocity: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, JointCommand]:
        q = np.asarray(joint_position, dtype=np.float32).reshape(-1)
        dq = np.asarray(joint_velocity, dtype=np.float32).reshape(-1)
        upper = np.asarray(upper_body_target, dtype=np.float32).reshape(-1)
        if q.shape != (23,) or dq.shape != (23,) or upper.shape != (10,):
            raise ValueError("expected q/dq/upper shapes (23,)/(23,)/(10,)")
        observation = self.history.append(
            {
                "base_ang_vel": base_ang_vel,
                "projected_gravity": projected_gravity,
                "velocity_command": velocity_command,
                "upper_body_target": upper,
                "joint_pos_rel": q - self.default_q,
                "joint_vel_rel": dq,
                "previous_lower_action": self.previous_action,
            }
        )
        action = np.asarray(self.policy(observation), dtype=np.float32).reshape(-1)
        if action.shape != (13,) or not np.all(np.isfinite(action)):
            raise ValueError("policy action must be finite shape (13,)")
        raw_lower_desired = (
            self.default_q[: self.lower_count] + self.action_scale * action
        )
        lower_desired = np.clip(
            raw_lower_desired,
            self.lower_soft_position_lower,
            self.lower_soft_position_upper,
        )
        saturated = np.flatnonzero(lower_desired != raw_lower_desired)
        if saturated.size:
            details = []
            for index in saturated:
                raw_target = float(raw_lower_desired[index])
                clamped_target = float(lower_desired[index])
                excess = abs(raw_target - clamped_target)
                details.append(
                    f"{self.joint_names[index]}("
                    f"policy_action={float(action[index]):+.6f}, "
                    f"measured={float(q[index]):+.6f} rad/"
                    f"{float(np.degrees(q[index])):+.2f} deg, "
                    f"raw_target={raw_target:+.6f} rad/"
                    f"{float(np.degrees(raw_target)):+.2f} deg, "
                    f"clamped_target={clamped_target:+.6f} rad/"
                    f"{float(np.degrees(clamped_target)):+.2f} deg, "
                    f"soft_allowed=[{float(self.lower_soft_position_lower[index]):+.6f}, "
                    f"{float(self.lower_soft_position_upper[index]):+.6f}] rad, "
                    f"excess={excess:.6f} rad/"
                    f"{float(np.degrees(excess)):.2f} deg)"
                )
            action_text = np.array2string(
                action, precision=5, separator=",", suppress_small=False
            )
            velocity_text = np.array2string(
                np.asarray(velocity_command, dtype=np.float32),
                precision=4,
                separator=",",
                suppress_small=False,
            )
            self.last_saturation_message = (
                "Policy targets clamped to K1 soft limits: "
                + "; ".join(details)
                + f"; all_policy_actions={action_text}"
                + f"; velocity_command={velocity_text}"
            )
        else:
            self.last_saturation_message = None

        desired = np.concatenate([lower_desired, upper]).astype(np.float32)
        if np.any(desired < self.position_lower) or np.any(
            desired > self.position_upper
        ):
            invalid = np.flatnonzero(
                (desired < self.position_lower) | (desired > self.position_upper)
            )
            details = []
            for index in invalid:
                lower = float(self.position_lower[index])
                upper_limit = float(self.position_upper[index])
                target = float(desired[index])
                bound = lower if target < lower else upper_limit
                excess = abs(target - bound)
                source = (
                    f"policy_action={float(action[index]):+.6f}"
                    if index < action.size
                    else "source=upper_target"
                )
                details.append(
                    f"{self.joint_names[index]}("
                    f"{source}, measured={float(q[index]):+.6f} rad/"
                    f"{float(np.degrees(q[index])):+.2f} deg, "
                    f"target={target:+.6f} rad/{float(np.degrees(target)):+.2f} deg, "
                    f"allowed=[{lower:+.6f}, {upper_limit:+.6f}] rad/"
                    f"[{float(np.degrees(lower)):+.2f}, "
                    f"{float(np.degrees(upper_limit)):+.2f}] deg, "
                    f"excess={excess:.6f} rad/"
                    f"{float(np.degrees(excess)):.2f} deg)"
                )
            action_text = np.array2string(
                action, precision=5, separator=",", suppress_small=False
            )
            velocity_text = np.array2string(
                np.asarray(velocity_command, dtype=np.float32),
                precision=4,
                separator=",",
                suppress_small=False,
            )
            raise ValueError(
                "desired positions exceed K1 limits: "
                + "; ".join(details)
                + f"; all_policy_actions={action_text}"
                + f"; velocity_command={velocity_text}"
            )
        self.previous_action = action.copy()
        command = JointCommand(
            positions=desired.astype(np.float64),
            feedforward=np.zeros(23, dtype=np.float64),
            kp=self.kp.copy(),
            kd=self.kd.copy(),
        )
        return observation, action, command


def damping_command(
    joint_position: Sequence[float], damping_kd: float = 3.0
) -> JointCommand:
    q = np.asarray(joint_position, dtype=np.float64).reshape(-1)
    if q.shape != (23,) or not np.all(np.isfinite(q)):
        raise ValueError("damping command requires 23 finite joint positions")
    return JointCommand(
        positions=q.copy(),
        feedforward=np.zeros(23, dtype=np.float64),
        kp=np.zeros(23, dtype=np.float64),
        kd=np.full(23, float(damping_kd), dtype=np.float64),
    )
