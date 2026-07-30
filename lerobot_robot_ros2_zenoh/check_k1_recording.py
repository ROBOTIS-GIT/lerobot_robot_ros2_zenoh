"""Preflight checks for the final K1 action and ACT recording inputs.

The optional hardware check subscribes to K1, A2-produced action, and camera
topics but never calls ``send_action`` and therefore publishes no command.
"""

import argparse
import math

import numpy as np
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features

from .a2_joint_states_teleop import (
    A2JointStatesTeleop,
    A2JointStatesTeleopConfig,
)
from .config_ai_sapiens_k1 import AISapiensK1Config
from .config_ros2_camera import ROS2CameraConfig
from .ros2_zenoh import ROS2Zenoh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the A2/K1 ACT recording data path."
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Subscribe to live topics without publishing a K1 command",
    )
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument(
        "--action-topic", default="/leader/k1_upper_body_action"
    )
    parser.add_argument(
        "--camera-topic", default="/camera/camera/color/image_raw"
    )
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    return parser.parse_args()


def make_devices(
    args: argparse.Namespace,
) -> tuple[ROS2Zenoh, A2JointStatesTeleop]:
    camera = ROS2CameraConfig(
        topic=args.camera_topic,
        fps=args.camera_fps,
        width=args.camera_width,
        height=args.camera_height,
        warmup_s=5.0,
    )
    robot = ROS2Zenoh(
        AISapiensK1Config(
            id="k1_preflight",
            joint_states_topic=args.joint_states_topic,
            cameras={"k1_camera": camera},
        )
    )
    teleop = A2JointStatesTeleop(
        A2JointStatesTeleopConfig(
            id="a2_joint_states_preflight",
            joint_states_topic=args.action_topic,
        )
    )
    return robot, teleop


def dataset_features(robot: ROS2Zenoh) -> dict[str, dict]:
    return {
        **hw_to_dataset_features(
            robot.action_features, "action", use_video=True
        ),
        **hw_to_dataset_features(
            robot.observation_features, "observation", use_video=True
        ),
    }


def validate_offline_schema(
    robot: ROS2Zenoh,
    teleop: A2JointStatesTeleop,
    features: dict[str, dict],
) -> None:
    state = features["observation.state"]
    image = features["observation.images.k1_camera"]
    action = features["action"]
    camera_config = robot.config.cameras["k1_camera"]
    expected_image_shape = (
        camera_config.height,
        camera_config.width,
        3,
    )
    expected_state_shape = (len(robot.observation_features) - len(robot.cameras),)
    expected_action_shape = (len(robot.action_features),)
    if state["shape"] != expected_state_shape:
        raise RuntimeError(
            f"Expected K1 state shape {expected_state_shape}, got {state['shape']}"
        )
    if action["shape"] != expected_action_shape:
        raise RuntimeError(
            f"Expected K1 action shape {expected_action_shape}, "
            f"got {action['shape']}"
        )
    if image["shape"] != expected_image_shape:
        raise RuntimeError(
            f"Expected k1_camera shape {expected_image_shape}, "
            f"got {image['shape']}"
        )
    if list(teleop.action_features) != list(action["names"]):
        raise RuntimeError("ROS action topic features do not match K1 features")


def validate_live_sample(
    robot: ROS2Zenoh,
    teleop: A2JointStatesTeleop,
    features: dict[str, dict],
) -> float:
    observation = robot.get_observation()
    teleop_action = teleop.get_action()

    observation_frame = build_dataset_frame(
        features, observation, prefix="observation"
    )
    action_frame = build_dataset_frame(
        features, teleop_action, prefix="action"
    )
    expected_state_shape = features["observation.state"]["shape"]
    if observation_frame["observation.state"].shape != expected_state_shape:
        raise RuntimeError(
            f"Live K1 observation does not match {expected_state_shape}"
        )
    camera_config = robot.config.cameras["k1_camera"]
    expected_image_shape = (
        camera_config.height,
        camera_config.width,
        3,
    )
    if (
        observation_frame["observation.images.k1_camera"].shape
        != expected_image_shape
    ):
        raise RuntimeError(
            f"Live camera frame does not match {expected_image_shape}"
        )
    expected_action_shape = features["action"]["shape"]
    if action_frame["action"].shape != expected_action_shape:
        raise RuntimeError(
            f"Live action does not match {expected_action_shape}"
        )
    if not np.all(np.isfinite(observation_frame["observation.state"])):
        raise RuntimeError("Live K1 observation contains a non-finite value")
    if not np.all(np.isfinite(action_frame["action"])):
        raise RuntimeError("Live action contains a non-finite value")

    _, sample_age = teleop.get_joint_states_snapshot()
    if not math.isfinite(sample_age):
        raise RuntimeError("JointState action sample age is not finite")
    return sample_age


def main() -> None:
    args = parse_args()
    robot, teleop = make_devices(args)
    features = dataset_features(robot)
    validate_offline_schema(robot, teleop, features)

    print("ACT dataset schema: OK")
    state_shape = features["observation.state"]["shape"][0]
    action_shape = features["action"]["shape"][0]
    print(f"  observation.state: float32[{state_shape}]")
    camera_config = robot.config.cameras["k1_camera"]
    print(
        "  observation.images.k1_camera: "
        f"video[{camera_config.height}, {camera_config.width}, 3]"
    )
    print(f"  action: float32[{action_shape}]")
    print("  LeRobot command: JointTrajectory float64[10]")
    print(f"  final ROS action topic: {args.action_topic}")
    print("  mapping, trigger, and adaptive start are owned by A2 operator")

    if not args.hardware:
        print("Offline check complete. Use --hardware after all devices are ready.")
        return

    try:
        robot.connect()
        teleop.connect()
        sample_age = validate_live_sample(robot, teleop, features)
        print("Live K1 joint state: OK")
        print("Live final K1 action topic: OK")
        print("Live K1 camera frame: OK")
        print(f"JointState action sample age: {sample_age:.3f}s")
        print("No K1 command was published.")
    finally:
        if teleop.is_connected:
            teleop.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
