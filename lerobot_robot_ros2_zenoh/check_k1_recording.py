"""Preflight checks for K1 ACT dataset recording.

The optional hardware check subscribes to K1, mini-leader, and camera data but
never calls ``send_action`` and therefore publishes no robot command.
"""

import argparse
import math

import numpy as np
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features

from .config_ai_sapiens_k1 import AISapiensK1Config
from .config_ffw_minileader import FFWMiniLeaderConfig
from .config_ros2_camera import ROS2CameraConfig
from .ffw_minileader import FFWMiniLeader
from .ros2_zenoh import ROS2Zenoh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the mini-leader/K1 ACT recording data path."
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Subscribe to live topics without publishing a K1 command",
    )
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument("--leader-topic", default="/leader/joint_states")
    parser.add_argument(
        "--camera-topic", default="/camera/camera/color/image_raw"
    )
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--elbow-offset-deg", type=float, default=90.0)
    parser.add_argument(
        "--feature-joint-scope",
        choices=("all", "upper_body"),
        default="all",
        help=(
            "Joint features stored and used by the policy: all 23 K1 joints "
            "or only the 10 mini-leader upper-body joints"
        ),
    )
    return parser.parse_args()


def make_devices(args: argparse.Namespace) -> tuple[ROS2Zenoh, FFWMiniLeader]:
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
            feature_joint_scope=args.feature_joint_scope,
            cameras={"k1_camera": camera},
        )
    )
    leader = FFWMiniLeader(
        FFWMiniLeaderConfig(
            id="minileader_preflight",
            joint_states_topic=args.leader_topic,
            elbow_offset_deg=args.elbow_offset_deg,
        )
    )
    return robot, leader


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
    robot: ROS2Zenoh, leader: FFWMiniLeader, features: dict[str, dict]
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
    if not set(leader.action_features).issubset(action["names"]):
        raise RuntimeError("Mini-leader action features do not match K1 joints")


def validate_live_sample(
    robot: ROS2Zenoh, leader: FFWMiniLeader, features: dict[str, dict]
) -> float:
    observation = robot.get_observation()
    leader_action = leader.get_action()
    missing = [
        joint
        for joint in robot.config.joint_names
        if f"{joint}.pos" not in leader_action
    ]
    # Complete the preview from feedback without publishing it.
    complete_action = robot._complete_position_action(leader_action, missing)

    observation_frame = build_dataset_frame(
        features, observation, prefix="observation"
    )
    action_frame = build_dataset_frame(features, complete_action, prefix="action")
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
    missing_controller_joints = [
        joint
        for joint in robot.config.joint_names
        if f"{joint}.pos" not in complete_action
    ]
    if missing_controller_joints:
        raise RuntimeError(
            "Controller command preview is incomplete: "
            f"{missing_controller_joints}"
        )
    if not np.all(np.isfinite(observation_frame["observation.state"])):
        raise RuntimeError("Live K1 observation contains a non-finite value")
    if not np.all(np.isfinite(action_frame["action"])):
        raise RuntimeError("Live action contains a non-finite value")

    _, sample_age = leader.get_leader_snapshot()
    if not math.isfinite(sample_age):
        raise RuntimeError("Mini-leader sample age is not finite")
    return sample_age


def main() -> None:
    args = parse_args()
    robot, leader = make_devices(args)
    features = dataset_features(robot)
    validate_offline_schema(robot, leader, features)

    print("ACT dataset schema: OK")
    state_shape = features["observation.state"]["shape"][0]
    action_shape = features["action"]["shape"][0]
    print(f"  feature joint scope: {args.feature_joint_scope}")
    print(f"  observation.state: float32[{state_shape}]")
    camera_config = robot.config.cameras["k1_camera"]
    print(
        "  observation.images.k1_camera: "
        f"video[{camera_config.height}, {camera_config.width}, 3]"
    )
    print(f"  action: float32[{action_shape}]")
    print(f"  K1 controller command: float64[{len(robot.config.joint_names)}]")
    print("  wrist roll: both signs reversed")
    print(f"  elbow offset: {args.elbow_offset_deg:+.1f} degrees")

    if not args.hardware:
        print("Offline check complete. Use --hardware after all devices are ready.")
        return

    try:
        robot.connect()
        leader.connect()
        sample_age = validate_live_sample(robot, leader, features)
        print("Live K1 joint state: OK")
        print("Live mini-leader joint state: OK")
        print("Live K1 camera frame: OK")
        print(f"Mini-leader sample age: {sample_age:.3f}s")
        print("No K1 command was published.")
    finally:
        if leader.is_connected:
            leader.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
