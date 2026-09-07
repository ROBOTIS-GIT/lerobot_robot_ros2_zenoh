"""CLI diagnostic for a ROS 2 JointState teleoperator topic."""

import argparse
import time

from .a2_joint_states_teleop import A2JointStatesTeleop, A2JointStatesTeleopConfig
from .config_ai_sapiens_k1 import AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print selected action positions from a JointState topic."
    )
    parser.add_argument("--topic", default="/leader/joint_states")
    parser.add_argument(
        "--joint-names",
        nargs="+",
        default=AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
    )
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--elbow-offset-deg", type=float, default=90.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rate <= 0.0:
        raise ValueError("--rate must be positive")
    teleop = A2JointStatesTeleop(
        A2JointStatesTeleopConfig(
            id="diagnostic",
            joint_states_topic=args.topic,
            joint_names=args.joint_names,
            elbow_offset_deg=args.elbow_offset_deg,
        )
    )
    try:
        teleop.connect()
        print(f"Receiving and mapping raw A2 JointState from {args.topic}")
        while True:
            positions, age = teleop.get_joint_states_snapshot()
            values = " ".join(
                f"{joint}={value:+.3f}" for joint, value in positions.items()
            )
            print(f"age={age:.3f}s {values}")
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass
    finally:
        if teleop.is_connected:
            teleop.disconnect()


if __name__ == "__main__":
    main()
