"""CLI diagnostic for a ROS 2 JointState teleoperator topic."""

import argparse
import time

from .config_ai_sapiens_k1 import AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES
from .joint_states_teleop import JointStatesTeleop, JointStatesTeleopConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print selected action positions from a JointState topic."
    )
    parser.add_argument(
        "--topic", default="/leader/k1_upper_body_action"
    )
    parser.add_argument(
        "--joint-names",
        nargs="+",
        default=AI_SAPIENS_K1_UPPER_BODY_JOINT_NAMES,
    )
    parser.add_argument("--rate", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rate <= 0.0:
        raise ValueError("--rate must be positive")
    teleop = JointStatesTeleop(
        JointStatesTeleopConfig(
            id="diagnostic",
            joint_states_topic=args.topic,
            joint_names=args.joint_names,
        )
    )
    try:
        teleop.connect()
        print(f"Receiving JointState action from {args.topic}")
        while True:
            positions, age = teleop.get_joint_states_snapshot()
            values = " ".join(
                f"{joint}={value:+.3f}"
                for joint, value in positions.items()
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
