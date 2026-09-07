"""Pure A2 leader to K1 upper-body joint mapping.

The A2 hardware launch publishes raw leader joint names.  K1 uses different
names, adds a 90 degree elbow zero offset, and reverses both wrist-roll axes.
Keeping this conversion pure makes the hardware-facing teleoperator easy to
test without ROS 2.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

A2_TO_K1_JOINT_MAPPING = {
    "arm_l_joint1": "left_shoulder_pitch_joint",
    "arm_l_joint2": "left_shoulder_roll_joint",
    "arm_l_joint3": "left_shoulder_yaw_joint",
    "arm_l_joint4": "left_elbow_joint",
    "arm_l_joint5": "left_wrist_roll_joint",
    "arm_r_joint1": "right_shoulder_pitch_joint",
    "arm_r_joint2": "right_shoulder_roll_joint",
    "arm_r_joint3": "right_shoulder_yaw_joint",
    "arm_r_joint4": "right_elbow_joint",
    "arm_r_joint5": "right_wrist_roll_joint",
}

K1_ELBOW_JOINTS = frozenset({"left_elbow_joint", "right_elbow_joint"})
K1_REVERSED_JOINTS = frozenset({"left_wrist_roll_joint", "right_wrist_roll_joint"})


def map_a2_to_k1(
    a2_positions: Mapping[str, float],
    elbow_offset_deg: float = 90.0,
) -> dict[str, float]:
    """Convert a complete raw A2 sample to K1-space upper-body targets."""
    missing = [
        source for source in A2_TO_K1_JOINT_MAPPING if source not in a2_positions
    ]
    if missing:
        raise KeyError(f"Missing required A2 joints: {missing}")

    elbow_offset_rad = math.radians(elbow_offset_deg)
    targets: dict[str, float] = {}
    for source_joint, target_joint in A2_TO_K1_JOINT_MAPPING.items():
        target = float(a2_positions[source_joint])
        if not math.isfinite(target):
            raise ValueError(f"A2 joint {source_joint!r} is not finite")
        if target_joint in K1_REVERSED_JOINTS:
            target = -target
        if target_joint in K1_ELBOW_JOINTS:
            target += elbow_offset_rad
        targets[target_joint] = target
    return targets
