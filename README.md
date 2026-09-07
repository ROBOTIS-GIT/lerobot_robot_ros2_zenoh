# LeRobot Robot ROS 2–Zenoh

This repository provides two ROS-free Python integrations over
[`zenoh-ros2-sdk`](https://github.com/ROBOTIS-GIT/zenoh_ros2_sdk):

- generic LeRobot robot, teleoperator, and camera adapters for standard ROS 2
  topics transported through Zenoh;
- a K1 decoupled WBC runtime that combines a 13-DoF locomotion policy with ten
  A2 upper-body targets and publishes one 23-joint impedance command.

The repository does not start the ROS hardware stacks or a Zenoh router. Those
are external prerequisites that only need to satisfy the topic contract below.
The local WBC runtime does not import `rclpy` or any generated ROS Python
package.

## Topic contract

| Direction | Topic | ROS 2 type |
|---|---|---|
| A2 source → teleoperator | `/leader/joint_states` | `sensor_msgs/msg/JointState` |
| A2 source → WBC | `/leader/joystick_controller/sensorxel_joy_values` | `std_msgs/msg/Float64MultiArray` |
| K1 source → adapters/WBC | `/joint_states` | `sensor_msgs/msg/JointState` |
| K1 source → WBC | `/imu_sensor_broadcaster/imu` | `sensor_msgs/msg/Imu` |
| LeRobot adapter → WBC | `/lerobot/k1/upper_body_command` | `trajectory_msgs/msg/JointTrajectory` |
| WBC → controller | `/joint_group_impedance_controller/commands` | `ai_sapiens_interfaces/msg/JointImpedanceCommand` |
| WBC diagnostics | `/k1_decoupled_wbc/state` | `std_msgs/msg/String` |
| WBC diagnostics | `/k1_decoupled_wbc/velocity_command` | `geometry_msgs/msg/Twist` |

All publishers and subscribers must use the same Zenoh router and
`ROS_DOMAIN_ID`.

## Clone and install

Clone the feature branch:

```bash
git clone --branch feature-k1-a2 \
  https://github.com/ROBOTIS-GIT/lerobot_robot_ros2_zenoh.git
cd lerobot_robot_ros2_zenoh
```

### LeRobot adapter environment

The supported released LeRobot version is pinned to `0.6.1` and requires
Python 3.12.

```bash
conda create -n lerobot-zenoh python=3.12 pip -y
conda activate lerobot-zenoh
python -m pip install -e ".[lerobot]"
```

### Local CUDA WBC environment

The supplied environment installs CUDA 13.0 PyTorch for the RTX 5070-class
local development machine. Use an appropriate PyTorch build on a different
GPU platform.

```bash
conda env create -f environment-k1-wbc.yml
conda activate k1-decoupled-wbc
python -m pip install -e ".[wbc]"
```

Create a local runtime environment file. `.env` is ignored by Git:

```bash
cp runtime.env.example .env
# Edit K1_WBC_MODEL and the router/domain values when necessary.
```

The locomotion policy is intentionally not stored in this repository. Its path
is provided through `--model` or `K1_WBC_MODEL`. The runtime checks this
expected SHA-256 before loading it:

```text
c67711ecaa700ee6573221531318eeca1f5bad9e873014e414c26b486f70cea4
```

## A2 upper-body transport

The `a2_joint_states` teleoperator reads raw A2 joint feedback, converts it to
the canonical K1 upper-body order, applies the fixed elbow zero offset and
wrist-roll sign conversion, and returns ten `<joint>.pos` actions. It does not
add a trigger or slow start.

Load the network configuration in each new shell:

```bash
set -a
source .env
set +a
export ZENOH_CONFIG_OVERRIDE="mode=\"client\";connect/endpoints=[\"tcp/${ROUTER_IP}:${ROUTER_PORT}\"]"
```

Run camera-free teleoperation from the cloned repository:

```bash
conda activate lerobot-zenoh

lerobot-teleoperate \
  --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
  --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
  --robot.type=ai_sapiens_k1 \
  --robot.id=k1 \
  --robot.cameras='{}' \
  --teleop.type=a2_joint_states \
  --teleop.id=a2_raw_joint_states \
  --fps=50 \
  --display_data=false
```

The output is `/lerobot/k1/upper_body_command`. To consume an already-mapped
legacy `JointState` topic instead, set
`--teleop.input_is_k1_target=true` and override
`--teleop.joint_states_topic`.

## Local decoupled WBC

The WBC consumes the topic contract above at 50 Hz. It forms a 390-D,
five-frame observation and runs the external TorchScript policy on CUDA. The
13 policy targets are clamped to the configured 90% lower-body soft limits and
merged with ten bounded A2 upper-body targets. The 1.5 rad/s upper-target rate
limit is part of the policy contract; there is no separate slow start or gain
ramp.

Start with dry-run mode. It publishes diagnostics but does not publish the
final impedance command:

```bash
conda activate k1-decoupled-wbc
set -a
source .env
set +a
unset ZENOH_CONFIG_OVERRIDE
unset ZENOH_SESSION_CONFIG_URI

k1-decoupled-wbc \
  --model "$K1_WBC_MODEL" \
  --device cuda \
  --router-ip "$ROUTER_IP" \
  --router-port "$ROUTER_PORT" \
  --domain-id "$ROS_DOMAIN_ID"
```

Before live mode, stop every other publisher of
`/joint_group_impedance_controller/commands`. Verify that its publisher count
is zero:

```bash
zenoh-ros2 \
  --router "${ROUTER_IP}:${ROUTER_PORT}" \
  --domain-id "$ROS_DOMAIN_ID" \
  topic info -v /joint_group_impedance_controller/commands
```

Only then enable the final command:

```bash
conda activate k1-decoupled-wbc
set -a
source .env
set +a
unset ZENOH_CONFIG_OVERRIDE
unset ZENOH_SESSION_CONFIG_URI

k1-decoupled-wbc \
  --model "$K1_WBC_MODEL" \
  --device cuda \
  --router-ip "$ROUTER_IP" \
  --router-port "$ROUTER_PORT" \
  --domain-id "$ROS_DOMAIN_ID" \
  --publish-commands
```

The final `JointImpedanceCommand` contains 23 positions, zero feedforward,
and the fixed `kp`/`kd` arrays from
`lerobot_robot_ros2_zenoh/config/k1_decoupled_wbc.yaml`. On stale input or a
policy fault the runtime enters damping with current positions, `kp=0`,
`kd=3`, and zero feedforward.

See [K1_A2_DECOUPLED_WBC_RUNBOOK_KO.md](K1_A2_DECOUPLED_WBC_RUNBOOK_KO.md)
for the complete Korean local-runtime procedure and interface diagram.

## Generic ROS 2–Zenoh adapter

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, ROS2ZenohConfig

config = ROS2ZenohConfig(
    id="my_robot",
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/arm_controller/joint_trajectory",
    joint_names=["joint1", "joint2", "joint3"],
)
robot = ROS2Zenoh(config)
```

The adapter supports a single `JointTrajectory` output topic or a complete
joint-to-topic mapping. ROS 2 image and compressed-image camera topics are
available through `ROS2CameraConfig` when camera dependencies are installed.

## Safety boundary

This package validates finite inputs, expected array dimensions, type hashes,
policy checksums, input freshness, command ownership, and configured joint
limits. It is not a collision detector or emergency-stop controller. Hardware
interlocks and emergency-stop behavior remain the responsibility of the robot
controller stack.
