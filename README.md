# lerobot-robot-ros2-zenoh

LeRobot integration for ROS2 robots via Zenoh. This package provides a LeRobot-compatible robot interface that communicates with ROS2 topics using the Zenoh middleware.

## Features

- Subscribe to `/joint_states` topic for robot state observations
- Publish to `/arm_controller/joint_trajectory` topic for robot control
- Full LeRobot compatibility for data collection, training, and inference
- No ROS2 installation required (uses Zenoh)

## Installation

**Important**: This package requires:
1. `zenoh_ros2_sdk` - a local package (not available on PyPI)
2. Local `lerobot` installation (not PyPI version) for plugin discovery to work

### Installation Steps

**1. Install zenoh_ros2_sdk (local package):**

```bash
cd ../zenoh_ros2_sdk
pip install -e .
```

**2. Install lerobot_robot_ros2_zenoh:**

```bash
cd ../lerobot_robot_ros2_zenoh
pip install -e .
```

**3. Ensure local lerobot is installed (if using in container):**

If you're using this in a Docker container where lerobot is available locally (e.g., at `/root/ros2_ws/src/physical_ai_tools/lerobot`), make sure the local version is installed instead of the PyPI version:

```bash
# Uninstall PyPI version if present
pip uninstall -y lerobot

# Install local version in editable mode
pip install -e /root/ros2_ws/src/physical_ai_tools/lerobot
```

**Why?** The local lerobot version includes `register_third_party_plugins()` which uses `importlib.metadata` to discover plugins, while the PyPI version may use an older discovery method that doesn't work with packages in `/workspace`.

### Quick Install (from workspace directory)

```bash
cd /path/to/workspace
pip install -e zenoh_ros2_sdk
pip install -e lerobot_robot_ros2_zenoh
```

## Configuration

The robot requires the following configuration:

```python
from lerobot_robot_ros2_zenoh import ROS2ZenohConfig

config = ROS2ZenohConfig(
    id="my_robot",
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/arm_controller/joint_trajectory",
    joint_names=["joint1", "joint2", "joint3", "joint4", "joint5"],
    domain_id=30,
    router_ip="127.0.0.1",
    router_port=7447,
)
```

### Configuration Parameters

- `joint_states_topic`: ROS2 topic to subscribe to for joint states (default: `/joint_states`)
- `joint_trajectory_topic`: ROS2 topic to publish joint trajectory commands (default: `/arm_controller/joint_trajectory`)
- `joint_names`: List of joint names in the order expected by the robot (required)
- `domain_id`: ROS2 domain ID (default: 0)
- `router_ip`: Zenoh router IP address (default: `127.0.0.1`)
- `router_port`: Zenoh router port (default: 7447)

## Usage

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, ROS2ZenohConfig

# Create configuration
config = ROS2ZenohConfig(
    id="my_robot",
    joint_names=["shoulder", "elbow", "wrist"],
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/arm_controller/joint_trajectory",
)

# Create robot instance
robot = ROS2Zenoh(config)

# Connect to robot
robot.connect()

# Get observation
observation = robot.get_observation()
print(f"Joint positions: {observation}")

# Send action
action = {
    "shoulder.pos": 0.5,
    "elbow.pos": -0.3,
    "wrist.pos": 0.1,
}
robot.send_action(action)

# Disconnect
robot.disconnect()
```

## Command Line Usage

Once installed, you can use this robot with LeRobot CLI tools:

### Teleoperation

Teleoperate the robot using a keyboard or other teleoperation device:

```bash
# Teleoperate with keyboard_joint (recommended for joint-based robots)
lerobot-teleoperate \
    --robot.type=ros2_zenoh \
    --robot.id=my_ros2_robot \
    --robot.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --robot.joint_states_topic=/joint_states \
    --robot.joint_trajectory_topic=/leader/joint_trajectory \
    --robot.domain_id=30 \
    --teleop.type=keyboard_joint \
    --teleop.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --teleop.joint_increment=0.01 \
    --teleop.id=my_keyboard \
    --display_data=false
```

**Keyboard Controls** (for `keyboard_joint` teleop):
- **Number keys 1-7**: Increase position of joints 1-7
- **Shift + Number keys 1-7**: Decrease position of joints 1-7
- **Q/W/E/R/T/Y/U**: Alternative keys to increase joints 1-7
- **A/S/D/F/G/H/J**: Alternative keys to decrease joints 1-7
- **ESC**: Disconnect teleoperator

**Note:** The `joint_names` in the teleop config must match the `joint_names` in the robot config.

**With a Leader Arm** (if you have a compatible leader arm):

```bash
lerobot-teleoperate \
    --robot.type=ros2_zenoh \
    --robot.id=my_ros2_robot \
    --robot.joint_names="['joint1','joint2','joint3','joint4','joint5']" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodemXXXXX \
    --teleop.id=my_leader_arm \
    --display_data=false
```

### Recording Data

Record demonstrations while teleoperating:

```bash
lerobot-record \
    --robot.type=ros2_zenoh \
    --robot.id=my_ros2_robot \
    --robot.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --teleop.type=keyboard_joint \
    --teleop.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --teleop.joint_increment=0.01 \
    --teleop.id=my_keyboard \
    --output-dir=./my_dataset
```

## Supported Robots

### Open Manipulator F3M (omy_f3m)

The Open Manipulator F3M robot has 7 joints:
- 6 arm joints: `joint1`, `joint2`, `joint3`, `joint4`, `joint5`, `joint6`
- 1 gripper joint: `rh_r1_joint`

**Important:** When using the `omy_f3m_follower_ai` controller configuration, the gripper joint `rh_r1_joint` is included in the `arm_controller` and can be controlled via the `/arm_controller/joint_trajectory` topic along with all arm joints (similar to `omx_f_follower_ai`).

**Example configuration for omy_f3m:**

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, ROS2ZenohConfig

config = ROS2ZenohConfig(
    id="omy_f3m_robot",
    joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "rh_r1_joint"],
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/leader/joint_trajectory",
    domain_id=30,
)
```

**Command line usage for omy_f3m:**

```bash
lerobot-teleoperate \
    --robot.type=ros2_zenoh \
    --robot.id=omy_f3m_robot \
    --robot.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --robot.joint_states_topic=/joint_states \
    --robot.joint_trajectory_topic=/leader/joint_trajectory \
    --teleop.type=keyboard_joint \
    --teleop.joint_names="['joint1','joint2','joint3','joint4','joint5','joint6','rh_r1_joint']" \
    --teleop.joint_increment=0.01 \
    --teleop.id=my_keyboard \
    --display_data=false
```

**Note:** This configuration works with the `omy_f3m_follower_ai` setup where all 7 joints (including the gripper) are controlled via the `arm_controller` using `joint_trajectory_controller/JointTrajectoryController`.

## Requirements

- Python 3.8+
- LeRobot (local installation recommended for plugin discovery)
- zenoh_ros2_sdk (local package)
- Zenoh router running (for ROS2 communication)

## Troubleshooting

### Robot type not found

If `lerobot-teleoperate` or other commands don't recognize `ros2_zenoh` as a valid robot type:

1. **Check lerobot version**: Make sure you're using the local lerobot installation, not the PyPI version:
   ```bash
   python -c "import lerobot; print(lerobot.__file__)"
   ```
   Should point to your local lerobot source, not `/usr/local/lib/python3.12/dist-packages/lerobot/`

2. **Reinstall local lerobot**: If PyPI version is installed, uninstall and reinstall local version:
   ```bash
   pip uninstall -y lerobot
   pip install -e /path/to/lerobot
   ```

3. **Verify package installation**: Check that the package is installed:
   ```bash
   pip show lerobot_robot_ros2_zenoh
   ```

4. **Test import**: Verify the package can be imported:
   ```bash
   python -c "import lerobot_robot_ros2_zenoh; from lerobot_robot_ros2_zenoh import ROS2ZenohConfig; print('Package imported successfully')"
   ```

## License

Apache 2.0
