# lerobot-robot-ros2-zenoh

⚠️ **Alpha Software**: This is alpha software and has not been thoroughly tested. Use at your own risk.

LeRobot integration for ROS 2 robots via Zenoh. This package provides a LeRobot-compatible robot interface that communicates with ROS 2 topics using the Zenoh middleware.

## Features

- **Robot Control**: Subscribe to `/joint_states` for observations and publish `JointTrajectory` or AI Sapiens `JointPositionGainsCommand` commands
- **Camera Support**: ROS2 topic-based camera support - subscribe to compressed or raw image topics
- **LeRobot Integration**: Full LeRobot compatibility for data collection, training, and inference
- **No ROS2 Required**: Uses Zenoh middleware - no ROS2 installation needed

## Installation

**Important**: This package requires:
1. `zenoh_ros2_sdk` - a local package (not available on PyPI)
2. Local `lerobot` installation (not PyPI version) for plugin discovery to work

```bash
cd /path/to/workspace
git clone https://github.com/ROBOTIS-GIT/zenoh_ros2_sdk.git
git clone https://github.com/ROBOTIS-GIT/lerobot_robot_ros2_zenoh.git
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
)
```

Zenoh connection and ROS graph settings are read directly from the environment
by `zenoh_ros2_sdk`; they are not part of the LeRobot configuration.

### Configuration Parameters

- `joint_states_topic`: ROS2 topic to subscribe to for joint states (default: `/joint_states`)
- `joint_trajectory_topic`: ROS2 topic(s) to publish joint trajectory commands. Can be:
  - A string: Single topic for all joints (default: `/leader/joint_trajectory`)
  - A dict: Mapping of joint names to topics, e.g. `{"arm_l_joint1": "/left/topic", "arm_r_joint1": "/right/topic"}`. Useful for robots with split controllers (e.g., dual-arm robots)
- `joint_command_topic`: Optional single topic for non-trajectory commands; takes precedence over `joint_trajectory_topic`
- `joint_command_message_type`: Command message type (default: `trajectory_msgs/msg/JointTrajectory`)
- `joint_command_message_definition`: Inline definition for a custom command message
- `joint_kp`, `joint_kd`, `joint_feedforward`: Scalar or per-joint values used by position-gains commands
- `hold_uncommanded_joints`: Fill omitted action joints from current `/joint_states` feedback
- `partial_action_timeout_s`: Maximum wait for feedback needed to complete a partial action
- `joint_state_timeout_s`: Maximum wait for the first `/joint_states` sample
- `require_all_joints`: Stop if a configured joint is absent instead of inserting zero
- `raise_on_camera_error`: Stop if a camera fails instead of inserting a black frame
- `joint_names`: List of joint names in the order expected by the robot (required)
- `observation_joint_names`: Optional joint subset/order used by `observation.state`
- `action_joint_names`: Optional joint subset/order used by dataset and policy `action`
- `cameras`: Dictionary of camera configurations (optional, see Camera Configuration below)

### Camera Configuration

You can configure ROS2 topic-based cameras by providing a `cameras` dictionary in the robot config. Each camera subscribes to a ROS2 image topic (compressed or raw).

**Example with cameras:**

```python
from lerobot_robot_ros2_zenoh import ROS2ZenohConfig, ROS2CameraConfig

config = ROS2ZenohConfig(
    id="my_robot",
    joint_names=["joint1", "joint2", "joint3"],
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/arm_controller/joint_trajectory",
    cameras={
        "cam_head": ROS2CameraConfig(
            topic="/zed/zed_node/left/image_rect_color/compressed",
            fps=30,
            width=640,
            height=480,
        ),
        "cam_wrist_left": ROS2CameraConfig(
            topic="/camera_left/camera_left/color/image_rect_raw/compressed",
            fps=30,
            width=640,
            height=480,
        ),
        "cam_wrist_right": ROS2CameraConfig(
            topic="/camera_right/camera_right/color/image_rect_raw/compressed",
            fps=30,
            width=640,
            height=480,
        ),
    },
)
```

**Camera Configuration Parameters:**

- `topic`: ROS2 topic name (required, e.g., `/camera/image/compressed` or `/camera/image_raw`)
- `fps`: Expected frames per second (optional, for metadata)
- `width`: Expected frame width in pixels (optional, will be detected from messages)
- `height`: Expected frame height in pixels (optional, will be detected from messages)
- `color_mode`: Color mode - `ColorMode.RGB` or `ColorMode.BGR` (default: RGB)
- `rotation`: Image rotation - `Cv2Rotation.NO_ROTATION`, `ROTATE_90`, `ROTATE_180`, or `ROTATE_270` (default: NO_ROTATION)
- `warmup_s`: Maximum time to wait for the first valid frame
- `frame_timeout_ms`: Maximum wait for each subsequent frame

**Supported Image Topics:**

- **Compressed images**: Topics ending with `/compressed` (e.g., `/camera/image/compressed`)
  - Uses `sensor_msgs/msg/CompressedImage` message type
  - Automatically detects JPEG/PNG compression
  - More bandwidth-efficient, recommended for network communication
  
- **Raw images**: Topics without `/compressed` (e.g., `/camera/image_raw`)
  - Uses `sensor_msgs/msg/Image` message type
  - Supports encodings: `rgb8`, `bgr8`, `mono8`, `8UC1`
  - Higher bandwidth usage, but no compression artifacts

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

# Get observation (includes joint positions and camera frames if configured)
observation = robot.get_observation()
print(f"Joint positions: {observation}")
# If cameras are configured:
# observation["cam_head"] contains the camera frame as numpy array
# observation["cam_wrist_left"] contains the camera frame as numpy array
# etc.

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

**Important:** The `joint_names` in the teleop config must match the `joint_names` in the robot config, both in order and naming.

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

**Important:** When using the `omy_f3m_follower_ai` controller configuration, the gripper joint `rh_r1_joint` is included in the `arm_controller` and can be controlled via the `/leader/joint_trajectory` topic along with all arm joints (similar to `omx_f_follower_ai`).

**Example configuration for omy_f3m:**

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, ROS2ZenohConfig

config = ROS2ZenohConfig(
    id="omy_f3m_robot",
    joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "rh_r1_joint"],
    joint_states_topic="/joint_states",
    joint_trajectory_topic="/leader/joint_trajectory",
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

**Note:** This configuration works with the `omy_f3m_follower_ai` setup where all 7 joints (including the gripper) are controlled via a single `joint_trajectory_controller/JointTrajectoryController` publishing to `/leader/joint_trajectory`.

### FFW BG2 Follower AI (ffw_bg2_follower_ai)

The FFW BG2 robot has 16 joints:
- 7 left arm joints: `arm_l_joint1` through `arm_l_joint7`
- 1 left gripper joint: `gripper_l_joint1`
- 7 right arm joints: `arm_r_joint1` through `arm_r_joint7`
- 1 right gripper joint: `gripper_r_joint1`

**✨ Preset Configuration Available!**

A preset configuration is available that includes all joint names and camera settings. You can use it with minimal configuration:

**Simple Python usage (using preset):**

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, FFWBG2FollowerAIConfig

# Use preset - all joints and cameras are pre-configured!
config = FFWBG2FollowerAIConfig(id="ffw_bg2_robot")

# Or override specific settings if needed
config = FFWBG2FollowerAIConfig(
    id="ffw_bg2_robot",
    joint_states_topic="/custom/joint_states",
)

robot = ROS2Zenoh(config)
robot.connect()
```

**Simple command line usage (using preset):**

```bash
# Just specify the robot type - everything else is preset!
lerobot-teleoperate \
    --robot.type=ffw_bg2_follower_ai \
    --robot.id=ffw_bg2_robot \
    --teleop.type=keyboard_joint \
    --teleop.joint_names="['arm_l_joint1','arm_l_joint2','arm_l_joint3','arm_l_joint4','arm_l_joint5','arm_l_joint6','arm_l_joint7','gripper_l_joint1','arm_r_joint1','arm_r_joint2','arm_r_joint3','arm_r_joint4','arm_r_joint5','arm_r_joint6','arm_r_joint7','gripper_r_joint1']" \
    --teleop.joint_increment=0.01 \
    --teleop.id=my_keyboard \
    --display_data=false
```

**Advanced: Manual configuration with split topics (if you need to customize):**

```python
from lerobot_robot_ros2_zenoh import ROS2Zenoh, ROS2ZenohConfig, ROS2CameraConfig

config = ROS2ZenohConfig(
    id="ffw_bg2_robot",
    joint_names=[
        "arm_l_joint1", "arm_l_joint2", "arm_l_joint3", "arm_l_joint4",
        "arm_l_joint5", "arm_l_joint6", "arm_l_joint7",
        "gripper_l_joint1",
        "arm_r_joint1", "arm_r_joint2", "arm_r_joint3", "arm_r_joint4",
        "arm_r_joint5", "arm_r_joint6", "arm_r_joint7",
        "gripper_r_joint1",
    ],
    joint_states_topic="/joint_states",
    # Use dict to map joints to different topics
    joint_trajectory_topic={
        # Left arm + left gripper → left broadcaster
        "arm_l_joint1": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint2": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint3": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint4": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint5": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint6": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "arm_l_joint7": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        "gripper_l_joint1": "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
        # Right arm + right gripper → right broadcaster
        "arm_r_joint1": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint2": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint3": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint4": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint5": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint6": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "arm_r_joint7": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
        "gripper_r_joint1": "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
    },
    cameras={
        "cam_head": ROS2CameraConfig(
            topic="/zed/zed_node/left/image_rect_color/compressed",
            fps=30,
            width=640,
            height=480,
        ),
        "cam_wrist_left": ROS2CameraConfig(
            topic="/camera_left/camera_left/color/image_rect_raw/compressed",
            fps=30,
            width=640,
            height=480,
        ),
        "cam_wrist_right": ROS2CameraConfig(
            topic="/camera_right/camera_right/color/image_rect_raw/compressed",
            fps=30,
            width=640,
            height=480,
        ),
    },
)
```

**Note:** The preset configuration works with the `ffw_bg2_follower_ai` setup where:
- Left arm and gripper joints are controlled via `/leader/joint_trajectory_command_broadcaster_left/joint_trajectory`
- Right arm and gripper joints are controlled via `/leader/joint_trajectory_command_broadcaster_right/joint_trajectory`
- All joints are published to `/joint_states` for state observation
- The preset includes:
  - All 16 joint names with correct topic mappings
  - 3 cameras (head, left wrist, right wrist) with default topics
  - Default ROS2 topic settings
  - Default domain ID (30)

### AI Sapiens K1 (ai_sapiens_k1)

The K1 preset uses the canonical 23-joint order. Its ten upper-body joints use
the ReadyPose gains from `ai_sapiens_sim2real/config/k1_config.yaml`; the twelve
leg joints and waist joint use zero gains to match the direct A3-to-K1
publisher. It subscribes to `/joint_states` and publishes
`ai_sapiens_controller_msgs/msg/JointPositionGainsCommand` to
`/joint_group_position_controller/commands`.

```python
from lerobot_robot_ros2_zenoh import AISapiensK1Config, ROS2Zenoh

config = AISapiensK1Config(id="k1")
robot = ROS2Zenoh(config)
robot.connect()
```

The custom message definition is bundled in the preset, so the Zenoh client
does not need a ROS 2 installation. Every `send_action` call must include all
commanded `<joint_name>.pos` values. Uncommanded joints are held at their latest
positions from `/joint_states`. The preset also records a K1-mounted RealSense
color camera from its default ROS 2 topic `/camera/camera/color/image_raw` as
`k1_camera` at 640x480 and 30 FPS. Verify that the actual camera stream uses
this resolution before recording. The K1 preset requires all 23 joints and a
valid camera frame; it stops instead of silently recording zero joint values or
black images.

Dataset and policy joint features are selectable without changing the
23-joint controller message. The default `feature_joint_scope=all` preserves
the original 23-state/23-action behavior. Set
`--robot.feature_joint_scope=upper_body` to store and use only the ten mapped
shoulder, elbow, and wrist-roll joints as `observation.state` and `action`.
The adapter still fills the other thirteen controller positions from live K1
feedback and publishes the required 23-value command.

#### K1 workflow with the FFW A3 mini leader

Start the A3 operator stack so that `/leader/joint_states` is publishing. Put
K1 in a stable ReadyPose/Fix Stand posture before sending commands.

Before hardware is available, validate the plugin, mapping, and ACT dataset
schema offline:

```bash
conda activate lerobot-zenoh
lerobot-check-k1-recording --feature-joint-scope upper_body
```

The expected result is a 10-value state, a 640x480 RGB video observation, a
10-value action, and a 23-value controller-command preview. This command opens
no hardware connection. Use `--feature-joint-scope all` to check the original
23-state/23-action schema.

Once the router and hardware are running, perform the full read-only check. It
subscribes to K1 joints, mini-leader joints, and the camera but never publishes
a K1 command:

```bash
cd /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

lerobot-check-k1-recording \
    --hardware \
    --feature-joint-scope upper_body
```

Do not start teleoperation until all three live checks report `OK`.

##### 1. Verify the mini-leader connection

Activate the Conda environment, configure this computer as a Zenoh client of
the router at `192.168.60.162:7447`, and verify the connection without sending
any K1 commands:

```bash
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

lerobot-test-ffw-minileader --once
```

For a continuous raw-position and mapped-target display in the same terminal:

```bash
lerobot-test-ffw-minileader --rate=2
```

To plot the same values live in Rerun without a ROS 2 installation:

```bash
lerobot-test-ffw-minileader \
    --rate=30 \
    --display-rerun
```

Rerun displays `a3/raw/*` and `k1/target/*` scalar timelines. Shoulder targets
equal their corresponding raw A3 positions, while both wrist-roll targets use
the negative of the A3 position. Both elbow targets add the configured
`elbow_offset_deg` (default: `+90.0` degrees). No neutral subtraction or
scaling is applied. Press `Ctrl+C` to stop the diagnostic.

##### 2. Teleoperate mini leader → K1

The following block is standalone and can be pasted into a new terminal:

```bash
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

lerobot-teleoperate \
    --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
    --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
    --robot.type=ai_sapiens_k1 \
    --robot.id=k1 \
    --robot.feature_joint_scope=upper_body \
    --teleop.type=ffw_minileader \
    --teleop.id=a3_leader \
    --teleop.elbow_offset_deg=90.0 \
    --fps=30 \
    --display_data=false
```

`ffw_minileader` subscribes to `/leader/joint_states` and directly maps arm
joints 1–5 on each side to K1’s ten upper-body joints. Non-elbow target values
equal their raw source positions except that both wrist-roll targets negate the
raw source positions to account for the opposite A3 and K1 roll-axis signs. The
left and right elbow targets equal their raw source positions plus
`math.radians(elbow_offset_deg)`. K1 leg and waist targets are filled from live
K1 joint feedback.

This assumes compatible zero positions and signs for the remaining mapped
joints. The first command uses the current A3 position with the transformations
described above, so verify the reported angles with the read-only diagnostic
before enabling K1 commands.

##### 3. Record a LeRobot dataset

The installed LeRobot version does not provide a `lerobot-record` executable,
so invoke its record module with `python -m lerobot.record`:

```bash
cd /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

python -m lerobot.record \
    --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
    --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
    --robot.type=ai_sapiens_k1 \
    --robot.id=k1 \
    --robot.feature_joint_scope=upper_body \
    --teleop.type=ffw_minileader \
    --teleop.id=a3_leader \
    --teleop.elbow_offset_deg=90.0 \
    --dataset.repo_id=eunsung/k1_minileader_demo \
    --dataset.root=/home/eunsung/Downloads/datasets/k1_minileader_demo \
    --dataset.single_task="Teleoperate the K1 upper body with the mini leader" \
    --dataset.fps=30 \
    --dataset.num_episodes=10 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=15 \
    --dataset.video=true \
    --dataset.push_to_hub=false \
    --display_data=false \
    --play_sounds=false
```

Replace `dataset.single_task` with the actual behavior being demonstrated, for
example `"Pick up the red block and place it in the tray"`. Vanilla ACT does
not use this sentence as a model input, but it is important dataset metadata.
Use the same task description for all episodes in this single-task dataset.

For the first hardware test, record one short disposable episode by changing
`dataset.num_episodes=1` and `dataset.episode_time_s=10`. Inspect the robot
motion and video before collecting the full dataset. The dataset root must be
new unless `--resume=true` is intentionally used.

With `feature_joint_scope=upper_body`, this records only the ten measured K1
upper-body positions from `/joint_states` and the ten mapped mini-leader
targets. Those actions include the configured elbow offset and reversed
wrist-roll signs. Each observation also contains `k1_camera`, received from
the RealSense ROS 2 image topic and encoded into the dataset video. The raw
`/leader/joint_states` message and the thirteen lower-body/waist values are not
stored as separate dataset features.

This schema is directly usable by LeRobot ACT:

- `observation.state`: measured K1 upper-body positions, `float32[10]`
- `observation.images.k1_camera`: RGB video, `480x640x3`
- `action`: transformed upper-body position targets, `float32[10]`

At both recording and policy inference time, the adapter expands this
10-value action into the controller's fixed 23-joint order. The other thirteen
positions come from current K1 feedback and their configured K1 gains remain
zero. Omit `--robot.feature_joint_scope=upper_body` to retain the legacy
23-state/23-action dataset schema.

Run the command only once for a recording session. LeRobot automatically
records `dataset.num_episodes` episodes and uses `dataset.reset_time_s` between
them, so the command does not need to be entered again when the episode changes.
During recording, Right Arrow finishes the current episode early, Left Arrow
discards and re-records the current episode, and Escape stops the session.

Do not run `a3_k1_direct_command_publisher` or another publisher to
`/joint_group_position_controller/commands` while teleoperating or recording.

Before enabling hardware, verify all of the following:

- The emergency stop works and K1 is supported in a stable ReadyPose/Fix Stand.
- `/joint_states` contains all 23 configured K1 joint names.
- `/leader/joint_states` contains arm joints 1 through 5 on both sides.
- `/camera/camera/color/image_raw` is `sensor_msgs/msg/Image`, RGB/BGR/mono8,
  640x480, and publishing continuously.
- The Zenoh router is reachable through `ZENOH_CONFIG_OVERRIDE`.
- No other process publishes `/joint_group_position_controller/commands`.
- Small left and right movements confirm shoulder signs, `+90°` elbow
  offsets, and reversed wrist-roll signs before a full-range demonstration.

> **Safety:** This preset directly drives the K1 joint-group position
> controller and bypasses the `ai_sapiens_sim2real` state machine. Verify the
> initial posture, gains, limits, and emergency-stop path before enabling
> hardware.

## Requirements

- Python 3.10+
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

### Multiple trajectory topics not working

If you're using a dict for `joint_trajectory_topic` and joints aren't publishing to the correct topics:

1. **Verify topic mapping**: Ensure all joint names in `joint_names` have corresponding entries in the `joint_trajectory_topic` dict
2. **Check logs**: Look for warnings about joints not in topic mapping
3. **Verify publishers**: Check that publishers are created for all unique topics (see connection logs)
