# LeRobot Robot ROS2-Zenoh

This package is a thin LeRobot plugin for using ROS 2 topics through
`zenoh_ros2_sdk`. Its responsibilities are intentionally limited to:

- subscribing to robot `JointState` observations;
- subscribing to camera image topics;
- exposing observations and actions in LeRobot format;
- publishing actions as standard ROS 2 `JointTrajectory` messages.

Robot-specific mapping, triggers, slow start, gains, controller message
construction, and safety state machines belong to ROS 2 robot/operator
packages.

## Architecture

```text
robot/operator ROS 2 packages
  final robot-space action topic
          |
          v
LeRobot teleoperator plugin
  a2_joint_states -> get_action() -> LeRobot action dict
          |
          +----> lerobot.record stores action
          |
          v
LeRobot ROS2-Zenoh robot plugin
  send_action() -> standard JointTrajectory, unchanged values
          |
          v
robot-specific ROS 2 controller bridge
```

For A2 and K1:

```text
/leader/k1_upper_body_action       sensor_msgs/msg/JointState
        -> LeRobot action          float32[10] in the dataset
        -> /lerobot/k1/upper_body_command
                                   trajectory_msgs/msg/JointTrajectory
        -> A2 operator K1 bridge   K1-specific 23-joint gains command
```

The recorded action is the latest complete 10-joint value received from
`/leader/k1_upper_body_action`. The plugin does not add the elbow offset,
reverse wrist signs, apply slow start, fill lower-body joints, or change gains.

`joint_states_teleop.py` is the generic LeRobot input adapter for this path.
It selects configured joint names from any `sensor_msgs/msg/JointState` topic
and returns them as `<joint>.pos` actions. `a2_joint_states_teleop.py` provides
the A2/K1 topic and ten-joint preset used by the commands below.

## Installation

Use the local LeRobot and `zenoh_ros2_sdk` source trees:

```bash
conda activate lerobot-zenoh
pip install -e /home/eunsung/Downloads/physical_ai_tools/lerobot
pip install -e /home/eunsung/Downloads/zenoh_ros2_sdk
pip install -e /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
```

The LeRobot CLI entry points come from LeRobot itself. This plugin only adds
its robot, teleoperator, camera, and diagnostic types. The local LeRobot source
tree must also contain the generic factory hooks for `ros2_zenoh`,
`joint_states`, and `a2_joint_states`; reinstalling an unmodified upstream
LeRobot tree will remove those hooks.

The LeRobot `0.2.0` source tree used in this workspace does not install a
`lerobot-teleoperate` console command. Use `python -m lerobot.teleoperate` and
`python -m lerobot.record` as shown below.

Zenoh router settings are read by `zenoh_ros2_sdk` from the environment. Router
IP, port, and ROS domain ID are not plugin configuration fields:

```bash
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'
```

## Generic robot configuration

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

Configuration fields:

- `joint_states_topic`: `sensor_msgs/msg/JointState` observation topic;
- `joint_trajectory_topic`: one output topic or a complete joint-to-topic map;
- `joint_state_timeout_s`: wait for the first observation;
- `require_all_joints`: fail rather than substitute `0.0` for missing joints;
- `joint_names`: complete generic robot joint list;
- `observation_joint_names`: optional observation subset/order;
- `action_joint_names`: optional action subset/order;
- `cameras`: optional LeRobot or ROS 2 camera configurations;
- `raise_on_camera_error`: fail rather than substitute a black frame.

Every configured action joint must be present in `send_action()`. The plugin
rejects missing or non-finite values and publishes the accepted values without
numeric transformation.

## JointState teleoperators

Use `joint_states` for an arbitrary ROS 2 JointState action source:

```bash
--teleop.type=joint_states \
--teleop.id=ros_action_topic \
--teleop.joint_states_topic=/robot/action_joint_states \
--teleop.joint_names='["joint1","joint2","joint3"]'
```

Use `a2_joint_states` for the A2-produced K1 upper-body action. It presets:

- topic: `/leader/k1_upper_body_action`;
- message type: `sensor_msgs/msg/JointState`;
- action joint order: the ten K1 shoulder, elbow, and wrist-roll joints;
- first complete sample timeout: 5 seconds.

Therefore the A2/K1 commands only require:

```bash
--teleop.type=a2_joint_states \
--teleop.id=a2_action_topic
```

The A2 preset can still be overridden, for example:

```bash
--teleop.type=a2_joint_states \
--teleop.joint_states_topic=/custom/a2/k1_upper_body_action \
--teleop.connect_timeout_s=10.0
```

## ROS 2 cameras

```python
from lerobot_robot_ros2_zenoh import ROS2CameraConfig

cameras = {
    "head": ROS2CameraConfig(
        topic="/camera/camera/color/image_raw",
        fps=30,
        width=640,
        height=480,
        warmup_s=10.0,
        frame_timeout_ms=2000.0,
    )
}
```

Raw `sensor_msgs/msg/Image` and compressed
`sensor_msgs/msg/CompressedImage` topics are supported. The configured width
and height must match the publisher profile.

## A2 → K1 prerequisites

For read-only action-topic validation, start only the A2 action publisher:

```bash
ros2 launch ai_sapiens_bringup ffw_a2_ai.launch.py \
  publish_k1_action:=true \
  start_k1_command_bridge:=false
```

For actual teleoperation or recording with K1 motion, also start the K1
command bridge:

```bash
ros2 launch ai_sapiens_bringup ffw_a2_ai.launch.py \
  publish_k1_action:=true \
  start_k1_command_bridge:=true
```

This is where trigger management, A2-to-K1 mapping, adaptive slow start, K1
gain values, and waist hold are implemented. See the sibling operator
documentation at `~/Downloads/ai_sapiens_a2_operator/README.md`.

The K1 ROS bridge requires upper-body feedback. Lower-body feedback may be
absent because its leg gains are zero; waist feedback is latched when available
and otherwise the ROS launch's `waist_hold_position` is used.

The A2 action publisher starts in `STOPPED`. Once the final action topic and
LeRobot process are connected, hold both A2 grippers for the configured trigger
duration to start following.

Before commanding hardware:

```bash
ros2 topic echo /leader/k1_upper_body_action --once
ros2 topic echo /joint_states --once
ros2 topic info /joint_group_position_controller/commands -v
```

Only one process should publish the K1 controller command topic.

## Read-only recording preflight

Offline schema check:

```bash
cd /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
conda activate lerobot-zenoh
lerobot-check-k1-recording
```

Live check:

```bash
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

lerobot-check-k1-recording \
  --hardware \
  --action-topic=/leader/k1_upper_body_action \
  --joint-states-topic=/joint_states \
  --camera-topic=/camera/camera/color/image_raw \
  --camera-fps=30 \
  --camera-width=640 \
  --camera-height=480
```

The hardware check subscribes only. It does not call `send_action()` and does
not publish a K1 command.

To inspect only the A2-produced action topic:

```bash
lerobot-test-joint-states-teleop \
  --topic=/leader/k1_upper_body_action \
  --rate=10
```

## Teleoperate A2 → K1

### With the K1 camera

```bash
cd /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

python -m lerobot.teleoperate \
  --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
  --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
  --robot.type=ai_sapiens_k1 \
  --robot.id=k1 \
  --robot.cameras='{k1_camera: {type: ros2, topic: "/camera/camera/color/image_raw", fps: 30, width: 640, height: 480, warmup_s: 10.0, frame_timeout_ms: 2000.0}}' \
  --teleop.type=a2_joint_states \
  --teleop.id=a2_action_topic \
  --fps=30 \
  --display_data=true
```

### Without a camera

```bash
python -m lerobot.teleoperate \
  --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
  --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
  --robot.type=ai_sapiens_k1 \
  --robot.id=k1 \
  --robot.cameras='{}' \
  --teleop.type=a2_joint_states \
  --teleop.id=a2_action_topic \
  --fps=30 \
  --display_data=false
```

There are no `domain_id`, `elbow_offset_deg`, trigger, gain, or slow-start
arguments in these plugin commands. Those belong to the SDK environment or A2
ROS 2 launch.

## Record an upper-body ACT dataset

```bash
cd /home/eunsung/Downloads/lerobot_robot_ros2_zenoh
conda activate lerobot-zenoh
export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.168.60.162:7447"]'

python -m lerobot.record \
  --robot.discover_packages_path=lerobot_robot_ros2_zenoh \
  --teleop.discover_packages_path=lerobot_robot_ros2_zenoh \
  --robot.type=ai_sapiens_k1 \
  --robot.id=k1 \
  --robot.cameras='{k1_camera: {type: ros2, topic: "/camera/camera/color/image_raw", fps: 30, width: 640, height: 480, warmup_s: 10.0, frame_timeout_ms: 2000.0}}' \
  --teleop.type=a2_joint_states \
  --teleop.id=a2_action_topic \
  --dataset.repo_id=eunsung/k1_upper_body_act \
  --dataset.root=/home/eunsung/Downloads/datasets/k1_upper_body_act \
  --dataset.single_task="Perform the K1 upper-body manipulation task" \
  --dataset.fps=30 \
  --dataset.num_episodes=50 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=15 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=false \
  --play_sounds=false
```

The schema is:

- `observation.state`: measured K1 upper-body positions, `float32[10]`;
- `observation.images.k1_camera`: RGB video, `480x640x3`;
- `action`: final A2-operator target, `float32[10]`.

Consequently, actions recorded during adaptive start are the already
interpolated ROS action-topic values. Actions after synchronization are the
mapped A2 values. Both include the A2 operator's elbow `+90°` and wrist-roll
sign reversal.

The A2 ROS node publishes at 100 Hz by default, but LeRobot does not store
every ROS message. At each record-loop iteration configured by `dataset.fps`,
it reads the latest complete action, publishes the same values as a
`JointTrajectory`, and stores the returned values in the dataset. With
`dataset.fps=30`, the dataset therefore contains approximately 30 action
samples per second.

Run the command once for the session. LeRobot advances through
`dataset.num_episodes` and uses `dataset.reset_time_s` between episodes.
Reset-time frames are not part of the completed episode.

During recording, Right Arrow ends the current episode early, Left Arrow
discards and repeats it, and Escape ends the session. The A2 two-gripper
trigger only starts or stops robot following; it does not change the LeRobot
episode or reset state.

To append after stopping a session, run the same schema and dataset root with
`--resume=true`. In a resumed run, `dataset.num_episodes` is the number of
additional episodes to collect. Do not use resume when the camera, FPS, state,
action dimensions, or joint order has changed.

`a2_joint_states` is only needed for A2 teleoperation and demonstration
recording. During ACT inference, the policy produces the ten actions directly,
so no A2 teleoperator is configured; the ROS command bridge is still required
to convert the policy trajectory to the K1 controller message.

## Other presets

`ros2_zenoh` remains the generic adapter. Existing preset types such as
`ffw_bg2_follower_ai` continue to define only topic, joint, and camera layout.
Robot behavior should remain in the matching ROS 2 packages.

## Troubleshooting

Check which sources are imported:

```bash
python -c 'import lerobot, lerobot_robot_ros2_zenoh, zenoh_ros2_sdk; print(lerobot.__file__); print(lerobot_robot_ros2_zenoh.__file__); print(zenoh_ros2_sdk.__file__)'
```

If camera connection times out, verify the topic type, resolution, publisher
rate, and that the Zenoh bridge/router exposes the image topic to this host.

If the action subscriber times out, verify:

```bash
ros2 topic echo /leader/k1_upper_body_action --once
```

and ensure the A2 launch used `publish_k1_action:=true`.

If `a2_joint_states` is not listed as a valid teleoperator type, verify the
active local sources:

```bash
python -c 'from lerobot_robot_ros2_zenoh.a2_joint_states_teleop import A2JointStatesTeleopConfig; print(A2JointStatesTeleopConfig(id="check").type)'
grep -n a2_joint_states \
  /home/eunsung/Downloads/physical_ai_tools/lerobot/src/lerobot/teleoperators/utils.py
```

> **Safety:** The LeRobot plugin is a transport adapter, not a safety
> controller. Joint limits, collision handling, posture transitions, gains,
> and emergency-stop behavior must be enforced by the ROS 2 robot stack.
