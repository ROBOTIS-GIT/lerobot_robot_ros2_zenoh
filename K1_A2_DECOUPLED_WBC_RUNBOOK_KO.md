# K1 + A2 Decoupled WBC 로컬 실행 가이드

이 문서는 A2 Leader ROS 2 실행과, 이 저장소를 clone한 뒤 로컬 PC에서
실행하는 두 Python 프로세스를 다룬다.

1. AI Worker container에서 A2 Leader ROS 2 bringup 실행
2. A2 raw joint를 K1 상체 target으로 바꾸는 LeRobot transport
3. A2 상체 target과 하체 policy를 합치는 `k1-decoupled-wbc`

K1 ROS hardware stack과 Zenoh router를 시작하는 방법은 포함하지 않는다.
K1 쪽 외부 시스템이 아래 토픽 계약을 제공한다고 가정한다.

## 1. 인터페이스 구조

```mermaid
flowchart LR
    A2J["A2 raw joints"]
    A2JOY["A2 joystick"]
    K1JS["K1 joint state"]
    K1IMU["K1 IMU"]
    MAP["a2_joint_states<br/>A2→K1 10관절 mapping"]
    WBC["k1-decoupled-wbc<br/>CUDA · 50 Hz"]
    POLICY["외부 policy.pt<br/>13-D action"]
    FINAL["JointImpedanceCommand<br/>23관절"]

    A2J -->|"/leader/joint_states<br/>JointState"| MAP
    MAP -->|"/lerobot/k1/upper_body_command<br/>JointTrajectory"| WBC
    A2JOY -->|"/leader/joystick_controller/sensorxel_joy_values<br/>Float64MultiArray"| WBC
    K1JS -->|"/joint_states<br/>JointState"| WBC
    K1IMU -->|"/imu_sensor_broadcaster/imu<br/>Imu"| WBC
    WBC -->|"390-D observation"| POLICY
    POLICY -->|"13 하체 target"| WBC
    WBC -. "LIVE에서만<br/>/joint_group_impedance_controller/commands" .-> FINAL
```

모든 endpoint는 같은 Zenoh router와 `ROS_DOMAIN_ID`를 사용해야 한다.
WBC는 `zenoh_ros2_sdk`로 CDR payload와 ROS graph endpoint를 직접 만들며
`rclpy`나 ROS 설치를 요구하지 않는다.

## 2. 외부 토픽 계약

| 용도 | 토픽 | 타입 |
|---|---|---|
| A2 상체 원본 | `/leader/joint_states` | `sensor_msgs/msg/JointState` |
| A2 조이스틱 | `/leader/joystick_controller/sensorxel_joy_values` | `std_msgs/msg/Float64MultiArray` |
| K1 관절 상태 | `/joint_states` | `sensor_msgs/msg/JointState` |
| K1 IMU | `/imu_sensor_broadcaster/imu` | `sensor_msgs/msg/Imu` |
| 변환된 상체 target | `/lerobot/k1/upper_body_command` | `trajectory_msgs/msg/JointTrajectory` |
| 최종 command | `/joint_group_impedance_controller/commands` | `ai_sapiens_interfaces/msg/JointImpedanceCommand` |
| WBC 상태 | `/k1_decoupled_wbc/state` | `std_msgs/msg/String` |
| 속도 진단 | `/k1_decoupled_wbc/velocity_command` | `geometry_msgs/msg/Twist` |

## 3. Clone 및 환경 구성

### 3.1 저장소 clone

```bash
git clone --branch feature-k1-a2 \
  https://github.com/ROBOTIS-GIT/lerobot_robot_ros2_zenoh.git
cd lerobot_robot_ros2_zenoh
```

### 3.2 LeRobot transport 환경

LeRobot 공개 릴리스 `0.6.1`과 Python 3.12를 사용한다.

```bash
conda create -n lerobot-zenoh python=3.12 pip -y
conda activate lerobot-zenoh
python -m pip install -e ".[lerobot]"
```

### 3.3 로컬 GPU WBC 환경

제공된 환경 파일은 RTX 5070 계열 로컬 PC를 위한 CUDA 13.0 PyTorch를
설치한다. 다른 GPU에서는 해당 장치에 맞는 PyTorch build로 변경한다.

```bash
cd /absolute/path/to/lerobot_robot_ros2_zenoh
conda env create -f environment-k1-wbc.yml
conda activate k1-decoupled-wbc
python -m pip install -e ".[wbc]"
```

## 4. 외부 policy artifact

`policy.pt`는 이 Git 저장소에 포함하지 않는다. clone 후 runtime 환경 파일을
만들고 절대 경로를 지정한다. `.env`는 Git에서 제외된다.

```bash
cd /absolute/path/to/lerobot_robot_ros2_zenoh
cp runtime.env.example .env
# .env의 K1_WBC_MODEL과 router/domain 값을 환경에 맞게 수정한다.
```

runtime은 시작할 때 다음 SHA-256과 일치하는지 검사한다.

```text
c67711ecaa700ee6573221531318eeca1f5bad9e873014e414c26b486f70cea4
```

`--model` 인자가 `K1_WBC_MODEL`보다 우선한다. 둘 다 없으면 runtime은
명확한 오류를 출력하고 시작하지 않는다.

## 5. 네트워크 설정

`runtime.env.example`의 기본값은 router가 같은 로컬 PC의 port `7447`에서
실행되고 domain `0`을 사용하는 경우다.

원격 router라면 `.env`의 `ROUTER_IP`를 실제 주소로 바꾼다. 새 터미널마다
아래 방법으로 설정을 불러온다.

```bash
cd /absolute/path/to/lerobot_robot_ros2_zenoh
set -a
source .env
set +a
```

## 6. A2 Leader 실행: AI Worker container

A2 Leader ROS 2 bringup은 호스트나 WBC 환경이 아니라 **AI Worker
container 내부**에서 실행한다. 먼저 호스트 터미널에서 AI Worker container를
시작하고 진입한다. 이미 실행 중이면 `start`는 생략한다.

```bash
cd /absolute/path/to/ai_worker/docker
./container.sh start
./container.sh enter
```

이후 AI Worker container 내부에서 ROS 2 환경을 불러온다. `ROS_DOMAIN_ID`는
이 문서의 `.env`에 설정한 값 및 Zenoh router가 사용하는 값과 같아야 한다.
아래 예시는 domain `0`을 사용하는 경우다.

```bash
source /opt/ros/jazzy/setup.bash
source /root/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export ROS_DOMAIN_ID=0

ros2 launch ffw_bringup ffw_a2_leader_ai.launch.py
```

이 launch가 `/leader/joint_states`와
`/leader/joystick_controller/sensorxel_joy_values`를 발행한다. launch 터미널은
아래 LeRobot transport와 WBC를 실행하는 동안 계속 유지한다.

## 7. A2 상체 LeRobot transport

별도 터미널에서 실행한다. 카메라는 생성하지 않는다.

```bash
conda activate lerobot-zenoh
cd /absolute/path/to/lerobot_robot_ros2_zenoh
set -a
source .env
set +a

export ZENOH_CONFIG_OVERRIDE="mode=\"client\";connect/endpoints=[\"tcp/${ROUTER_IP}:${ROUTER_PORT}\"]"
unset ZENOH_SESSION_CONFIG_URI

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

상체 mapping은 raw A2 joint 이름을 K1 상체 10관절 순서로 바꾸고 elbow
`+90°` offset과 wrist-roll 부호 변환을 적용한다. gripper trigger와 별도
slow-start는 없다.

## 8. A2 joystick 속도 mapping

입력 배열 순서는 다음과 같다.

```text
[left_x, left_y, left_tact, right_x, right_y, right_tact]
```

| Policy command | 입력 | 변환 | 범위 |
|---|---|---|---|
| `linear.x` | `left_y` (RadioMaster `CH3`, 왼쪽 세로축) | 부호 반전 | `[-0.5, 1.0] m/s` |
| `linear.y` | `left_x` (RadioMaster `CH4`, 왼쪽 가로축) | 그대로 | `[-0.3, 0.3] m/s` |
| `angular.z` | `right_x` (RadioMaster `CH1`, 오른쪽 가로축) | 부호 반전 | `[-1.0, 1.0] rad/s` |

A2의 `ffw_joystick_controller`에 입력되기 전에 왼쪽 X/Y 축은 hardware
configuration에서 이미 한 번 반전된다. 위 변환은 그 upstream 반전을 고려해
실제 조작 방향이 RadioMaster Pocket과 같아지도록 정의한 값이다.

## 9. 로컬 GPU WBC dry-run

별도 터미널에서 실행한다. ROS setup은 source하지 않는다.
`--publish-commands`가 없으므로 최종 impedance command는 발행하지 않고
상태 및 속도 진단만 발행한다.

```bash
conda activate k1-decoupled-wbc
cd /absolute/path/to/lerobot_robot_ros2_zenoh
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

필요한 네 입력이 모두 fresh하면 다음 상태가 출력된다.

```text
WBC state: DRY_RUN_ACTIVE
```

`waiting_for_joint_state`, `waiting_for_imu`, `waiting_for_upper_body`,
`waiting_for_joystick`는 표시된 외부 입력이 아직 없거나 timeout됐다는 뜻이다.

## 10. 최종 command 발행

dry-run을 `Ctrl-C`로 종료한 뒤 최종 토픽 publisher가 없는지 확인한다. 이것은
중복 actuator command를 막기 위한 필수 안전 확인이다.

```bash
zenoh-ros2 \
  --router "${ROUTER_IP}:${ROUTER_PORT}" \
  --domain-id "$ROS_DOMAIN_ID" \
  topic info -v /joint_group_impedance_controller/commands
```

`Publisher count: 0`일 때만 live runtime을 실행한다.

```bash
conda activate k1-decoupled-wbc
cd /absolute/path/to/lerobot_robot_ros2_zenoh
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

정상 상태는 `WBC state: ACTIVE`다. 다른 command publisher, 입력 timeout,
정책 오류가 감지되면 `DAMPING:<원인>`으로 전환한다.

## 11. 최종 메시지 구성

```text
positions[23]   = policy 하체 target[13] + A2 상체 target[10]
feedforward[23] = 0
kp[23]          = YAML에 정의된 고정 gain
kd[23]          = YAML에 정의된 고정 gain
```

하체 target은 `default_position + 0.25 * policy_action`으로 계산한 뒤 물리
관절 범위 중앙 기준 90% soft limit로 clamp한다. 상체 target은 command
limit으로 clamp하고 학습 계약에 포함된 `1.5 rad/s` rate limit을 적용한다.
별도 slow-start나 gain ramp는 없다.

입력 또는 정책 fault의 damping command는 현재 측정 position,
`feedforward=0`, `kp=0`, `kd=3`이다.

## 12. 종료 순서

1. `k1-decoupled-wbc`를 `Ctrl-C`로 종료한다.
2. A2 상체 LeRobot transport를 `Ctrl-C`로 종료한다.
3. AI Worker container 안의 A2 Leader launch를 `Ctrl-C`로 종료한다.
4. 그 다음 외부 K1 ROS/controller 및 router는 해당 시스템의 절차로 종료한다.
