# K1 decoupled WBC Jetson container

이 컨테이너는 ROS 및 `rclpy`를 설치하지 않는다. Jetson CUDA PyTorch와
`zenoh-ros2-sdk`만 사용해 host 또는 원격 Zenoh router와 통신한다.

기본 베이스는 다음과 같다.

```text
dustynv/l4t-pytorch:r36.3.0-cu124
```

## 1. Jetson에 파일 배치

다음 두 디렉터리가 같은 상위 디렉터리에 있는 구성을 기본값으로 지원한다.

```text
~/Downloads/
  lerobot_robot_ros2_zenoh_backup/
  decoupled_wbc_policy/exported/policy.pt
```

다른 위치라면 환경 파일에 모델의 절대 경로를 지정한다.

```bash
cd ~/Downloads/lerobot_robot_ros2_zenoh_backup
cp docker/.env.example docker/.env
nano docker/.env
```

최소 수정 항목은 다음과 같다.

```dotenv
K1_WBC_MODEL_HOST_PATH=/absolute/path/to/policy.pt
K1_WBC_ROUTER_IP=127.0.0.1
ROS_DOMAIN_ID=30
K1_WBC_PUBLISH_COMMANDS=0
```

## 2. 이미지 빌드

Jetson에서만 실행한다.

```bash
cd ~/Downloads/lerobot_robot_ros2_zenoh_backup
./docker/container.sh build
```

wrapper는 `aarch64`, JetPack 6/L4T R36, NVIDIA Docker runtime 및 Docker
filesystem의 최소 15 GiB 여유 공간을 확인한 후 이미지를 빌드한다.

## 3. DRY-RUN 실행

먼저 `docker/.env`의 `K1_WBC_PUBLISH_COMMANDS=0`을 유지한다.

```bash
./docker/container.sh start
./docker/container.sh logs
```

정상 시작 로그에는 다음 정보가 포함된다.

```text
Jetson WBC preflight OK: ... cuda=True ... device=cuda
DRY-RUN mode: final JointImpedanceCommand publishing is disabled.
WBC state: DRY_RUN_ACTIVE
```

## 4. 실제 command 발행

기존 policy bridge와 `k1_lerobot_safety`를 포함해 최종 command publisher가
없는 상태에서만 `docker/.env`를 다음처럼 변경한다.

```dotenv
K1_WBC_PUBLISH_COMMANDS=1
```

그 다음 컨테이너를 재생성한다.

```bash
./docker/container.sh restart
./docker/container.sh logs
```

컨테이너는 다음 명령과 동등하게 실행된다.

```bash
k1-decoupled-wbc \
  --config /opt/k1-decoupled-wbc/lerobot_robot_ros2_zenoh/config/k1_decoupled_wbc.yaml \
  --model /models/policy.pt \
  --device cuda \
  --router-ip 127.0.0.1 \
  --router-port 7447 \
  --domain-id 30 \
  --publish-commands
```

## 5. 운영 명령

```bash
./docker/container.sh status
./docker/container.sh logs
./docker/container.sh enter
./docker/container.sh stop
```

`restart: "no"`이므로 Jetson 또는 Docker daemon 재시작 뒤 robot command가
자동으로 재개되지 않는다. A2 ROS launch와 K1 ROS/controller는 기존 ROS 환경
또는 별도 컨테이너에서 실행하고, 이 컨테이너는 host network의 Zenoh router만
사용한다.
