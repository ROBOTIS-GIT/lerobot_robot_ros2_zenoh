#!/usr/bin/env bash

set -euo pipefail

config_path="${K1_WBC_CONFIG:-/opt/k1-decoupled-wbc/lerobot_robot_ros2_zenoh/config/k1_decoupled_wbc.yaml}"
model_path="${K1_WBC_MODEL:-/models/policy.pt}"
device="${K1_WBC_DEVICE:-cuda}"
router_ip="${K1_WBC_ROUTER_IP:-127.0.0.1}"
router_port="${K1_WBC_ROUTER_PORT:-7447}"
domain_id="${ROS_DOMAIN_ID:-30}"
publish_commands="${K1_WBC_PUBLISH_COMMANDS:-0}"

[[ -r /etc/nv_tegra_release ]] || {
  echo "Jetson L4T metadata is unavailable at /etc/nv_tegra_release." >&2
  exit 1
}
grep -q '^# R36' /etc/nv_tegra_release || {
  echo "This image requires JetPack 6 / L4T R36." >&2
  cat /etc/nv_tegra_release >&2
  exit 1
}
[[ -r "${config_path}" ]] || {
  echo "WBC config is not readable: ${config_path}" >&2
  exit 1
}
[[ -f "${model_path}" && -r "${model_path}" ]] || {
  echo "WBC TorchScript model is not readable: ${model_path}" >&2
  exit 1
}
[[ "${router_port}" =~ ^[0-9]+$ ]] || {
  echo "K1_WBC_ROUTER_PORT must be an integer: ${router_port}" >&2
  exit 1
}
[[ "${domain_id}" =~ ^[0-9]+$ ]] || {
  echo "ROS_DOMAIN_ID must be a non-negative integer: ${domain_id}" >&2
  exit 1
}

export K1_WBC_CONFIG_CHECK="${config_path}"
export K1_WBC_MODEL_CHECK="${model_path}"
export K1_WBC_DEVICE_CHECK="${device}"

python3 - <<'PY'
import os

import numpy as np
import torch

from lerobot_robot_ros2_zenoh.k1_decoupled_wbc_core import (
    TorchScriptPolicy,
    load_config,
)

config = load_config(os.environ["K1_WBC_CONFIG_CHECK"])
device = os.environ["K1_WBC_DEVICE_CHECK"]
if device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")

policy_config = config["policy"]
policy = TorchScriptPolicy(
    os.environ["K1_WBC_MODEL_CHECK"],
    expected_sha256=str(policy_config["model_sha256"]),
    input_dim=int(policy_config["observation_dim"]),
    output_dim=int(policy_config["action_dim"]),
    device=device,
)
output = policy(np.zeros(int(policy_config["observation_dim"]), dtype=np.float32))
if output.shape != (int(policy_config["action_dim"]),):
    raise SystemExit(f"Unexpected policy output shape: {output.shape}")

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
print(
    "Jetson WBC preflight OK: "
    f"torch={torch.__version__}, cuda={torch.cuda.is_available()}, gpu={gpu}, "
    f"device={device}",
    flush=True,
)
PY

args=(
  --config "${config_path}"
  --model "${model_path}"
  --device "${device}"
  --router-ip "${router_ip}"
  --router-port "${router_port}"
  --domain-id "${domain_id}"
)

case "${publish_commands,,}" in
  1|true|yes|on)
    args+=(--publish-commands)
    echo "LIVE command publishing is enabled."
    ;;
  0|false|no|off)
    echo "DRY-RUN mode: final JointImpedanceCommand publishing is disabled."
    ;;
  *)
    echo "K1_WBC_PUBLISH_COMMANDS must be 0/1 or false/true." >&2
    exit 1
    ;;
esac

exec k1-decoupled-wbc "${args[@]}"
