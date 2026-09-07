#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
compose_file="${script_dir}/docker-compose.jetson.yml"
env_file="${K1_WBC_ENV_FILE:-${script_dir}/.env}"
compose_args=(-f "${compose_file}")

if [[ -f "${env_file}" ]]; then
  compose_args=(--env-file "${env_file}" "${compose_args[@]}")
else
  export K1_WBC_MODEL_HOST_PATH="${K1_WBC_MODEL_HOST_PATH:-${project_root}/../decoupled_wbc_policy/exported/policy.pt}"
fi

compose() {
  docker compose "${compose_args[@]}" "$@"
}

require_jetson() {
  [[ "$(uname -m)" == "aarch64" ]] || {
    echo "This command must run on the Jetson (aarch64), not $(uname -m)." >&2
    exit 1
  }
  [[ -r /etc/nv_tegra_release ]] || {
    echo "/etc/nv_tegra_release is missing; this does not look like Jetson L4T." >&2
    exit 1
  }
  grep -q '^# R36' /etc/nv_tegra_release || {
    echo "This image requires JetPack 6 / L4T R36." >&2
    exit 1
  }
  docker info --format '{{json .Runtimes}}' | grep -q 'nvidia' || {
    echo "The NVIDIA Docker runtime is unavailable." >&2
    exit 1
  }
}

require_build_space() {
  local docker_root available_kib minimum_kib
  docker_root="$(docker info --format '{{.DockerRootDir}}')"
  available_kib="$(df -Pk "${docker_root}" | awk 'NR==2 {print $4}')"
  minimum_kib=$((15 * 1024 * 1024))
  if (( available_kib < minimum_kib )); then
    echo "Docker filesystem has less than 15 GiB free: ${docker_root}" >&2
    exit 1
  fi
}

usage() {
  echo "Usage: $0 {build|start|stop|restart|logs|status|enter|config}"
  echo ""
  echo "  build    Build the ROS-free Jetson CUDA image"
  echo "  start    Start using docker/.env (default is DRY-RUN)"
  echo "  stop     Stop and remove the container"
  echo "  restart  Recreate the container after configuration changes"
  echo "  logs     Follow WBC logs"
  echo "  status   Show container state and health"
  echo "  enter    Open a shell in the running container"
  echo "  config   Render the resolved Compose configuration"
}

command="${1:-}"
case "${command}" in
  build)
    require_jetson
    require_build_space
    compose build k1_decoupled_wbc
    ;;
  start)
    require_jetson
    compose up -d k1_decoupled_wbc
    compose logs --tail=80 k1_decoupled_wbc
    ;;
  stop)
    compose down
    ;;
  restart)
    require_jetson
    compose up -d --force-recreate k1_decoupled_wbc
    compose logs --tail=80 k1_decoupled_wbc
    ;;
  logs)
    compose logs -f --tail=200 k1_decoupled_wbc
    ;;
  status)
    compose ps
    ;;
  enter)
    compose exec k1_decoupled_wbc bash
    ;;
  config)
    compose config
    ;;
  *)
    usage
    exit 2
    ;;
esac
