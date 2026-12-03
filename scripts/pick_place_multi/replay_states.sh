#!/usr/bin/env bash
# State replay for LeIsaac-SO101-PickPlaceMulti-Cube-v0 (DR disabled by default).
#
# Usage:
#   bash scripts/pick_place_multi/replay_states.sh
#   DATASET=./datasets/ppm_cube_leader.hdf5 SELECT_EPISODES="0 1" bash scripts/pick_place_multi/replay_states.sh
#   MODE=action bash scripts/pick_place_multi/replay_states.sh
set -euo pipefail

ISAAC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
LEROBOT_RL="${LEROBOT_RL:-}"
if [[ -z "${LEROBOT_RL}" && -d "${ISAAC_ROOT}/../code_lerobto/lerobot-rl-stu/calibration" ]]; then
  LEROBOT_RL="$(cd "${ISAAC_ROOT}/../code_lerobto/lerobot-rl-stu" && pwd)"
fi
CALIBRATION="${CALIBRATION:-}"
if [[ -z "${CALIBRATION}" && -n "${LEROBOT_RL}" ]]; then
  CALIBRATION="${LEROBOT_RL}/calibration/camera.json"
fi
IMAGE="${LEISAAC_IMAGE:-isaac-lab:4.5.0-v2.1.1-leisaac-v0.1.2-src}"
TASK="${TASK:-LeIsaac-SO101-PickPlaceMulti-Cube-v0}"
DATASET="${DATASET:-./datasets/ppm_cube_leader.hdf5}"
MODE="${MODE:-state}"
STEP_HZ="${STEP_HZ:-30}"
SELECT_EPISODES="${SELECT_EPISODES:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
GPU_ID="${GPU_ID:-0}"
DRI_CARD="${DRI_CARD:-/dev/dri/card0}"
DRI_RENDER="${DRI_RENDER:-/dev/dri/renderD128}"
PUBLIC_IP="${PUBLIC_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
PUBLIC_IP="${PUBLIC_IP:-127.0.0.1}"

if docker ps -a --format '{{.Names}}' | grep -qx 'leisaac-replay-states'; then
  echo "Container leisaac-replay-states already exists. Remove it first: docker rm -f leisaac-replay-states" >&2
  exit 1
fi

SEL_FLAG=""
if [[ -n "${SELECT_EPISODES}" ]]; then
  SEL_FLAG="--select_episodes ${SELECT_EPISODES}"
fi

CAL_MOUNT=()
CAL_FLAG=""
if [[ -n "${LEROBOT_RL}" ]]; then
  CAL_MOUNT+=(-v "${LEROBOT_RL}:${LEROBOT_RL}")
fi
if [[ -n "${CALIBRATION}" ]]; then
  CAL_FLAG="--calibration ${CALIBRATION}"
fi

echo "WebRTC client -> ${PUBLIC_IP}:49100"
echo "Replay ${DATASET}  task=${TASK}  mode=${MODE}  DR=off  step_hz=${STEP_HZ}"
echo "Calibration ${CALIBRATION:-<not found; pass CALIBRATION=...>}"

DRI_ARGS=()
[[ -e "${DRI_CARD}" ]] && DRI_ARGS+=(--device "${DRI_CARD}")
[[ -e "${DRI_RENDER}" ]] && DRI_ARGS+=(--device "${DRI_RENDER}")

exec docker run --name leisaac-replay-states --rm -it \
  --runtime=nvidia --gpus "device=${GPU_ID}" \
  --network host \
  "${DRI_ARGS[@]}" \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=Y \
  -e "NVIDIA_VISIBLE_DEVICES=${GPU_ID}" \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e OMNI_KIT_ACCEPT_EULA=YES \
  -e "PUBLIC_IP=${PUBLIC_IP}" \
  -e PYTHONPATH="/leisaac/source/leisaac${PYTHONPATH:+:$PYTHONPATH}" \
  -v "${ISAAC_ROOT}/cache/kit:/isaac-sim/kit/cache:rw" \
  -v "${ISAAC_ROOT}/cache/ov:/root/.cache/ov:rw" \
  -v "${ISAAC_ROOT}/cache/pip:/root/.cache/pip:rw" \
  -v "${ISAAC_ROOT}/cache/glcache:/root/.cache/nvidia/GLCache:rw" \
  -v "${ISAAC_ROOT}/cache/computecache:/root/.nv/ComputeCache:rw" \
  -v "${ISAAC_ROOT}/logs:/root/.nvidia-omniverse/logs:rw" \
  -v "${ISAAC_ROOT}/data:/root/.local/share/ov/data:rw" \
  -v "${ISAAC_ROOT}/documents:/root/Documents:rw" \
  -v "${ISAAC_ROOT}/IsaacLab:/isaaclab" \
  -v "${ISAAC_ROOT}/leisaac:/leisaac" \
  "${CAL_MOUNT[@]}" \
  -w /leisaac \
  --entrypoint bash \
  "${IMAGE}" \
  -lc "exec /isaac-sim/python.sh /leisaac/scripts/pick_place_multi/replay_states.py \
  --task ${TASK} \
  --dataset_file ${DATASET} \
  --mode ${MODE} \
  --step_hz ${STEP_HZ} \
  --device cuda:0 \
  --enable_cameras \
  --livestream 2 \
  ${SEL_FLAG} ${CAL_FLAG} ${EXTRA_ARGS}"
