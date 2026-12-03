#!/usr/bin/env bash
# SO101 Leader teleop recording for LeIsaac-SO101-PickPlaceMulti-Cube-v0.
#
# When the SO101 leader is attached to another machine, WebRTC carries video and
# B/R keys while joint angles are forwarded by leader_bridge.py over TCP.
#
# Terminal 1 (Isaac server):
#   bash scripts/pick_place_multi/teleop_sparse_leader.sh
# Terminal 2 (machine with the leader arm, in the lerobot env):
#   python leader_bridge.py --port <SERIAL_PORT> --id <LEADER_ID> --host <SERVER_IP> --tcp-port 8765
#
# In the WebRTC client, click the viewport, then:
#   B start control and recording (then move the leader)
#   R discard the episode and reset (not written)
#   Success is the sim check (in the zone, hand clear, held 10 steps).
#   That saves the episode and resets immediately. N does nothing.
#   Ctrl+C in this terminal quits
#
# Adjust GPU_ID / DRI_CARD / DRI_RENDER to match your host if needed.
set -euo pipefail

ISAAC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
IMAGE="${LEISAAC_IMAGE:-isaac-lab:4.5.0-v2.1.1-leisaac-v0.1.2-src}"
TASK="${TASK:-LeIsaac-SO101-PickPlaceMulti-Cube-v0}"
DATASET="${DATASET:-./datasets/ppm_cube_leader.hdf5}"
NUM_DEMOS="${NUM_DEMOS:-0}"
LEADER_BRIDGE_PORT="${LEADER_BRIDGE_PORT:-8765}"
GPU_ID="${GPU_ID:-0}"
DRI_CARD="${DRI_CARD:-/dev/dri/card0}"
DRI_RENDER="${DRI_RENDER:-/dev/dri/renderD128}"
PUBLIC_IP="${PUBLIC_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
PUBLIC_IP="${PUBLIC_IP:-127.0.0.1}"

if docker ps -a --format '{{.Names}}' | grep -qx 'leisaac-teleop-leader'; then
  echo "Container leisaac-teleop-leader already exists. Remove it first: docker rm -f leisaac-teleop-leader" >&2
  exit 1
fi
echo "WebRTC client -> ${PUBLIC_IP}:49100"
echo "On the leader machine: python leader_bridge.py --port <SERIAL_PORT> --id <LEADER_ID> --host ${PUBLIC_IP} --tcp-port ${LEADER_BRIDGE_PORT}"
echo "Dataset (in container) -> ${DATASET}   sim success saves and resets, stop at NUM_DEMOS=${NUM_DEMOS} (0 = until Ctrl+C)"

DRI_ARGS=()
[[ -e "${DRI_CARD}" ]] && DRI_ARGS+=(--device "${DRI_CARD}")
[[ -e "${DRI_RENDER}" ]] && DRI_ARGS+=(--device "${DRI_RENDER}")

exec docker run --name leisaac-teleop-leader --rm -it \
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
  -w /leisaac \
  --entrypoint bash \
  "${IMAGE}" \
  -lc "mkdir -p /leisaac/datasets
exec /isaac-sim/python.sh /leisaac/scripts/environments/teleoperation/teleop_se3_agent.py \
  --task ${TASK} \
  --teleop_device so101leader \
  --leader_remote 0.0.0.0:${LEADER_BRIDGE_PORT} \
  --num_envs 1 \
  --device cuda:0 \
  --enable_cameras \
  --livestream 2 \
  --record \
  --step_hz 30 \
  --num_demos ${NUM_DEMOS} \
  --dataset_file ${DATASET}"
