#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
PORT="${PORT:-8000}"
NAME="${NAME:-vllm-xpu-native-dp8tp1ep8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs}"

test -f "${MODEL}/config.json"
docker image inspect "${IMAGE}" >/dev/null
"${SCRIPT_DIR}/../stop.sh"
mkdir -p "${LOG_DIR}"

devices=()
for xpu in {1..8}; do
    devices+=(--device "/dev/dri/card${xpu}")
    devices+=(--device "/dev/dri/renderD$((127 + xpu))")
done

docker run -d \
    --name "${NAME}" \
    --network host \
    --ipc host \
    --shm-size 16g \
    --privileged \
    --ulimit memlock=-1:-1 \
    "${devices[@]}" \
    -v /shared/models:/shared/models:ro \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e VLLM_MOE_DP_CHUNK_SIZE=64 \
    -e GLOO_SOCKET_IFNAME=lo \
    -e CCL_ZE_IPC_EXCHANGE=pidfd \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc "exec vllm serve '${MODEL}' \
        --host 0.0.0.0 \
        --port '${PORT}' \
        --served-model-name '${SERVED_MODEL_NAME}' \
        --dtype auto \
        --tensor-parallel-size 1 \
        --data-parallel-size 8 \
        --data-parallel-size-local 8 \
        --data-parallel-backend mp \
        --distributed-executor-backend mp \
        --enable-expert-parallel \
        --all2all-backend allgather_reducescatter \
        --enforce-eager \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --gpu-memory-utilization 0.75 \
        --max-model-len 4096 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 4096" >/dev/null

printf 'Started native DP8TP1EP8 on port %s.\n' "${PORT}"
docker logs --follow "${NAME}" 2>&1
