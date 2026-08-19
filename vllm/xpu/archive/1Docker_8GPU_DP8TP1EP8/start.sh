#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
PORT_BASE="${PORT_BASE:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
NAME="${NAME:-vllm-xpu-dp8tp1ep8-single}"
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
    --cap-add SYS_PTRACE \
    --cap-add SYS_NICE \
    --cap-add IPC_LOCK \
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
    -e MODEL="${MODEL}" \
    -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
    -e PORT_BASE="${PORT_BASE}" \
    -e DP_RPC_PORT="${DP_RPC_PORT}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc '
        pids=()
        cleanup() {
            kill "${pids[@]}" 2>/dev/null || true
        }
        trap cleanup INT TERM
        for rank in {0..7}; do
            ZE_AFFINITY_MASK="${rank}" \
            RANK="${rank}" \
            LOCAL_RANK="${rank}" \
            WORLD_SIZE=8 \
            vllm serve "${MODEL}" \
                --host 0.0.0.0 \
                --port "$((PORT_BASE + rank))" \
                --served-model-name "${SERVED_MODEL_NAME}" \
                --dtype auto \
                --tensor-parallel-size 1 \
                --no-enable-prefix-caching \
                --no-enable-chunked-prefill \
                --data-parallel-size 8 \
                --data-parallel-size-local 1 \
                --data-parallel-rank "${rank}" \
                --data-parallel-address 127.0.0.1 \
                --data-parallel-rpc-port "${DP_RPC_PORT}" \
                --data-parallel-backend mp \
                --distributed-executor-backend mp \
                --enable-expert-parallel \
                --all2all-backend allgather_reducescatter \
                --enforce-eager \
                --gpu-memory-utilization 0.75 \
                --max-model-len 4096 \
                --max-num-seqs 8 \
                --max-num-batched-tokens 4096 &
            pids+=("$!")
        done
        wait "${pids[@]}"
    ' >/dev/null

printf 'Started DP8TP1EP8 in one Docker container on ports %s through %s.\n' \
    "${PORT_BASE}" "$((PORT_BASE + 7))"
docker logs --follow "${NAME}" 2>&1
