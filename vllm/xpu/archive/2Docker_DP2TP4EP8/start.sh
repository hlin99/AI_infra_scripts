#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs}"

test -f "${MODEL}/config.json"
docker image inspect "${IMAGE}" >/dev/null
"${SCRIPT_DIR}/../stop.sh"
mkdir -p "${LOG_DIR}"

common_args=(
    -d
    --network host
    --ipc host
    --shm-size 16g
    --cap-add SYS_PTRACE
    --cap-add SYS_NICE
    --cap-add IPC_LOCK
    --ulimit memlock=-1:-1
    -v /shared/models:/shared/models:ro
    -e VLLM_TARGET_DEVICE=xpu
    -e VLLM_USE_V2_MODEL_RUNNER=0
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=1
    -e VLLM_XPU_ENABLE_XPU_GRAPH=1
    -e GLOO_SOCKET_IFNAME=lo
    -e CCL_SYCL_ALLGATHERV_SCALEOUT=direct
    -e CCL_SYCL_ALLREDUCE_SCALEOUT=direct
    -e CCL_SYCL_REDUCE_SCATTER_SCALEOUT=direct
)

launch_rank() {
    local rank="$1"
    local port="$2"
    local devices="$3"
    shift 3
    local name="vllm-xpu-dp2tp4ep8-rank${rank}"

    docker run "${common_args[@]}" \
        --name "${name}" \
        --hostname "${name}" \
        -e ZE_AFFINITY_MASK=0,1,2,3 \
        "$@" \
        --entrypoint /bin/bash \
        "${IMAGE}" \
        -lc "exec vllm serve '${MODEL}' \
            --host 0.0.0.0 \
            --port '${port}' \
            --served-model-name '${SERVED_MODEL_NAME}' \
            --dtype auto \
            --tensor-parallel-size 4 \
            --data-parallel-size 2 \
            --data-parallel-size-local 1 \
            --data-parallel-rank '${rank}' \
            --data-parallel-address 127.0.0.1 \
            --data-parallel-rpc-port '${DP_RPC_PORT}' \
            --data-parallel-backend mp \
            --distributed-executor-backend mp \
            --enable-expert-parallel \
            --all2all-backend allgather_reducescatter \
            --gpu-memory-utilization 0.90 \
            --max-model-len 4096 \
            --max-num-seqs 8 \
            --max-num-batched-tokens 4096" >/dev/null
}

launch_rank 0 8000 0,1,2,3 \
    --device /dev/dri/card1 --device /dev/dri/renderD128 \
    --device /dev/dri/card2 --device /dev/dri/renderD129 \
    --device /dev/dri/card3 --device /dev/dri/renderD130 \
    --device /dev/dri/card4 --device /dev/dri/renderD131
launch_rank 1 8001 4,5,6,7 \
    --device /dev/dri/card5 --device /dev/dri/renderD132 \
    --device /dev/dri/card6 --device /dev/dri/renderD133 \
    --device /dev/dri/card7 --device /dev/dri/renderD134 \
    --device /dev/dri/card8 --device /dev/dri/renderD135

printf 'Started DP2TP4EP8 in two Docker containers on ports 8000 and 8001.\n'
log_pids=()
for rank in 0 1; do
    docker logs --follow "vllm-xpu-dp2tp4ep8-rank${rank}" 2>&1 \
        | sed -u "s/^/[rank${rank}] /" &
    log_pids+=("$!")
done
trap 'kill "${log_pids[@]}" 2>/dev/null || true' INT TERM
wait "${log_pids[@]}"
