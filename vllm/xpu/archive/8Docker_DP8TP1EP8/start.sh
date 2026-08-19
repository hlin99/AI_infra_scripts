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

for rank in {0..7}; do
    xpu=$((rank + 1))
    render=$((rank + 128))
    name="vllm-xpu-dp8tp1ep8-rank${rank}"
    docker run -d \
        --name "${name}" \
        --hostname "${name}" \
        --network host \
        --ipc host \
        --shm-size 16g \
        --privileged \
        --cap-add SYS_PTRACE \
        --cap-add SYS_NICE \
        --cap-add IPC_LOCK \
        --ulimit memlock=-1:-1 \
        --device "/dev/dri/card${xpu}" \
        --device "/dev/dri/renderD${render}" \
        -v /dev/dri:/dev/dri:ro \
        -v /shared/models:/shared/models:ro \
        -e VLLM_TARGET_DEVICE=xpu \
        -e VLLM_USE_V2_MODEL_RUNNER=0 \
        -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
        -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        -e GLOO_SOCKET_IFNAME=lo \
        -e CCL_LOCAL_RANK=0 \
        -e CCL_LOCAL_SIZE=1 \
        -e CCL_ZE_IPC_EXCHANGE=drmfd \
        -e ZE_AFFINITY_MASK=0 \
        --entrypoint /bin/bash \
        "${IMAGE}" \
        -lc "exec vllm serve '${MODEL}' \
            --host 0.0.0.0 \
            --port $((8000 + rank)) \
            --served-model-name '${SERVED_MODEL_NAME}' \
            --dtype auto \
            --tensor-parallel-size 1 \
            --data-parallel-size 8 \
            --data-parallel-size-local 1 \
            --data-parallel-rank ${rank} \
            --data-parallel-address 127.0.0.1 \
            --data-parallel-rpc-port '${DP_RPC_PORT}' \
            --data-parallel-backend mp \
            --distributed-executor-backend mp \
            --enable-expert-parallel \
            --all2all-backend allgather_reducescatter \
            --enforce-eager \
            --gpu-memory-utilization 0.75 \
            --max-model-len 4096 \
            --max-num-seqs 8 \
            --max-num-batched-tokens 4096" >/dev/null
done

echo 'Started DP8TP1EP8 in eight Docker containers on ports 8000 through 8007.'
log_pids=()
for rank in {0..7}; do
    docker logs --follow "vllm-xpu-dp8tp1ep8-rank${rank}" 2>&1 \
        | sed -u "s/^/[rank${rank}] /" &
    log_pids+=("$!")
done
trap 'kill "${log_pids[@]}" 2>/dev/null || true' INT TERM
wait "${log_pids[@]}"
