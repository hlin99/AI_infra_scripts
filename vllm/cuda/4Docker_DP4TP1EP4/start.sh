#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-cuda49:49b688974-torchvision}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"

if [[ -f /.dockerenv ]]; then
    RANK="${RANK:?Set RANK to a value from 0 through 3 when running in Docker.}"
    [[ "${RANK}" =~ ^[0-3]$ ]] || {
        echo "RANK must be a value from 0 through 3." >&2
        exit 1
    }
    MODEL="${MODEL:-/models/Qwen3-30B-A3B}"
    PORT="${PORT:-$((8000 + RANK))}"
    test -f "${MODEL}/config.json"
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
    exec /opt/vllm/bin/vllm serve "${MODEL}" \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --tensor-parallel-size 1 \
        --data-parallel-size 4 \
        --data-parallel-rank "${RANK}" \
        --data-parallel-address "${DP_ADDRESS:-127.0.0.1}" \
        --data-parallel-rpc-port "${DP_RPC_PORT}" \
        --enable-expert-parallel \
        --all2all-backend allgather_reducescatter \
        --max-model-len 4096 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.90 \
        --enforce-eager
fi

MODEL="${MODEL:-/root/hlin76/models/Qwen3-30B-A3B}"
MODEL_IN_CONTAINER="/models/$(basename "${MODEL}")"
NAME_PREFIX="${NAME_PREFIX:-vllm-cuda49-dp4tp1ep4}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-cuda49-logs}"

"${SCRIPT_DIR}/../kill.sh"
mkdir -p "${LOG_DIR}"
test -f "${MODEL}/config.json"

for rank in 0 1 2 3; do
    docker rm -f "${NAME_PREFIX}-rank${rank}" >/dev/null 2>&1 || true
    docker run -d \
        --name "${NAME_PREFIX}-rank${rank}" \
        --hostname "${NAME_PREFIX}-rank${rank}" \
        --gpus "device=${rank}" \
        --network host \
        --ipc host \
        --shm-size 16g \
        -v /root/hlin76/vllm-dp4tp1ep4-build:/workspace/vllm:ro \
        -v /root/hlin76/models:/models:ro \
        -v "${LOG_DIR}:/logs" \
        -v "${SCRIPT_DIR}/..:/scripts:ro" \
        -e VLLM_TARGET_DEVICE=cuda \
        -e NCCL_DEBUG=INFO \
        -e NCCL_P2P_DISABLE=1 \
        "${IMAGE}" \
        bash -lc "
            exec /opt/vllm/bin/vllm serve '${MODEL_IN_CONTAINER}' \
                --host 0.0.0.0 \
                --port $((8000 + rank)) \
                --tensor-parallel-size 1 \
                --data-parallel-size 4 \
                --data-parallel-rank ${rank} \
                --data-parallel-address 127.0.0.1 \
                --data-parallel-rpc-port ${DP_RPC_PORT} \
                --enable-expert-parallel \
                --all2all-backend allgather_reducescatter \
                --max-model-len 4096 \
                --max-num-seqs 8 \
                --max-num-batched-tokens 4096 \
                --gpu-memory-utilization 0.90 \
                --enforce-eager"
done

printf 'Started four external-DP instances on ports 8000, 8001, 8002, and 8003.\n'
printf 'Following container logs; Ctrl-C stops log streaming but leaves services running.\n'

log_pids=()
for rank in 0 1 2 3; do
    docker logs --follow "${NAME_PREFIX}-rank${rank}" 2>&1 \
        | sed -u "s/^/[rank${rank}] /" &
    log_pids+=("$!")
done

trap 'kill "${log_pids[@]}" 2>/dev/null || true' INT TERM
wait "${log_pids[@]}"
