#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-cuda49:49b688974-torchvision}"
PORT_BASE="${PORT_BASE:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"

if [[ -f /.dockerenv ]]; then
    MODEL="${MODEL:-/models/Qwen3-30B-A3B}"
    test -f "${MODEL}/config.json"
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
    pids=()
    cleanup() {
        kill "${pids[@]}" 2>/dev/null || true
    }
    trap cleanup INT TERM

    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${rank}" /opt/vllm/bin/vllm serve "${MODEL}" \
            --host 0.0.0.0 \
            --port "$((PORT_BASE + rank))" \
            --tensor-parallel-size 1 \
            --data-parallel-size 4 \
            --data-parallel-rank "${rank}" \
            --data-parallel-address 127.0.0.1 \
            --data-parallel-rpc-port "${DP_RPC_PORT}" \
            --enable-expert-parallel \
            --all2all-backend allgather_reducescatter \
            --max-model-len 4096 \
            --max-num-seqs 8 \
            --max-num-batched-tokens 4096 \
            --gpu-memory-utilization 0.90 \
            --enforce-eager &
        pids+=("$!")
    done

    status=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            status=1
            break
        fi
    done
    if ((status)); then
        cleanup
        wait "${pids[@]}" 2>/dev/null || true
    fi
    exit "${status}"
fi

MODEL="${MODEL:-/root/hlin76/models/Qwen3-30B-A3B}"
MODEL_IN_CONTAINER="/models/$(basename "${MODEL}")"
NAME="${NAME:-vllm-cuda49-single-dp4tp1ep4}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-cuda49-logs}"

"${SCRIPT_DIR}/../kill.sh"
mkdir -p "${LOG_DIR}"
test -f "${MODEL}/config.json"
docker rm -f "${NAME}" >/dev/null 2>&1 || true
docker run -d \
    --name "${NAME}" \
    --gpus all \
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
    -e MODEL="${MODEL_IN_CONTAINER}" \
    -e PORT_BASE="${PORT_BASE}" \
    -e DP_RPC_PORT="${DP_RPC_PORT}" \
    "${IMAGE}" \
    bash /scripts/1Docker_4GPU_DP4TP1EP4/start.sh

printf 'Started four external-DP instances in one Docker on ports %s through %s.\n' \
    "${PORT_BASE}" "$((PORT_BASE + 3))"
printf 'Following container logs; Ctrl-C stops log streaming but leaves the service running.\n'
docker logs --follow "${NAME}" 2>&1
