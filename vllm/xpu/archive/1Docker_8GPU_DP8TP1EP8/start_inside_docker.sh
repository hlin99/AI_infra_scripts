#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
PORT_BASE="${PORT_BASE:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
LOG_DIR="${LOG_DIR:-/root/vllm-logs/dp8tp1ep8}"

test -f "${MODEL}/config.json"
mkdir -p "${LOG_DIR}"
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
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --gpu-memory-utilization 0.75 \
        --max-model-len 4096 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 4096 \
        >"${LOG_DIR}/rank${rank}.log" 2>&1 &
    pids+=("$!")
done

printf 'Started DP8TP1EP8 instances on ports %s through %s.\n' \
    "${PORT_BASE}" "$((PORT_BASE + 7))"
tail -qF "${LOG_DIR}"/rank*.log &
tail_pid=$!
wait "${pids[@]}"
kill "${tail_pid}" 2>/dev/null || true
