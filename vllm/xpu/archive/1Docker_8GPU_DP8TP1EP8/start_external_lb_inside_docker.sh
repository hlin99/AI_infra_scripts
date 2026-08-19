#!/usr/bin/env bash
# Launch DP8/TP1/EP8 as 8 independent vLLM API servers (external load balancing).
# Each rank owns one XPU and exposes its own OpenAI endpoint on BASE_PORT+rank.
set -euo pipefail

DP_SIZE="${DP_SIZE:-8}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
BASE_PORT="${BASE_PORT:-8000}"
DP_MASTER_ADDR="${DP_MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
LOG_DIR="${LOG_DIR:-/root/vllm-logs/external-lb-dp8}"

test -f "${MODEL}/config.json"
mkdir -p "${LOG_DIR}"

for port in $(seq "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))") "${DP_RPC_PORT}"; do
    port_hex="$(printf '%04X' "${port}")"
    if awk -v port="${port_hex}" '
        NR > 1 && $2 ~ ":" port "$" && $4 == "0A" { found = 1 }
        END { exit(found ? 0 : 1) }
    ' /proc/net/tcp /proc/net/tcp6; then
        echo "ERROR: port ${port} is already in use"
        exit 1
    fi
done

pids=()
cleanup() {
    kill "${pids[@]}" 2>/dev/null || true
}
trap cleanup INT TERM

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    port="$((BASE_PORT + rank))"
    log_file="${LOG_DIR}/rank${rank}_port${port}.log"

    # Do not set ZE_AFFINITY_MASK: XPUWorker expects all devices to be visible
    # and derives its card from data_parallel_rank. Masking breaks the oneCCL
    # topology and deadlocks collectives during inference.
    env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        CCL_PROCESS_LAUNCHER=none \
        CCL_LOCAL_RANK="${rank}" \
        CCL_LOCAL_SIZE="${DP_SIZE}" \
        CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-drmfd}" \
        GLOO_SOCKET_IFNAME=lo \
    vllm serve "${MODEL}" \
        --host 0.0.0.0 \
        --port "${port}" \
        --served-model-name "${SERVED_MODEL_NAME}" \
        --dtype bfloat16 \
        --trust-remote-code \
        --tensor-parallel-size 1 \
        --data-parallel-size "${DP_SIZE}" \
        --data-parallel-size-local 1 \
        --data-parallel-rank "${rank}" \
        --data-parallel-address "${DP_MASTER_ADDR}" \
        --data-parallel-rpc-port "${DP_RPC_PORT}" \
        --data-parallel-backend mp \
        --distributed-executor-backend mp \
        --enable-expert-parallel \
        --all2all-backend allgather_reducescatter \
        --enforce-eager \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --gpu-memory-utilization "${GPU_MEM_UTIL}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        >"${log_file}" 2>&1 &
    pids+=("$!")
done

printf 'Started DP%sTP1EP%s as %s servers on ports %s-%s. Logs: %s\n' \
    "${DP_SIZE}" "${DP_SIZE}" "${DP_SIZE}" \
    "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))" "${LOG_DIR}"
wait "${pids[@]}"
