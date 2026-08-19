#!/usr/bin/env bash
set -euo pipefail

export VLLM_RINGBUFFER_WARNING_INTERVAL=600

DP_SIZE=8
MODEL="/shared/models/Qwen3-30B-A3B"
BASE_PORT=8000
MASTER_ADDR="127.0.0.1"
MASTER_PORT=29500
DP_RPC_PORT=6300
MAX_MODEL_LEN=4096
MAX_NUM_BATCHED_TOKENS=4096
MAX_NUM_SEQS=8
GPU_MEM_UTIL=0.80
MOE_DP_CHUNK_SIZE=64
NUM_GPU_BLOCKS_OVERRIDE=100
LOG_DIR="/root/vllm-logs/reference-style-dp8"

test -f "${MODEL}/config.json"
mkdir -p "${LOG_DIR}"

for port in $(seq "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))"); do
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

    ZE_AFFINITY_MASK="${rank}" \
    MASTER_ADDR="${MASTER_ADDR}" \
    MASTER_PORT="${MASTER_PORT}" \
    RANK="${rank}" \
    LOCAL_RANK="${rank}" \
    WORLD_SIZE="${DP_SIZE}" \
    VLLM_ENGINE_READY_TIMEOUT_S=1800 \
    NEOReadDebugKeys=1 \
    EnableImplicitScaling=0 \
    RenderCompressedBuffersEnabled=0 \
    VLLM_MOE_DP_CHUNK_SIZE="${MOE_DP_CHUNK_SIZE}" \
    vllm serve "${MODEL}" \
        --host 0.0.0.0 \
        --port "${port}" \
        --dtype bfloat16 \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --gpu-memory-utilization "${GPU_MEM_UTIL}" \
        --trust-remote-code \
        --tensor-parallel-size 1 \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --data-parallel-size "${DP_SIZE}" \
        --data-parallel-rank "${rank}" \
        --data-parallel-address "${MASTER_ADDR}" \
        --data-parallel-rpc-port "${DP_RPC_PORT}" \
        --enable-expert-parallel \
        --distributed-executor-backend mp \
        --enforce-eager \
        --num-gpu-blocks-override "${NUM_GPU_BLOCKS_OVERRIDE}" \
        >"${log_file}" 2>&1 &
    pids+=("$!")
done

printf 'Started reference-style DP8TP1EP8 on ports %s through %s.\n' \
    "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))"
tail -qF "${LOG_DIR}"/rank*.log &
tail_pid=$!
wait "${pids[@]}"
kill "${tail_pid}" 2>/dev/null || true
