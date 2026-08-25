#!/usr/bin/env bash
set -Eeuo pipefail

DP_SIZE=2
TP_SIZE=4
TOPOLOGY="dp2-tp4"

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VLLM_SOURCE_DIR="${VLLM_SOURCE_DIR:-/workspace/vllm}"
export PYTHONPATH="$VLLM_SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
MODEL_PATH="${MODEL_PATH:-/workspace/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename -- "$MODEL_PATH")}"
VLLM_BIN="${VLLM_BIN:-/opt/venv/bin/vllm}"
XPYD_BIN="${XPYD_BIN:-$ROOT_DIR/.venv/bin/xpyd}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-8100}"
PROXY_PORT="${PROXY_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
BENCH_NUM_PROMPTS="${BENCH_NUM_PROMPTS:-64}"
BENCH_INPUT_LEN="${BENCH_INPUT_LEN:-256}"
BENCH_OUTPUT_LEN="${BENCH_OUTPUT_LEN:-128}"
BENCH_MAX_CONCURRENCY="${BENCH_MAX_CONCURRENCY:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/benchmark_results}"
RUN_DIR="$RUN_ROOT/$TOPOLOGY-$(date -u +%Y%m%dT%H%M%SZ)"
PROXY_CONFIG="$RUN_DIR/xpyd.yaml"
PIDS=()

cleanup() {
  local pid
  trap - EXIT INT TERM
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

wait_for_health() {
  local name="$1"
  local url="$2"
  local pid="$3"
  local deadline=$((SECONDS + STARTUP_TIMEOUT))

  until curl --fail --silent --show-error "$url" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name exited before becoming healthy. Check $RUN_DIR." >&2
      return 1
    fi
    if ((SECONDS >= deadline)); then
      echo "Timed out waiting for $name at $url. Check $RUN_DIR." >&2
      return 1
    fi
    sleep 5
  done
}

[[ -d "$MODEL_PATH" ]] || {
  echo "Model path does not exist: $MODEL_PATH" >&2
  exit 1
}
[[ -x "$VLLM_BIN" ]] || {
  echo "vLLM executable not found: $VLLM_BIN" >&2
  exit 1
}
[[ -x "$XPYD_BIN" ]] || {
  echo "xpyd is missing. Run: uv pip install --python .venv/bin/python xpyd" >&2
  exit 1
}

mkdir -p "$RUN_DIR"

for ((rank = 0; rank < DP_SIZE; rank++)); do
  port=$((BACKEND_BASE_PORT + rank))
  log_file="$RUN_DIR/vllm-rank-$rank.log"
  echo "Starting DP rank $rank on port $port (log: $log_file)"
  "$VLLM_BIN" serve "$MODEL_PATH" \
    --host "$BACKEND_HOST" \
    --port "$port" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --dtype bfloat16 \
    --trust-remote-code \
    --tensor-parallel-size "$TP_SIZE" \
    --data-parallel-size "$DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-external-lb \
    --data-parallel-address "$BACKEND_HOST" \
    --data-parallel-rpc-port "$DP_RPC_PORT" \
    --data-parallel-backend mp \
    --distributed-executor-backend mp \
    --enable-expert-parallel \
    --all2all-backend allgather_reducescatter \
    --enforce-eager \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len 4096 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    > >(sed -u "s/^/[DP rank $rank] /" | tee -a "$log_file") 2>&1 &
  PIDS+=("$!")
done

for ((rank = 0; rank < DP_SIZE; rank++)); do
  port=$((BACKEND_BASE_PORT + rank))
  wait_for_health \
    "vLLM DP rank $rank" \
    "http://$BACKEND_HOST:$port/health" \
    "${PIDS[$rank]}"
done

{
  echo "tokenizer_path: \"$(dirname -- "$MODEL_PATH")\""
  echo "instances:"
  for ((rank = 0; rank < DP_SIZE; rank++)); do
    port=$((BACKEND_BASE_PORT + rank))
    echo "  - address: \"$BACKEND_HOST:$port\""
    echo "    role: aggregated"
    echo "    model: \"$SERVED_MODEL_NAME\""
  done
  cat <<EOF
port: $PROXY_PORT
log_level: info
scheduling: loadbalanced
startup:
  wait_timeout_seconds: $STARTUP_TIMEOUT
  probe_interval_seconds: 5
  heartbeat_interval_seconds: 30
health_check:
  enabled: true
  interval_seconds: 10
  timeout_seconds: 3
EOF
} >"$PROXY_CONFIG"

"$XPYD_BIN" proxy --config "$PROXY_CONFIG" \
  > >(sed -u "s/^/[xpyd] /" | tee -a "$RUN_DIR/xpyd.log") 2>&1 &
proxy_pid="$!"
PIDS+=("$proxy_pid")
wait_for_health \
  "xpyd proxy" \
  "http://$BACKEND_HOST:$PROXY_PORT/health" \
  "$proxy_pid"

echo "Running benchmark through xpyd at port $PROXY_PORT"
"$VLLM_BIN" bench serve \
  --backend openai \
  --base-url "http://$BACKEND_HOST:$PROXY_PORT" \
  --endpoint /v1/completions \
  --model "$SERVED_MODEL_NAME" \
  --tokenizer "$MODEL_PATH" \
  --dataset-name random \
  --num-prompts "$BENCH_NUM_PROMPTS" \
  --input-len "$BENCH_INPUT_LEN" \
  --output-len "$BENCH_OUTPUT_LEN" \
  --request-rate inf \
  --max-concurrency "$BENCH_MAX_CONCURRENCY" \
  --num-warmups 4 \
  --save-result \
  --result-dir "$RUN_DIR" \
  --result-filename benchmark.json \
  2>&1 | tee "$RUN_DIR/benchmark.log"

echo "Completed $TOPOLOGY. Results: $RUN_DIR"
