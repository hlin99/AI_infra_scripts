#!/usr/bin/env bash
set -euo pipefail

mapfile -t pids < <(
    xpu-smi ps |
        awk '$2 ~ /^VLLM::/ {print $1} $4 ~ /^VLLM::/ {print $2}' |
        sort -u
)

if ((${#pids[@]} == 0)); then
    echo "No vLLM XPU worker processes found."
    exit 0
fi

printf 'Stopping vLLM XPU worker PIDs: %s\n' "${pids[*]}"
kill -TERM "${pids[@]}" 2>/dev/null || true
sleep 5

remaining=()
for pid in "${pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
        remaining+=("${pid}")
    fi
done

if ((${#remaining[@]})); then
    printf 'Force stopping remaining PIDs: %s\n' "${remaining[*]}"
    kill -KILL "${remaining[@]}"
fi
