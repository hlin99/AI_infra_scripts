#!/usr/bin/env bash
set -euo pipefail

mapfile -t pids < <(
    nvidia-smi --query-compute-apps=pid,process_name \
        --format=csv,noheader,nounits |
        awk -F ',' '$2 ~ /VLLM::/ {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
            print $1
        }' |
        sort -u
)

if ((${#pids[@]} == 0)); then
    echo "No VLLM GPU processes found."
    exit 0
fi

accessible_pids=()
for pid in "${pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
        accessible_pids+=("${pid}")
    fi
done

if ((${#accessible_pids[@]} == 0)); then
    echo "No VLLM GPU processes are accessible from this PID namespace."
    exit 0
fi

printf 'Stopping VLLM GPU processes: %s\n' "${accessible_pids[*]}"
kill -TERM "${accessible_pids[@]}"

for _ in {1..10}; do
    remaining=()
    for pid in "${accessible_pids[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            remaining+=("${pid}")
        fi
    done
    if ((${#remaining[@]} == 0)); then
        echo "VLLM GPU processes stopped."
        exit 0
    fi
    sleep 1
done

printf 'Force stopping VLLM GPU processes: %s\n' "${remaining[*]}"
kill -KILL "${remaining[@]}"
