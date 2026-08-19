#!/usr/bin/env bash
set -euo pipefail

HOST="127.0.0.1"
BASE_PORT=8000
SCAN_PORTS=32
MODEL="Qwen3-30B-A3B"

output_dir="$(mktemp -d)"
trap 'rm -rf "${output_dir}"' EXIT
pids=()
ports=()

for ((rank = 0; rank < SCAN_PORTS; rank++)); do
    port=$((BASE_PORT + rank))
    if curl --noproxy "*" --fail --silent --show-error --max-time 3 \
        "http://${HOST}:${port}/health" >/dev/null 2>&1; then
        ports+=("${port}")
    elif ((${#ports[@]} > 0)); then
        break
    fi
done

if ((${#ports[@]} == 0)); then
    printf 'No healthy DP instances found in ports %s through %s.\n' \
        "${BASE_PORT}" "$((BASE_PORT + SCAN_PORTS - 1))" >&2
    exit 1
fi

printf 'Found %d healthy DP instance(s): %s\n' \
    "${#ports[@]}" "${ports[*]}"

for port in "${ports[@]}"; do
    echo "Starting request to DP instance on ${HOST}:${port}"
    curl --noproxy "*" --fail-with-body --silent --show-error \
        "http://${HOST}:${port}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d @- >"${output_dir}/${port}.out" 2>"${output_dir}/${port}.err" <<EOF &
{
  "model": "${MODEL}",
  "temperature": 0,
  "max_tokens": 256,
  "messages": [
    {
      "role": "system",
      "content": "You are a precise technical assistant. Answer in Chinese."
    },
    {
      "role": "user",
      "content": "我们正在验证 Intel XPU 上的 Qwen3-30B-A3B BF16 服务。拓扑为 DP=8、TP=1、EP=8。请用不超过 120 个中文字符说明该拓扑如何分配 MoE 专家，并列出服务成功的两个可观察判据。"
    }
  ]
}
EOF
    pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
    port="${ports[index]}"
    if ! wait "${pids[index]}"; then
        status=1
    fi
    echo "===== DP instance on ${HOST}:${port} ====="
    cat "${output_dir}/${port}.out"
    cat "${output_dir}/${port}.err" >&2
    echo
done

exit "${status}"
