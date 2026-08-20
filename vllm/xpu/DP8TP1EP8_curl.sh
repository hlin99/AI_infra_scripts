#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-8000}"
MAX_PORTS="${MAX_PORTS:-8}"
MODEL="${MODEL:-Qwen3-30B-A3B}"

# Discover live DP endpoints by scanning ports sequentially from BASE_PORT and
# stopping at the first one that fails its /health check (rather than
# blasting requests at a fixed port list and getting curl connection errors
# for ranks that never came up). Set PORTS explicitly to skip scanning.
if [[ -n "${PORTS:-}" ]]; then
    read -r -a port_list <<<"${PORTS}"
else
    port_list=()
    for ((i = 0; i < MAX_PORTS; i++)); do
        port="$((BASE_PORT + i))"
        if curl --noproxy "*" --fail --silent --max-time 3 \
            "http://${HOST}:${port}/health" >/dev/null 2>&1; then
            port_list+=("${port}")
        else
            echo "port ${port} not healthy, stopping scan"
            break
        fi
    done
    echo "found ${#port_list[@]} healthy DP endpoint(s): ${port_list[*]:-none}"
    if [[ "${#port_list[@]}" -eq 0 ]]; then
        echo "ERROR: no healthy DP endpoints found starting at ${HOST}:${BASE_PORT}" >&2
        exit 1
    fi
fi

output_dir="$(mktemp -d)"
trap 'rm -rf "${output_dir}"' EXIT
pids=()
ports=()

for port in "${port_list[@]}"; do
    echo "Starting request to DP instance on ${HOST}:${port}"
    curl --noproxy "*" --fail-with-body --silent --show-error \
        "http://${HOST}:${port}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d @- >"${output_dir}/${port}.out" 2>"${output_dir}/${port}.err" <<EOF &
{
  "model": "${MODEL}",
  "temperature": 0.2,
  "max_tokens": 512,
  "messages": [
    {
      "role": "system",
      "content": "You are a precise technical assistant. Answer in Chinese. State assumptions explicitly, use short sections, and do not invent measurements."
    },
    {
      "role": "user",
      "content": "我们正在验证一个 8 卡 Intel XPU 节点上的 vLLM MoE 服务。拓扑是 TP=1、DP=8、EP=8，模型为 Qwen3-30B-A3B BF16，使用 external load balancing（每个 rank 各自暴露一个 HTTP 端口）。请先解释 TP、DP 和 EP 在该拓扑中分别承担什么职责，以及为什么 EP=8 能把专家分到八张 XPU 卡上。"
    },
    {
      "role": "assistant",
      "content": "TP=1 表示单层张量计算不在多个 XPU 之间切分；DP=8 表示有八个数据并行 rank，每个 rank 独占一张 XPU 并各自监听一个端口；EP=8 表示 MoE 专家在八个 EP rank 之间分片。对于 MoE 层，每个 rank 保存一部分专家，token 会按路由结果经 all2all（allgather_reducescatter）通信送到对应专家所在的 XPU；注意力等非专家权重按 DP replica 处理。"
    },
    {
      "role": "user",
      "content": "现在请给出一个简短的排障清单：如果单个 Docker 容器内启动 DP8TP1EP8 external-LB 失败，应依次检查哪些项目？请覆盖 XPU 设备可见性（ZE_AFFINITY_MASK/card 映射）、oneCCL 初始化、模型挂载、MoE all2all backend 和每个端口的 HTTP 健康检查。"
    },
    {
      "role": "assistant",
      "content": "先确认容器起了八张不同的 /dev/dri/cardN 设备且未被其它容器占用；然后确认 xpu_worker.py 带有 external-LB 的设备分配修复，否则所有 rank 会退化到 xpu:0；查看 oneCCL 是否完成八 rank 拓扑识别（CCL_LOCAL_RANK/CCL_LOCAL_SIZE）；验证容器内模型路径和 config.json 存在；确认 all2all-backend 使用的是可用的 allgather_reducescatter；最后依次检查 8000-8007 每个端口的 /health，并发送一次生成请求确认响应正常。"
    },
    {
      "role": "user",
      "content": "基于以上上下文，用不超过 180 个中文字符总结本次验证的目标、成功判据和最重要的失败信号。"
    }
  ]
}
EOF
    pids+=("$!")
    ports+=("${port}")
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
