#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORTS="${PORTS:-8000 8001 8002 8003}"
MODEL="${MODEL:-/models/Qwen3-30B-A3B}"

output_dir="$(mktemp -d)"
trap 'rm -rf "${output_dir}"' EXIT
pids=()
ports=()

for port in ${PORTS}; do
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
      "content": "我们正在验证一个 4 卡 NVIDIA L20 节点上的 vLLM MoE 服务。拓扑是 TP=1、DP=4、EP=4，模型为 Qwen3-30B-A3B BF16。请先解释 TP、DP 和 EP 在该拓扑中分别承担什么职责，以及为什么 EP=4 能把专家分到四张卡上。"
    },
    {
      "role": "assistant",
      "content": "TP=1 表示单层张量计算不在多个 GPU 之间切分；DP=4 表示有四个数据并行 rank；EP=4 表示 MoE 专家在四个 EP rank 之间分片。对于 MoE 层，每个 rank 保存一部分专家，token 会按路由结果经 all-to-all 通信送到对应专家所在的 GPU；注意力等非专家权重按 DP replica 处理。"
    },
    {
      "role": "user",
      "content": "现在请给出一个简短的排障清单：如果四个单 GPU Docker 容器启动 DP4TP1EP4 失败，应依次检查哪些项目？请覆盖 GPU 可见性、NCCL、模型挂载、MoE all-to-all backend 和 HTTP 健康检查。"
    },
    {
      "role": "assistant",
      "content": "先确认每个容器只可见一张不同的 GPU；然后确认四个 rank 使用一致的 data-parallel 地址和端口，并查看 NCCL 是否完成四 rank 初始化；验证容器内模型路径和 config.json 存在；确认所选 all-to-all backend 的扩展已安装或使用可用的 fallback；最后检查每个独立 HTTP 端口的 /health，并发送一次生成请求。"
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
