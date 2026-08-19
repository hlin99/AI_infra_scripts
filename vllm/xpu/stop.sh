#!/usr/bin/env bash
# Remove every vLLM XPU container this tree can start.
set -euo pipefail

names=(
    vllm-xpu-internal-lb
    vllm-xpu-external-lb
    vllm-xpu-http-lb
)
for rank in {0..7}; do
    names+=("vllm-xpu-8docker-rank${rank}")
done

# Layouts kept under archive/.
names+=(
    vllm-xpu-native-dp8tp1ep8
    vllm-xpu-extlb-patched
    vllm-xpu-dp8tp1ep8-single
    vllm-xpu-dp2tp4ep8-rank0
    vllm-xpu-dp2tp4ep8-rank1
    vllm-xpu-dp8tp1ep8-node0
    vllm-xpu-dp8tp1ep8-node1
)
for rank in {0..7}; do
    names+=("vllm-xpu-dp8tp1ep8-rank${rank}")
done

for name in "${names[@]}"; do
    docker rm -f "${name}" >/dev/null 2>&1 || true
done
echo "stopped"
