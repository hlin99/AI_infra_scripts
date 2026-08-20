#!/usr/bin/env bash
# Remove every vLLM XPU container this tree can start.
set -euo pipefail

RDMA_NETNS_STATE_FILE=/run/vllm-xpu-rdma-netns-mode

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

restore_nics=()
restore_ips=()
for name in "${names[@]}"; do
    nic="$(docker inspect --format '{{index .Config.Labels "ai-infra.scaleout.nic"}}' \
        "${name}" 2>/dev/null || true)"
    rank_ip="$(docker inspect --format '{{index .Config.Labels "ai-infra.scaleout.ip"}}' \
        "${name}" 2>/dev/null || true)"
    if [[ -n "${nic}" && -n "${rank_ip}" ]]; then
        restore_nics+=("${nic}")
        restore_ips+=("${rank_ip}")
    fi
    docker rm -f "${name}" >/dev/null 2>&1 || true
    rm -f "/var/run/netns/${name}"
done

for index in "${!restore_nics[@]}"; do
    nic="${restore_nics[index]}"
    for _ in {1..50}; do
        [[ -e "/sys/class/net/${nic}" ]] && break
        sleep 0.1
    done
    if [[ ! -e "/sys/class/net/${nic}" ]]; then
        echo "ERROR: ${nic} did not return to the host network namespace" >&2
        exit 1
    fi
    ip addr replace "${restore_ips[index]}" dev "${nic}"
    ip link set "${nic}" up
done

if [[ -f "${RDMA_NETNS_STATE_FILE}" ]]; then
    rdma_netns_mode="$(<"${RDMA_NETNS_STATE_FILE}")"
    case "${rdma_netns_mode}" in
        shared|exclusive) rdma system set netns "${rdma_netns_mode}" ;;
        *)
            echo "ERROR: invalid saved RDMA network namespace mode: ${rdma_netns_mode}" >&2
            exit 1
            ;;
    esac
    rm -f "${RDMA_NETNS_STATE_FILE}"
fi
echo "stopped"
