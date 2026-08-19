#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_RANK="${DP_RANK:?Set DP_RANK to 0 or 1}"
DP_ADDRESS="${DP_ADDRESS:?Set DP_ADDRESS to the rank-0 host IP}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
PORT="${PORT:-8000}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:?Set GLOO_SOCKET_IFNAME to the cross-host interface}"
XPU_CARDS="${XPU_CARDS:-1 2 3 4}"
MODEL_LAYERS="${MODEL_LAYERS:-}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
NAME="vllm-xpu-dp2tp4ep8-rank${DP_RANK}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs}"

test "${DP_RANK}" = 0 || test "${DP_RANK}" = 1
test -f "${MODEL}/config.json"
docker image inspect "${IMAGE}" >/dev/null
docker rm -f "${NAME}" >/dev/null 2>&1 || true
mkdir -p "${LOG_DIR}"

devices=()
read -r -a xpu_cards <<<"${XPU_CARDS}"
test "${#xpu_cards[@]}" -eq 4
if [[ -n "${MODEL_LAYERS}" ]]; then
    [[ "${MODEL_LAYERS}" =~ ^[1-9][0-9]*$ ]]
    hf_overrides_arg="--hf-overrides '{\"num_hidden_layers\":${MODEL_LAYERS}}'"
else
    hf_overrides_arg=""
fi
affinity_masks=()
for card in "${xpu_cards[@]}"; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
    affinity_masks+=("$((card - 1))")
done
ZE_AFFINITY_MASK="$(IFS=,; echo "${affinity_masks[*]}")"

docker run -d \
    --name "${NAME}" \
    --hostname "${NAME}" \
    --network host \
    --ipc host \
    --shm-size 16g \
    --privileged \
    --ulimit memlock=-1:-1 \
    "${devices[@]}" \
    -v /shared/models:/shared/models:ro \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e VLLM_MOE_DP_CHUNK_SIZE=64 \
    -e ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK}" \
    -e GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
    -e CCL_ATL_TRANSPORT=ofi \
    -e CCL_ZE_IPC_EXCHANGE=pidfd \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc "exec vllm serve '${MODEL}' \
        --host 0.0.0.0 \
        --port '${PORT}' \
        --served-model-name '${SERVED_MODEL_NAME}' \
        ${hf_overrides_arg} \
        --load-format '${LOAD_FORMAT}' \
        --dtype auto \
        --tensor-parallel-size 4 \
        --data-parallel-size 2 \
        --data-parallel-size-local 1 \
        --data-parallel-rank '${DP_RANK}' \
        --data-parallel-address '${DP_ADDRESS}' \
        --data-parallel-rpc-port '${DP_RPC_PORT}' \
        --data-parallel-backend mp \
        --distributed-executor-backend mp \
        --enable-expert-parallel \
        --all2all-backend allgather_reducescatter \
        --enforce-eager \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --gpu-memory-utilization '${GPU_MEMORY_UTILIZATION}' \
        --max-model-len '${MAX_MODEL_LEN}' \
        --max-num-seqs '${MAX_NUM_SEQS}' \
        --max-num-batched-tokens '${MAX_NUM_BATCHED_TOKENS}'" >/dev/null

printf 'Started DP2TP4EP8 rank %s on port %s.\n' "${DP_RANK}" "${PORT}"
docker logs --follow "${NAME}" 2>&1
