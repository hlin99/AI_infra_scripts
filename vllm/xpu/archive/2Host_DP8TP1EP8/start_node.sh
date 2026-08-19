#!/usr/bin/env bash
# Launch DP8/TP1/EP8 across two hosts using vLLM internal data parallelism.
# Each host owns 4 DP ranks. Node 0 runs the single OpenAI endpoint, node 1 is
# headless and only contributes engines.
#
#   # node 0 (rank 0-3, serves HTTP)
#   NODE_RANK=0 DP_ADDRESS=192.168.100.1 ./start_node.sh
#   # node 1 (rank 4-7, headless)
#   NODE_RANK=1 DP_ADDRESS=192.168.100.1 ./start_node.sh
set -euo pipefail

IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK to 0 or 1}"
DP_ADDRESS="${DP_ADDRESS:?Set DP_ADDRESS to the node-0 IP on the cross-host network}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
DP_SIZE="${DP_SIZE:-8}"
DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-4}"
PORT="${PORT:-8000}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ens809f0np0}"
XPU_CARDS="${XPU_CARDS:-1 2 3 4}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# Set to 1 to mount patches/xpu_communicator.py over the installed one and
# drain the XPU queue around every MoE all2all dispatch/combine.
ALL2ALL_SYNC="${VLLM_XPU_ALL2ALL_SYNC:-0}"
PATCH_DIR="${PATCH_DIR:-$(dirname "$(readlink -f "$0")")/patches}"
NAME="vllm-xpu-dp8tp1ep8-node${NODE_RANK}"

test "${NODE_RANK}" = 0 || test "${NODE_RANK}" = 1
test -f "${MODEL}/config.json"
docker image inspect "${IMAGE}" >/dev/null
ip -o -4 addr show "${GLOO_SOCKET_IFNAME}" >/dev/null

DP_START_RANK="$((NODE_RANK * DP_SIZE_LOCAL))"

# Only the head node exposes an API server; node 1 contributes engines only.
# The head node must not pass --data-parallel-start-rank: on a non-headless node
# that flag switches vLLM into hybrid LB instead of internal LB.
if [[ "${NODE_RANK}" = 0 ]]; then
    node_args=""
else
    node_args="--headless --data-parallel-start-rank ${DP_START_RANK}"
fi

patch_mounts=()
if [[ "${ALL2ALL_SYNC}" = 1 ]]; then
    patch_file="${PATCH_DIR}/xpu_communicator.py"
    test -f "${patch_file}"
    patch_mounts+=(-v "${patch_file}:/opt/venv/lib/python3.12/site-packages/vllm/distributed/device_communicators/xpu_communicator.py:ro")
fi

devices=()
read -r -a xpu_cards <<<"${XPU_CARDS}"
test "${#xpu_cards[@]}" -eq "${DP_SIZE_LOCAL}"
for card in "${xpu_cards[@]}"; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
done

docker rm -f "${NAME}" >/dev/null 2>&1 || true

# No ZE_AFFINITY_MASK: the container is already limited to its own cards, and
# narrowing the mask further makes oneCCL build a degenerate topology that
# deadlocks collectives during inference.
docker run -d \
    --name "${NAME}" \
    --hostname "${NAME}" \
    --network host \
    --ipc host \
    --shm-size 16g \
    --privileged \
    --ulimit memlock=-1:-1 \
    "${devices[@]}" \
    "${patch_mounts[@]}" \
    -v /shared/models:/shared/models:ro \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e VLLM_MOE_DP_CHUNK_SIZE=64 \
    -e VLLM_XPU_ALL2ALL_SYNC="${ALL2ALL_SYNC}" \
    -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}" \
    -e GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
    -e CCL_ATL_TRANSPORT=ofi \
    -e CCL_ZE_IPC_EXCHANGE=pidfd \
    -e CCL_ZE_DEPS_SYNC="${CCL_ZE_DEPS_SYNC:-0}" \
    -e FI_PROVIDER="${FI_PROVIDER:-tcp}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc "exec vllm serve '${MODEL}' \
        ${node_args} \
        --host 0.0.0.0 \
        --port '${PORT}' \
        --served-model-name '${SERVED_MODEL_NAME}' \
        --load-format '${LOAD_FORMAT}' \
        --dtype bfloat16 \
        --trust-remote-code \
        --tensor-parallel-size 1 \
        --data-parallel-size '${DP_SIZE}' \
        --data-parallel-size-local '${DP_SIZE_LOCAL}' \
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
        --max-num-batched-tokens '${MAX_NUM_BATCHED_TOKENS}' \
        ${EXTRA_ARGS}" >/dev/null

printf 'Started DP%s node %s (ranks %s-%s). Logs: docker logs -f %s\n' \
    "${DP_SIZE}" "${NODE_RANK}" \
    "${DP_START_RANK}" "$((DP_START_RANK + DP_SIZE_LOCAL - 1))" "${NAME}"
