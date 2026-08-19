#!/usr/bin/env bash
# Eight containers on ONE host, DP8/TP1/EP8, one endpoint per container.
#
# STATUS: NOT WORKING YET. Kept as the reproducer for the remaining gap.
#
# What changed since the last failed run: the original version gave each
# container a single /dev/dri card plus ZE_AFFINITY_MASK=0. That is the
# degenerate-topology trap -- oneCCL then reports
#   comm_dev_uuids size 8, node_dev_uuids size 1
# and EP collectives never complete. This version instead exposes all eight
# cards to every container and lets the XPUWorker fix pick the card from the
# global DP rank, which is exactly what made 1Docker_ExternalLB work.
#
# Why it may still fail: the ranks now live in separate PID/IPC namespaces, so
# the oneCCL handle exchange (CCL_ZE_IPC_EXCHANGE) has to cross container
# boundaries. pidfd needs to see the peer PIDs, drmfd needs the peer fds.
# --ipc host and --pid host are set to give it the best chance.
#
# Use 1Docker_ExternalLB instead unless you specifically need process isolation.
#
#   FORCE=1 ./start.sh
set -euo pipefail

FORCE="${FORCE:-0}"
if [[ "${FORCE}" != "1" ]]; then
    echo "This layout is known-broken. Use 1Docker_ExternalLB/start.sh." >&2
    echo "Set FORCE=1 to run it anyway." >&2
    exit 1
fi

IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-8}"
BASE_PORT="${BASE_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
CARDS="${CARDS:-1 2 3 4 5 6 7 8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/8docker}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
SITE_WORKER=/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/xpu_worker.py
PATCH="${VLLM_REPO}/vllm/v1/worker/xpu_worker.py"

test -f "${MODEL}/config.json"
docker image inspect "${IMAGE}" >/dev/null

patch_mount=()
if ! docker run --rm --entrypoint /bin/bash "${IMAGE}" \
    -lc "grep -q data_parallel_external_lb ${SITE_WORKER}" >/dev/null 2>&1; then
    grep -q "data_parallel_external_lb" "${PATCH}" || {
        echo "ERROR: neither the image nor ${PATCH} has the external-LB fix" >&2
        exit 1
    }
    patch_mount=(-v "${PATCH}:${SITE_WORKER}:ro")
fi

# Every container sees every card. Do NOT set ZE_AFFINITY_MASK.
devices=()
for card in ${CARDS}; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
done

mkdir -p "${LOG_DIR}"
for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    docker rm -f "vllm-xpu-8docker-rank${rank}" >/dev/null 2>&1 || true
done

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    port="$((BASE_PORT + rank))"
    name="vllm-xpu-8docker-rank${rank}"
    docker run -d \
        --name "${name}" \
        --hostname "${name}" \
        --network host \
        --ipc host \
        --pid host \
        --shm-size 16g \
        --privileged \
        --cap-add SYS_PTRACE \
        --cap-add SYS_NICE \
        --cap-add IPC_LOCK \
        --ulimit memlock=-1:-1 \
        "${devices[@]}" \
        "${patch_mount[@]}" \
        -v /shared/models:/shared/models:ro \
        -e VLLM_TARGET_DEVICE=xpu \
        -e VLLM_USE_V2_MODEL_RUNNER=0 \
        -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
        -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        -e GLOO_SOCKET_IFNAME=lo \
        -e CCL_PROCESS_LAUNCHER=none \
        -e CCL_LOCAL_RANK="${rank}" \
        -e CCL_LOCAL_SIZE="${DP_SIZE}" \
        -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}" \
        --entrypoint /bin/bash \
        "${IMAGE}" \
        -lc "exec vllm serve '${MODEL}' \
            --host 0.0.0.0 \
            --port ${port} \
            --served-model-name '${SERVED_MODEL_NAME}' \
            --dtype bfloat16 \
            --trust-remote-code \
            --tensor-parallel-size 1 \
            --data-parallel-size ${DP_SIZE} \
            --data-parallel-size-local 1 \
            --data-parallel-rank ${rank} \
            --data-parallel-address 127.0.0.1 \
            --data-parallel-rpc-port ${DP_RPC_PORT} \
            --data-parallel-backend mp \
            --distributed-executor-backend mp \
            --enable-expert-parallel \
            --all2all-backend allgather_reducescatter \
            --enforce-eager \
            --no-enable-prefix-caching \
            --no-enable-chunked-prefill \
            --gpu-memory-utilization 0.75 \
            --max-model-len 4096 \
            --max-num-seqs 8 \
            --max-num-batched-tokens 4096" >/dev/null
done

printf 'started %s containers on ports %s-%s\n' \
    "${DP_SIZE}" "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))"

deadline=$((SECONDS + READY_TIMEOUT_S))
while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    ready=0
    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        curl -sf --noproxy '*' -m 5 \
            "http://127.0.0.1:$((BASE_PORT + rank))/health" >/dev/null 2>&1 \
            && ready=$((ready + 1))
    done
    printf 'ready %s/%s\n' "${ready}" "${DP_SIZE}"
    [[ "${ready}" -eq "${DP_SIZE}" ]] && exit 0
    sleep 15
done

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    docker logs "vllm-xpu-8docker-rank${rank}" \
        >"${LOG_DIR}/rank${rank}.log" 2>&1 || true
done
echo "did not converge; logs in ${LOG_DIR}" >&2
exit 1
