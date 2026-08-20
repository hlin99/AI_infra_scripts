#!/usr/bin/env bash
# Single container, DP8/TP1/EP8, vLLM's built-in DP load balancer.
# All ranks sit behind ONE endpoint (default :8000).
#
# The same file runs in both places:
#   host   -> spawns the container and mounts itself + the host vllm repo
#   inside -> pip installs the host repo over the image's vllm, then execs
#             vllm serve directly
#
# The host repo (${VLLM_REPO}) is pip-installed over the image's site-packages
# copy on every start so the container always runs your local vllm checkout
# (no cargo/rust toolchain needed: VLLM_TARGET_DEVICE=xpu skips the CMake
# C++ extension build, and the already-installed precompiled `_rust_*.so` is
# reused so setup.py treats the rust frontend as precompiled).
#
#   ./start.sh                                  # DP8 on xpu:0-7, port 8000
#   DP_SIZE=4 CARDS="1 2 3 4" ./start.sh        # DP4 on xpu:0-3
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
REPO_SRC=/workspace/vllm-src

# ---------------------------------------------------------------- in container
if [[ -f /.dockerenv ]]; then
    test -f "${MODEL}/config.json"

    if [[ -d "${REPO_SRC}" ]]; then
        echo "installing vllm from local source: ${REPO_SRC}"
        # Reuse the rust extension already installed in the image so
        # setup.py sees it as precompiled and skips building it (there is
        # no cargo toolchain in this runtime image). VLLM_TARGET_DEVICE=xpu
        # makes CMakeLists.txt return immediately with no C++ ext to build.
        for so in "${SITE_PACKAGES}"/vllm/_rust_*.so; do
            [[ -f "${so}" ]] || continue
            dest="${REPO_SRC}/vllm/$(basename "${so}")"
            [[ -f "${dest}" ]] || cp "${so}" "${dest}"
        done
        pip uninstall -y vllm >/dev/null
        pip install --no-build-isolation --no-deps "${REPO_SRC}"
    fi

    exec vllm serve "${MODEL}" \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --served-model-name "${SERVED_MODEL_NAME}" \
        --dtype bfloat16 \
        --trust-remote-code \
        --tensor-parallel-size 1 \
        --data-parallel-size "${DP_SIZE}" \
        --data-parallel-size-local "${DP_SIZE}" \
        --data-parallel-backend mp \
        --distributed-executor-backend mp \
        --enable-expert-parallel \
        --all2all-backend allgather_reducescatter \
        --enforce-eager \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --gpu-memory-utilization "${GPU_MEM_UTIL}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
fi

# --------------------------------------------------------------------- on host
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "${SELF}")"
IMAGE="${IMAGE:-vllm-xpu:latest}"
NAME="${NAME:-vllm-xpu-internal-lb}"
CARDS="${CARDS:-1 2 3 4 5 6 7 8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/internal-lb}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"

# Any other layout in this tree (external-lb, 8-container, etc.) may still be
# holding the same GPUs/ports from a previous run; kill everything first so
# stale containers don't fight this one for xpu devices or port 8000.
"${SCRIPT_DIR}/../../kill.sh"

test -f "${MODEL}/config.json"
test -d "${VLLM_REPO}/vllm" || {
    echo "ERROR: VLLM_REPO (${VLLM_REPO}) is not a vllm source checkout" >&2
    exit 1
}
docker image inspect "${IMAGE}" >/dev/null

read -r -a card_list <<<"${CARDS}"
if [[ "${#card_list[@]}" -ne "${DP_SIZE}" ]]; then
    echo "ERROR: CARDS has ${#card_list[@]} entries but DP_SIZE is ${DP_SIZE}" >&2
    exit 1
fi

devices=()
for card in "${card_list[@]}"; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
done

mkdir -p "${LOG_DIR}"

docker rm -f "${NAME}" >/dev/null 2>&1 || true

docker run -d \
    --name "${NAME}" \
    --network host \
    --ipc host \
    --shm-size 16g \
    --privileged \
    --cap-add SYS_PTRACE \
    --cap-add SYS_NICE \
    --cap-add IPC_LOCK \
    --ulimit memlock=-1:-1 \
    "${devices[@]}" \
    -v "${VLLM_REPO}:${REPO_SRC}" \
    -v /shared/models:/shared/models:ro \
    -v "${SELF}:/tmp/start.sh:ro" \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e VLLM_MOE_DP_CHUNK_SIZE=64 \
    -e GLOO_SOCKET_IFNAME=lo \
    -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}" \
    -e MODEL="${MODEL}" \
    -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
    -e DP_SIZE="${DP_SIZE}" \
    -e PORT="${PORT}" \
    -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
    -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
    -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
    -e GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc 'exec bash /tmp/start.sh' >/dev/null

# Stream container logs to the terminal right away (pip install plus
# model loading can take a few minutes) instead of waiting silently.
docker logs --follow "${NAME}" 2>&1 &
log_pid="$!"
trap 'kill "${log_pid}" 2>/dev/null || true' EXIT

deadline=$((SECONDS + READY_TIMEOUT_S))
while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    if curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        docker logs "${NAME}" >"${LOG_DIR}/startup.log" 2>&1 || true
        printf '\nready: DP%s internal LB on port %s\nLogs: %s\n' \
            "${DP_SIZE}" "${PORT}" "${LOG_DIR}"
        printf 'Still following container logs; Ctrl-C stops log streaming but leaves the service running.\n'
        wait "${log_pid}"
        exit 0
    fi
    docker ps --format '{{.Names}}' | grep -qx "${NAME}" || {
        echo "ERROR: container ${NAME} died (see ${LOG_DIR})" >&2
        exit 1
    }
    sleep 10
done
kill "${log_pid}" 2>/dev/null || true

echo "ERROR: ${NAME} did not become ready within ${READY_TIMEOUT_S}s (see ${LOG_DIR})" >&2
exit 1
