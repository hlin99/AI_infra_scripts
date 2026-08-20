#!/usr/bin/env bash
# Single container, DP8/TP1/EP8, external load balancing.
# Every rank owns one XPU and serves its OWN endpoint (:8000..:8007).
#
# The same file runs in both places:
#   host   -> spawns the container, mounts itself and the host vllm repo
#   inside -> pip installs the host repo over the image's vllm, then
#             launches one vllm serve per rank
#
# REQUIRES the external-LB device-assignment fix in xpu_worker.py. Without it
# data_parallel_rank_local is pinned to 0 for every process, so all ranks land
# on xpu:0 and the driver dies. The host repo (${VLLM_REPO}) carries the fix;
# it is pip-installed over the image's site-packages copy inside the
# container on every start (no cargo/rust toolchain is needed for this since
# VLLM_TARGET_DEVICE=xpu skips the CMake C++ extension build entirely, and we
# reuse the already-installed precompiled `_rust_*.so` so setup.py does not
# try to rebuild the rust frontend from source).
# Never narrow ZE_AFFINITY_MASK here: oneCCL then sees a single device and
# builds a degenerate topology.
#
#   ./start.sh                                  # DP8 on xpu:0-7, ports 8000-8007
#   DP_SIZE=4 CARDS="1 2 3 4" ./start.sh        # DP4 on xpu:0-3, ports 8000-8003
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-8}"
BASE_PORT="${BASE_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
SITE_WORKER="${SITE_PACKAGES}/vllm/v1/worker/xpu_worker.py"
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

    grep -q "data_parallel_external_lb" "${SITE_WORKER}" || {
        echo "ERROR: ${SITE_WORKER} lacks the external-LB device fix." >&2
        echo "       All ranks would collapse onto xpu:0. Refusing to start." >&2
        exit 1
    }

    LOG_DIR="${LOG_DIR:-/root/vllm-logs/external-lb}"
    mkdir -p "${LOG_DIR}"

    pids=()
    tail_pid=""
    trap 'kill "${pids[@]}" "${tail_pid}" 2>/dev/null || true' INT TERM

    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        port="$((BASE_PORT + rank))"
        env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
            VLLM_XPU_ENABLE_XPU_GRAPH=0 \
            CCL_PROCESS_LAUNCHER=none \
            CCL_LOCAL_RANK="${rank}" \
            CCL_LOCAL_SIZE="${DP_SIZE}" \
            GLOO_SOCKET_IFNAME=lo \
        vllm serve "${MODEL}" \
            --host 0.0.0.0 \
            --port "${port}" \
            --served-model-name "${SERVED_MODEL_NAME}" \
            --dtype bfloat16 \
            --trust-remote-code \
            --tensor-parallel-size 1 \
            --data-parallel-size "${DP_SIZE}" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "${rank}" \
            --data-parallel-address 127.0.0.1 \
            --data-parallel-rpc-port "${DP_RPC_PORT}" \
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
            --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
            >"${LOG_DIR}/rank${rank}_port${port}.log" 2>&1 &
        pids+=("$!")
    done

    # Mirror all per-rank log files onto container stdout so `docker logs
    # --follow` on the host shows live output (each line is prefixed with
    # its source file by `tail -F` when given multiple files).
    tail -n +1 -F "${LOG_DIR}"/rank*.log &
    tail_pid="$!"

    status=0
    for pid in "${pids[@]}"; do
        wait "${pid}" || status=1
    done
    kill "${tail_pid}" 2>/dev/null || true
    exit "${status}"
fi

# --------------------------------------------------------------------- on host
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "${SELF}")"
IMAGE="${IMAGE:-vllm-xpu:latest}"
NAME="${NAME:-vllm-xpu-external-lb}"
CARDS="${CARDS:-1 2 3 4 5 6 7 8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/external-lb}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"

# Any other layout in this tree (internal-lb, 8-container, etc.) may still be
# holding the same GPUs/ports from a previous run; kill everything first so
# stale containers don't fight this one for xpu devices or 8000-8007.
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

last_port="$((BASE_PORT + DP_SIZE - 1))"
all_ready() {
    for port in $(seq "${BASE_PORT}" "${last_port}"); do
        curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 || return 1
    done
}

mkdir -p "${LOG_DIR}"

docker rm -f "${NAME}" >/dev/null 2>&1 || true
rm -f "${LOG_DIR}"/rank*.log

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
    -v "${LOG_DIR}:${LOG_DIR}" \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e GLOO_SOCKET_IFNAME=lo \
    -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}" \
    -e MODEL="${MODEL}" \
    -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
    -e DP_SIZE="${DP_SIZE}" \
    -e BASE_PORT="${BASE_PORT}" \
    -e DP_RPC_PORT="${DP_RPC_PORT}" \
    -e LOG_DIR="${LOG_DIR}" \
    -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
    -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
    -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
    -e GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc 'exec bash /tmp/start.sh' >/dev/null

# Stream container logs to the terminal right away (the pip install plus
# model loading can take a few minutes) instead of waiting silently.
docker logs --follow "${NAME}" 2>&1 &
log_pid="$!"
trap 'kill "${log_pid}" 2>/dev/null || true' EXIT

deadline=$((SECONDS + READY_TIMEOUT_S))
while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    if all_ready; then
        printf '\nready: DP%s external LB, %s endpoints on ports %s-%s\nLogs: %s\n' \
            "${DP_SIZE}" "${DP_SIZE}" "${BASE_PORT}" "${last_port}" "${LOG_DIR}"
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
