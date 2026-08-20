#!/usr/bin/env bash
# Eight containers on one host, DP8/TP1/EP8, external load balancing.
# Every container owns one DP rank and exposes one endpoint (:8000..:8007).
#
# Unlike the single-container external-LB layout, ranks here have independent
# container filesystems/process trees. Every container must still see ALL XPU
# devices: xpu_worker.py selects the correct device from the global DP rank,
# and constraining the visible device list creates a degenerate oneCCL topology.
# Containers share host PID and IPC namespaces, and use a common hostname so
# oneCCL sees the same one-node DP topology as the working 1Docker ExternalLB
# layout.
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
CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}"
CCL_LOCAL_RANK="${CCL_LOCAL_RANK:-}"
CCL_LOCAL_SIZE="${CCL_LOCAL_SIZE:-}"
CONTAINER_HOSTNAME="${CONTAINER_HOSTNAME:-vllm-xpu-8docker}"
SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
SITE_WORKER="${SITE_PACKAGES}/vllm/v1/worker/xpu_worker.py"
REPO_SRC=/workspace/vllm-src

# ---------------------------------------------------------------- in container
if [[ -f /.dockerenv ]]; then
    test -f "${MODEL}/config.json"
    : "${DP_RANK:?DP_RANK must be set}"

    : "${VLLM_WHEEL:?VLLM_WHEEL must be set}"
    echo "installing locally built vllm wheel: ${VLLM_WHEEL}"
    pip uninstall -y vllm >/dev/null
    pip install --no-deps "${VLLM_WHEEL}"

    grep -q "data_parallel_external_lb" "${SITE_WORKER}" || {
        echo "ERROR: ${SITE_WORKER} lacks the external-LB device fix." >&2
        echo "       All ranks would collapse onto xpu:0. Refusing to start." >&2
        exit 1
    }

    # Keep oneCCL's local-rank view identical to the working single-container
    # ExternalLB topology. DP_RANK also selects the XPU device through the
    # external-LB xpu_worker.py fix.
    exec env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        CCL_PROCESS_LAUNCHER=none \
        CCL_LOCAL_RANK="${CCL_LOCAL_RANK:-${DP_RANK}}" \
        CCL_LOCAL_SIZE="${CCL_LOCAL_SIZE:-${DP_SIZE}}" \
        CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}" \
        GLOO_SOCKET_IFNAME=lo \
        vllm serve "${MODEL}" \
            --host 0.0.0.0 \
            --port "${PORT}" \
            --served-model-name "${SERVED_MODEL_NAME}" \
            --dtype bfloat16 \
            --trust-remote-code \
            --tensor-parallel-size 1 \
            --data-parallel-size "${DP_SIZE}" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "${DP_RANK}" \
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
            --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
fi

# --------------------------------------------------------------------- on host
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "${SELF}")"
IMAGE="${IMAGE:-vllm-xpu:latest}"
CARDS="${CARDS:-1 2 3 4 5 6 7 8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/8docker}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
WHEEL_DIR="${LOG_DIR}/wheels"

optional_ccl_env=()
for ccl_env in CCL_ATL_TRANSPORT CCL_ATL_SHM FI_PROVIDER; do
    [[ -n "${!ccl_env:-}" ]] && optional_ccl_env+=(-e "${ccl_env}=${!ccl_env}")
done

"${SCRIPT_DIR}/../kill.sh"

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

# Pass every XPU device to every container. Do NOT set ZE_AFFINITY_MASK.
devices=()
for card in "${card_list[@]}"; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
done

mkdir -p "${LOG_DIR}"
rm -f "${LOG_DIR}"/rank*.log
rm -rf "${WHEEL_DIR}"
mkdir -p "${WHEEL_DIR}"

# Build once before launching the eight containers. Running `pip install` from
# one shared source checkout in all containers concurrently corrupts its
# build/ directory. The image's Rust frontend has two artifacts, both of which
# must be available to setup.py to prevent a cargo build.
docker run --rm \
    --name vllm-xpu-8docker-wheel-builder \
    -v "${VLLM_REPO}:${REPO_SRC}" \
    -v "${WHEEL_DIR}:/wheels" \
    -e VLLM_TARGET_DEVICE=xpu \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc "set -e
        for artifact in ${SITE_PACKAGES}/vllm/_rust_*.so ${SITE_PACKAGES}/vllm/vllm-rs; do
            [[ -f \"\${artifact}\" ]] || continue
            cp -f \"\${artifact}\" '${REPO_SRC}/vllm/'
        done
        rm -rf '${REPO_SRC}/build'
        pip wheel --no-build-isolation --no-deps --wheel-dir /wheels '${REPO_SRC}'"

shopt -s nullglob
wheels=("${WHEEL_DIR}"/*.whl)
shopt -u nullglob
if [[ "${#wheels[@]}" -ne 1 ]]; then
    echo "ERROR: expected exactly one vllm wheel in ${WHEEL_DIR}, found ${#wheels[@]}" >&2
    exit 1
fi
VLLM_WHEEL="/wheels/$(basename "${wheels[0]}")"

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    port="$((BASE_PORT + rank))"
    name="vllm-xpu-8docker-rank${rank}"
    container_hostname="${CONTAINER_HOSTNAME//\{rank\}/${rank}}"

    docker run -d \
        --name "${name}" \
        --hostname "${container_hostname}" \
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
        -v /shared/models:/shared/models:ro \
        -v "${SELF}:/tmp/start.sh:ro" \
        -v "${WHEEL_DIR}:/wheels:ro" \
        -e VLLM_TARGET_DEVICE=xpu \
        -e VLLM_USE_V2_MODEL_RUNNER=0 \
        -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
        -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}" \
        -e CCL_LOCAL_RANK="${CCL_LOCAL_RANK}" \
        -e CCL_LOCAL_SIZE="${CCL_LOCAL_SIZE}" \
        "${optional_ccl_env[@]}" \
        -e MODEL="${MODEL}" \
        -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
        -e DP_SIZE="${DP_SIZE}" \
        -e DP_RANK="${rank}" \
        -e PORT="${port}" \
        -e DP_RPC_PORT="${DP_RPC_PORT}" \
        -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
        -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
        -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
        -e GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
        -e VLLM_WHEEL="${VLLM_WHEEL}" \
        --entrypoint /bin/bash \
        "${IMAGE}" \
        -lc 'exec bash /tmp/start.sh' >/dev/null
done

# Stream every container's stdout to this terminal immediately. `docker logs`
# prefixes each line with its container name so rank output remains identifiable.
log_pids=()
for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    name="vllm-xpu-8docker-rank${rank}"
    docker logs --follow --tail 0 "${name}" 2>&1 | sed -u "s/^/[rank${rank}] /" &
    log_pids+=("$!")
done
trap 'kill "${log_pids[@]}" 2>/dev/null || true' EXIT

last_port="$((BASE_PORT + DP_SIZE - 1))"
deadline=$((SECONDS + READY_TIMEOUT_S))
while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    ready=0
    for port in $(seq "${BASE_PORT}" "${last_port}"); do
        curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 &&
            ready=$((ready + 1))
    done
    if [[ "${ready}" -eq "${DP_SIZE}" ]]; then
        printf '\nready: DP%s external LB in %s containers, ports %s-%s\nLogs: %s\n' \
            "${DP_SIZE}" "${DP_SIZE}" "${BASE_PORT}" "${last_port}" "${LOG_DIR}"
        printf 'Still following container logs; Ctrl-C stops log streaming but leaves the services running.\n'
        wait "${log_pids[@]}"
        exit 0
    fi

    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        name="vllm-xpu-8docker-rank${rank}"
        docker ps --format '{{.Names}}' | grep -qx "${name}" || {
            echo "ERROR: container ${name} died" >&2
            exit 1
        }
    done
    sleep 10
done

echo "ERROR: only ${ready}/${DP_SIZE} endpoints became ready within ${READY_TIMEOUT_S}s" >&2
exit 1
