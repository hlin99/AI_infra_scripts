#!/usr/bin/env bash
# Single container, DP8/TP1/EP8, vLLM's built-in DP load balancer.
# All ranks sit behind ONE endpoint (default :8000).
#
# The same file runs in both places:
#   host   -> spawns the container and mounts itself into it
#   inside -> execs vllm serve directly
#
#   ./start.sh                                  # DP8 on xpu:0-7, port 8000
#   DP_SIZE=4 CARDS="1 2 3 4" ./start.sh        # DP4 on xpu:0-3
#   ATTEMPTS=1 ./start.sh                       # no retry on silent hang
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"

# ---------------------------------------------------------------- in container
if [[ -f /.dockerenv ]]; then
    test -f "${MODEL}/config.json"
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
IMAGE="${IMAGE:-vllm-xpu:latest}"
NAME="${NAME:-vllm-xpu-internal-lb}"
CARDS="${CARDS:-1 2 3 4 5 6 7 8}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/internal-lb}"
ATTEMPTS="${ATTEMPTS:-3}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"

test -f "${MODEL}/config.json"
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

# Engine bring-up fails stochastically on XPU: either a driver crash during
# profile_run or a silent hang right after "Using AgRs manager". Retrying is
# the only known workaround, so do it here instead of asking the operator.
for attempt in $(seq 1 "${ATTEMPTS}"); do
    printf 'attempt %s/%s\n' "${attempt}" "${ATTEMPTS}"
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

    deadline=$((SECONDS + READY_TIMEOUT_S))
    while [[ "${SECONDS}" -lt "${deadline}" ]]; do
        if curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            docker logs "${NAME}" >"${LOG_DIR}/startup.log" 2>&1 || true
            printf 'ready: DP%s internal LB on port %s (logs: docker logs -f %s)\n' \
                "${DP_SIZE}" "${PORT}" "${NAME}"
            exit 0
        fi
        docker ps --format '{{.Names}}' | grep -qx "${NAME}" || {
            echo "container died, retrying"
            break
        }
        sleep 10
    done
    docker logs "${NAME}" >"${LOG_DIR}/failed_attempt${attempt}.log" 2>&1 || true
done

echo "failed to bring up ${NAME} after ${ATTEMPTS} attempts (see ${LOG_DIR})" >&2
exit 1
