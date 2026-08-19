#!/usr/bin/env bash
# External-LB DP with the host-repo XPUWorker fix mounted over the image.
#
# The baked image resolves data_parallel_rank_local to 0 for every external-LB
# process, so all ranks land on xpu:0. The host repo's xpu_worker.py falls back
# to the global DP rank instead, keeping every device visible so oneCCL still
# sees the full topology. That fix has never actually run inside the container,
# which is what this script exercises.
#
#   ./start.sh                      # DP4 on xpu:0-3, ports 8000-8003
#   DP_SIZE=8 CARDS="1 2 3 4 5 6 7 8" ./start.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm-xpu:latest}"
MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-4}"
CARDS="${CARDS:-1 2 3 4}"
BASE_PORT="${BASE_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
NAME="${NAME:-vllm-xpu-extlb-patched}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/extlb}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
INNER="${INNER:-${SCRIPT_DIR}/../1Docker_8GPU_DP8TP1EP8/start_external_lb_inside_docker.sh}"

PATCH="${VLLM_REPO}/vllm/v1/worker/xpu_worker.py"
SITE=/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/xpu_worker.py

test -f "${MODEL}/config.json"
test -f "${PATCH}"
test -f "${INNER}"
grep -q "data_parallel_external_lb" "${PATCH}" || {
    echo "ERROR: ${PATCH} lacks the external-LB device fix" >&2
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

docker rm -f "${NAME}" >/dev/null 2>&1 || true
mkdir -p "${LOG_DIR}"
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
    -v /shared/models:/shared/models:ro \
    -v "${PATCH}:${SITE}:ro" \
    -v "${INNER}:/tmp/start_external_lb.sh:ro" \
    -v "${LOG_DIR}:${LOG_DIR}" \
    -e VLLM_TARGET_DEVICE=xpu \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
    -e GLOO_SOCKET_IFNAME=lo \
    -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}" \
    -e DP_SIZE="${DP_SIZE}" \
    -e MODEL="${MODEL}" \
    -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
    -e BASE_PORT="${BASE_PORT}" \
    -e DP_RPC_PORT="${DP_RPC_PORT}" \
    -e LOG_DIR="${LOG_DIR}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc 'exec bash /tmp/start_external_lb.sh' >/dev/null

printf 'Started external-LB DP%s on xpu:0-%s, ports %s-%s\nLogs: %s\n' \
    "${DP_SIZE}" "$((DP_SIZE - 1))" \
    "${BASE_PORT}" "$((BASE_PORT + DP_SIZE - 1))" "${LOG_DIR}"
