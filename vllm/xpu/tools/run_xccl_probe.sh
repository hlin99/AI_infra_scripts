#!/usr/bin/env bash
# Run xccl_probe.py across one or two hosts.
#
#   # cross-host, 4 ranks per host (world size 8)
#   NODE_RANK=0 MASTER_ADDR=192.168.100.1 ./run_xccl_probe.sh
#   NODE_RANK=1 MASTER_ADDR=192.168.100.1 ./run_xccl_probe.sh
#
#   # single-host smoke test, e.g. the group-call UT
#   NNODES=1 NPROC=2 XPU_CARDS="1 2" PROBE_GROUP_MODE=bcast ./run_xccl_probe.sh
set -euo pipefail

IMAGE="${IMAGE:-vllm-xpu:latest}"
NNODES="${NNODES:-2}"
NPROC="${NPROC:-4}"
if [[ "${NNODES}" == "1" ]]; then
    NODE_RANK="${NODE_RANK:-0}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
else
    NODE_RANK="${NODE_RANK:?Set NODE_RANK to 0 or 1}"
    MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the node-0 IP on the cross-host network}"
fi
MASTER_PORT="${MASTER_PORT:-29555}"
WORLD_SIZE="${WORLD_SIZE:-$((NNODES * NPROC))}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ens809f0np0}"
XPU_CARDS="${XPU_CARDS:-1 2 3 4}"
PROBE="${PROBE:-$(dirname "$(readlink -f "$0")")/xccl_probe.py}"
NAME="xccl-probe-node${NODE_RANK}"

test -f "${PROBE}"

devices=()
read -r -a xpu_cards <<<"${XPU_CARDS}"
for card in "${xpu_cards[@]}"; do
    devices+=(--device "/dev/dri/card${card}")
    devices+=(--device "/dev/dri/renderD$((127 + card))")
done

docker rm -f "${NAME}" >/dev/null 2>&1 || true

docker run --rm \
    --name "${NAME}" \
    --network host \
    --ipc host \
    --shm-size 16g \
    --privileged \
    --ulimit memlock=-1:-1 \
    "${devices[@]}" \
    -v "${PROBE}:/tmp/xccl_probe.py:ro" \
    -e GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
    -e CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}" \
    -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-pidfd}" \
    -e FI_PROVIDER="${FI_PROVIDER:-tcp}" \
    -e PROBE_TOKENS="${PROBE_TOKENS:-4096}" \
    -e PROBE_HIDDEN="${PROBE_HIDDEN:-2048}" \
    -e PROBE_ITERS="${PROBE_ITERS:-48}" \
    -e PROBE_FRESH_BUFFERS="${PROBE_FRESH_BUFFERS:-0}" \
    -e PROBE_BALLAST_GIB="${PROBE_BALLAST_GIB:-0}" \
    -e PROBE_GROUP_MODE="${PROBE_GROUP_MODE:-off}" \
    -e CCL_LOG_LEVEL="${CCL_LOG_LEVEL:-warn}" \
    --entrypoint /bin/bash \
    "${IMAGE}" \
    -lc "exec torchrun --nnodes ${NNODES} --nproc-per-node ${NPROC} \
        --node-rank ${NODE_RANK} \
        --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} \
        /tmp/xccl_probe.py"
