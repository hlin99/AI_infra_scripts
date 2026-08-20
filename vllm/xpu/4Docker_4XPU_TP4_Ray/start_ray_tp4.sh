#!/usr/bin/env bash
# N isolated containers, one XPU each, TP over Ray.
#
# Diagnostic layout: every container looks like a separate host (own PID, IPC
# and network namespaces, own hostname, one CX7 port, exactly one XPU), so the
# TP group has to cross the fabric. Tensor parallelism only issues symmetric,
# fixed-size all-reduces, which makes it a much simpler probe of the scale-out
# transport than the DP/EP layout in 8Docker_8XPU_DP8TP1EP8/start_scale_out.sh.
#
# Default layout (NODES=4):
#   node0: card1, ens809f0np0   (192.168.100.6) - ray head + API server
#   node1: card3, ens808f0np0   (192.168.100.5) - ray worker
#   node2: card5, enP1s910f0np0 (192.168.100.7) - ray worker
#   node3: card7, enP1s911f0np0 (192.168.100.8) - ray worker
#
# Status: TP4 and TP4+EP4 both serve correctly over the fabric (~52 MB per
# rank per request on the CX7 ports). Startup and inference are still
# intermittently killed by an xe driver bug, see the notes below.
#
# Things this layout depends on, all learned the hard way:
#
#   * seccomp and apparmor must be unconfined. Under docker's default profiles
#     the xe driver intermittently fails a VM bind with -EBUSY ("VM worker
#     error: -16" in dmesg), surfacing as a bogus
#     UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY / _OUT_OF_RESOURCES while the card
#     still has 10+ GiB free, or as an "Enqueue process failed" on the first
#     real request.
#   * one card per container. CARDS_PER_NODE=2 reproduces the same VM bind
#     failure on nearly every run, so keep it at 1.
#   * async scheduling off. Its output copy runs on a second XPU stream and
#     fails with "Enqueue process failed" on wait_stream.
#
# Even so, roughly half the runs still hit the same "VM worker error: -16"
# (-EBUSY) on a random card, on any host-to-device copy (weight load, block
# table upload, sampler). It reports itself as UR_RESULT_ERROR_OUT_OF_DEVICE_-
# MEMORY / _OUT_OF_RESOURCES while the card has 10+ GiB free, so always check
# `dmesg -T | tail` before believing an out-of-memory message. PRIVILEGED=1
# (which pins the card via ZE_AFFINITY_MASK instead of --device) makes it
# rarer but does not eliminate it. This is a driver problem, not a fabric or
# oneCCL problem: xccl, the CX7 ports and the TP/EP collectives all work.
#
# Container names match ../kill.sh so the usual cleanup path works.
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
NODES="${NODES:-4}"
# One XPU per container by default, so the TP group spans exactly NODES
# containers and every collective has to cross the fabric.
CARDS_PER_NODE="${CARDS_PER_NODE:-1}"
TP_SIZE="${TP_SIZE:-$((NODES * CARDS_PER_NODE))}"
# Expert parallelism rides on the TP group (EP size == TP size). Off by default
# so the layout stays the simplest possible probe of the fabric.
ENABLE_EP="${ENABLE_EP:-0}"
ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-allgather_reducescatter}"
PORT="${PORT:-8000}"
RAY_PORT="${RAY_PORT:-6379}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
SAFETENSORS_LOAD_STRATEGY="${SAFETENSORS_LOAD_STRATEGY:-prefetch}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"
CCL_ATL_SHM="${CCL_ATL_SHM:-0}"
CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-sockets}"
# 0 keeps oneCCL off the level-zero device path; nothing can be exchanged via
# ZE IPC between containers anyway, and the xe driver dislikes the attempt.
CCL_ZE_ENABLE="${CCL_ZE_ENABLE:-1}"
FI_PROVIDER="${FI_PROVIDER:-tcp}"
FI_PROVIDER_PATH="${FI_PROVIDER_PATH:-/opt/venv/lib}"
SYCL_QUEUE_THREAD_POOL_SIZE="${SYCL_QUEUE_THREAD_POOL_SIZE:-16}"
PATCHED_CCL_LIB="${PATCHED_CCL_LIB:-/root/hlin76/vllm-xpu-patches/oneccl-2022.0.0-image-idempotent/libccl.so.1}"
IMAGE="${IMAGE:-vllm-xpu:latest}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/ray-tp}"
WHEEL_DIR="${WHEEL_DIR:-/root/hlin76/vllm-xpu-logs/8docker/wheels}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
REPO_SRC=/workspace/vllm-src

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
ALL_CARDS=(1 3 5 7)
ALL_NICS=(ens809f0np0 ens808f0np0 enP1s910f0np0 enP1s911f0np0)
ALL_IPS=(192.168.100.6/24 192.168.100.5/24 192.168.100.7/24 192.168.100.8/24)

NODE_CARDS=()
NODE_NAMES=()
for node in $(seq 0 $((NODES - 1))); do
    NODE_CARDS+=("${ALL_CARDS[*]:node * CARDS_PER_NODE:CARDS_PER_NODE}")
    NODE_NAMES+=("vllm-xpu-8docker-rank${node}")
done
NODE_NICS=("${ALL_NICS[@]:0:NODES}")
NODE_IPS=("${ALL_IPS[@]:0:NODES}")
HEAD_IP="${NODE_IPS[0]%/*}"

"${SCRIPT_DIR}/../kill.sh"

test -f "${MODEL}/config.json"
test -f "${PATCHED_CCL_LIB}"
docker image inspect "${IMAGE}" >/dev/null
mkdir -p "${LOG_DIR}" "${WHEEL_DIR}"

shopt -s nullglob
wheels=("${WHEEL_DIR}"/*.whl)
shopt -u nullglob
if [[ "${#wheels[@]}" -ne 1 ]]; then
    test -d "${VLLM_REPO}/vllm"
    rm -rf "${WHEEL_DIR}"
    mkdir -p "${WHEEL_DIR}"
    docker run --rm --name vllm-xpu-wheel-builder \
        -v "${VLLM_REPO}:${REPO_SRC}" -v "${WHEEL_DIR}:/wheels" \
        -e VLLM_TARGET_DEVICE=xpu --entrypoint /bin/bash "${IMAGE}" \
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
fi
VLLM_WHEEL="/wheels/$(basename "${wheels[0]}")"
echo "using wheel ${VLLM_WHEEL}"

cleanup_failed_launch() {
    status=$?
    [[ "${status}" -eq 0 ]] && status=1
    trap - ERR
    "${SCRIPT_DIR}/../kill.sh" >/dev/null
    exit "${status}"
}
trap cleanup_failed_launch ERR

for node in "${!NODE_NAMES[@]}"; do
    name="${NODE_NAMES[node]}"
    nic="${NODE_NICS[node]}"
    node_ip="${NODE_IPS[node]}"
    devices=()
    for card in ${NODE_CARDS[node]}; do
        devices+=(--device "/dev/dri/card${card}")
        devices+=(--device "/dev/dri/renderD$((127 + card))")
    done

    priv_args=()
    if [[ "${PRIVILEGED:-0}" != 0 ]]; then
        # --privileged exposes every /dev/dri node, so pin the container to its
        # own card with ZE_AFFINITY_MASK (level-zero index == card number - 1).
        priv_args=(--privileged -e ZE_AFFINITY_MASK="$((${NODE_CARDS[node]%% *} - 1))")
    fi

    docker run -d --name "${name}" \
        --hostname "vllm-xpu-raynode${node}" \
        --network none --ipc private \
        --label "ai-infra.scaleout.nic=${nic}" \
        --label "ai-infra.scaleout.ip=${node_ip}" \
        --shm-size 32g \
        --cap-add SYS_PTRACE --cap-add SYS_NICE --cap-add IPC_LOCK \
        --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
        --ulimit memlock=-1:-1 \
        "${devices[@]}" "${priv_args[@]}" \
        -v /shared/models:/shared/models:ro \
        -v "${WHEEL_DIR}:/wheels:ro" \
        -v "${PATCHED_CCL_LIB}:/opt/venv/lib/libccl.so.1:ro" \
        -e VLLM_TARGET_DEVICE=xpu \
        -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        -e VLLM_HOST_IP="${node_ip%/*}" \
        -e CCL_PROCESS_LAUNCHER=none \
        -e CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT}" \
        -e CCL_ATL_SHM="${CCL_ATL_SHM}" \
        -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}" \
        -e CCL_ZE_ENABLE="${CCL_ZE_ENABLE}" \
        -e FI_PROVIDER="${FI_PROVIDER}" \
        -e FI_PROVIDER_PATH="${FI_PROVIDER_PATH}" \
        -e FI_TCP_IFACE=cx7 -e FI_VERBS_IFACE=cx7 -e GLOO_SOCKET_IFNAME=cx7 \
        -e SYCL_QUEUE_THREAD_POOL_SIZE="${SYCL_QUEUE_THREAD_POOL_SIZE}" \
        --entrypoint /bin/bash "${IMAGE}" \
        -lc 'while [[ ! -e /sys/class/net/cx7 ]]; do sleep 0.1; done; sleep infinity' >/dev/null

    pid="$(docker inspect --format '{{.State.Pid}}' "${name}")"
    mkdir -p /var/run/netns
    ln -sfn "/proc/${pid}/ns/net" "/var/run/netns/${name}"
    macvlan="raymv${node}"
    ip addr flush dev "${nic}"
    for attempt in {1..300}; do
        ip link add "${macvlan}" link "${nic}" type macvlan mode passthru 2>/dev/null && break
        if [[ "${attempt}" -eq 300 ]]; then
            echo "ERROR: ${nic} still holds a macvlan from a previous run" >&2
            cleanup_failed_launch
        fi
        sleep 0.5
    done
    ip link set "${macvlan}" netns "${name}"
    ip -n "${name}" link set "${macvlan}" name cx7
    ip -n "${name}" addr add "${node_ip}" dev cx7
    ip -n "${name}" link set cx7 up
done
trap - ERR

for node in "${!NODE_NAMES[@]}"; do
    name="${NODE_NAMES[node]}"
    echo "=== ${name}: installing wheel and checking bindings"
    docker exec "${name}" bash -lc "
        pip uninstall -y vllm >/dev/null 2>&1
        pip install --no-deps -q '${VLLM_WHEEL}'"
    docker cp "${SCRIPT_DIR}/patch_worker_logging.py" "${name}:/tmp/patch_worker_logging.py" >/dev/null
    docker exec "${name}" python3 /tmp/patch_worker_logging.py
    docker exec "${name}" bash -lc "
        python3 -c \"
import os, socket, torch
print('  hostname:', socket.gethostname())
print('  dri nodes:', sorted(os.listdir('/dev/dri')))
print('  visible xpus:', torch.xpu.device_count())
for i in range(torch.xpu.device_count()):
    print('   xpu:%d uuid=%s' % (i, torch.xpu.get_device_properties(i).uuid))
print('  VLLM_HOST_IP:', os.environ['VLLM_HOST_IP'])
\""
done

echo "=== starting ray head on ${HEAD_IP}"
docker exec "${NODE_NAMES[0]}" bash -lc \
    "cd / && ray start --head --node-ip-address ${HEAD_IP} --port ${RAY_PORT} \
        --num-gpus ${CARDS_PER_NODE} --disable-usage-stats" >/dev/null
for node in "${!NODE_NAMES[@]}"; do
    [[ "${node}" -eq 0 ]] && continue
    echo "=== joining ray worker ${NODE_IPS[node]%/*}"
    docker exec "${NODE_NAMES[node]}" bash -lc \
        "cd / && ray start --address ${HEAD_IP}:${RAY_PORT} \
            --node-ip-address ${NODE_IPS[node]%/*} --num-gpus ${CARDS_PER_NODE} \
            --disable-usage-stats" >/dev/null
done
docker exec "${NODE_NAMES[0]}" bash -lc "ray status" | head -30

echo "=== launching vllm serve (TP${TP_SIZE}, ray executor, EP=${ENABLE_EP})"
# The async-scheduling output copy runs on a second XPU stream; that path trips
# the xe driver here ("Enqueue process failed" on wait_stream), so keep it off.
async_sched_arg="--no-async-scheduling"
if [[ "${ASYNC_SCHEDULING:-0}" != 0 ]]; then
    async_sched_arg="--async-scheduling"
fi
ep_args=""
if [[ "${ENABLE_EP}" != 0 ]]; then
    ep_args="--enable-expert-parallel --all2all-backend ${ALL2ALL_BACKEND}"
fi
docker exec -d "${NODE_NAMES[0]}" bash -lc "
    cd / && vllm serve '${MODEL}' \
        --host 0.0.0.0 --port ${PORT} \
        --served-model-name '${SERVED_MODEL_NAME}' \
        --dtype bfloat16 --trust-remote-code \
        --tensor-parallel-size ${TP_SIZE} \
        --distributed-executor-backend ray \
        ${ep_args} \
        --enforce-eager \
        --no-enable-prefix-caching --no-enable-chunked-prefill \
        ${async_sched_arg} \
        --gpu-memory-utilization ${GPU_MEM_UTIL} \
        --max-model-len ${MAX_MODEL_LEN} \
        --max-num-seqs ${MAX_NUM_SEQS} \
        --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS} \
        --safetensors-load-strategy ${SAFETENSORS_LOAD_STRATEGY} \
        >/tmp/vllm-serve.log 2>&1"

deadline=$((SECONDS + READY_TIMEOUT_S))
while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    if docker exec "${NODE_NAMES[0]}" curl -sf --noproxy '*' -m 5 \
        "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        docker exec "${NODE_NAMES[0]}" bash -lc \
            "cat /tmp/vllm-serve.log" >"${LOG_DIR}/serve.log" 2>&1 || true
        echo "ready: TP${TP_SIZE} over ray across ${NODES} isolated containers, port ${PORT}"
        echo "Log: ${LOG_DIR}/serve.log"
        exit 0
    fi
    for node in "${!NODE_NAMES[@]}"; do
        docker ps --format '{{.Names}}' | grep -qx "${NODE_NAMES[node]}" || {
            echo "ERROR: container ${NODE_NAMES[node]} died" >&2
            exit 1
        }
    done
    docker exec "${NODE_NAMES[0]}" bash -lc 'tail -n 3 /tmp/vllm-serve.log' 2>/dev/null || true
    sleep 15
done

docker exec "${NODE_NAMES[0]}" bash -lc "cat /tmp/vllm-serve.log" \
    >"${LOG_DIR}/serve.log" 2>&1 || true
echo "ERROR: endpoint not ready within ${READY_TIMEOUT_S}s; log at ${LOG_DIR}/serve.log" >&2
tail -n 40 "${LOG_DIR}/serve.log" || true
exit 1
