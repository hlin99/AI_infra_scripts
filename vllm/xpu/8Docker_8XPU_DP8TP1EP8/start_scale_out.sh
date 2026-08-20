#!/usr/bin/env bash
# N containers on one host, DPN/TP1/EPN, external load balancing.
# Every container owns one DP rank, one XPU, and one CX7 network port.
#
# Ranks deliberately look like separate hosts: PID, IPC, network, XPU, and
# physical network interfaces are isolated. oneCCL uses OFI/TCP over the
# assigned CX7 interface, so no Level Zero IPC or host shared-memory transport
# is possible.
#
# Only four CX7 ports currently have physical carrier, so DP4 is the safe
# default. The default affinity keeps each XPU close to its CX7 PF:
#
#   rank 0: card1 + mlx5_0/ens809f0np0 (192.168.100.6)
#   rank 1: card3 + mlx5_2/ens808f0np0 (192.168.100.5)
#   rank 2: card5 + mlx5_4/enP1s910f0np0 (192.168.100.7)
#   rank 3: card7 + mlx5_6/enP1s911f0np0 (192.168.100.8)
#
# To use DP8 after cabling/configuring the second ports, set DP_SIZE, CARDS,
# NICS, and RANK_IPS to eight space-separated entries.
set -euo pipefail

MODEL="${MODEL:-/shared/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-30B-A3B}"
DP_SIZE="${DP_SIZE:-4}"
BASE_PORT="${BASE_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-6300}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"
CCL_ATL_SHM="${CCL_ATL_SHM:-0}"
CCL_ATL_SYNC_COLL="${CCL_ATL_SYNC_COLL:-1}"
CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-sockets}"
# Every oneCCL communicator allocates its own device-side staging buffer for
# scale-out collectives, and the default size is large enough that a handful of
# communicators exhausts the card. That surfaces as
# `get_scaleout_device_buf: malloc scaleout_device_buf failed`, or as a hang /
# bogus OOM further along. DP+EP needs more communicators than plain TP, which
# is why TP4 came up on this fabric and DP4+EP4 did not. See
# ../tools/DPEP_UT_FINDINGS.md for the bisect.
CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE="${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE:-8388608}"
FI_PROVIDER="${FI_PROVIDER:-tcp}"
FI_PROVIDER_PATH="${FI_PROVIDER_PATH:-/opt/venv/lib}"
# oneCCL's OFI path runs its transfers from SYCL host tasks that block on
# device events. DPC++ dispatches host tasks from a pool with a single thread
# by default, so one blocked task starves every later task and the rank
# deadlocks before the first profile run completes.
SYCL_QUEUE_THREAD_POOL_SIZE="${SYCL_QUEUE_THREAD_POOL_SIZE:-16}"
PATCHED_CCL_LIB="${PATCHED_CCL_LIB:-/root/hlin76/vllm-xpu-patches/oneccl-2022.0.0-image-idempotent/libccl.so.1}"
CONTAINER_HOSTNAME="${CONTAINER_HOSTNAME:-vllm-xpu-scaleout-rank{rank}}"
SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
REPO_SRC=/workspace/vllm-src

# ---------------------------------------------------------------- in container
if [[ -f /.dockerenv ]]; then
    test -f "${MODEL}/config.json"
    : "${DP_RANK:?DP_RANK must be set}"

    : "${VLLM_WHEEL:?VLLM_WHEEL must be set}"
    echo "installing locally built vllm wheel: ${VLLM_WHEEL}"
    pip uninstall -y vllm >/dev/null
    pip install --no-deps "${VLLM_WHEEL}"

    # Prove the rank landed on the intended physical XPU and CX7 port before
    # any collective runs. A wrong device or interface silently degrades the
    # topology instead of failing, so the binding is printed for every rank.
    python3 - <<'PY'
import fcntl, os, socket, struct, sys

import torch

rank = os.environ["DP_RANK"]
ifname = os.environ["SCALE_OUT_IFNAME"]


def ipv4(name):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packed = fcntl.ioctl(
            sock.fileno(), 0x8915, struct.pack("256s", name.encode()[:15])
        )
        return socket.inet_ntoa(packed[20:24])
    except OSError as exc:
        return f"<none: {exc.strerror}>"
    finally:
        sock.close()


def read(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return "<unreadable>"


print(f"=== rank {rank} binding =======================================")
print(f"  hostname          : {socket.gethostname()}")
print(f"  dri nodes exposed : {' '.join(sorted(os.listdir('/dev/dri')))}")
print(f"  expected host card: card{os.environ.get('XPU_CARD', '?')}")
count = torch.xpu.device_count()
print(f"  visible xpu count : {count}")
if count != 1:
    print(f"  ERROR: expected exactly one visible XPU, found {count}")
    sys.exit(1)
props = torch.xpu.get_device_properties(0)
print(f"  xpu:0             : {props.name} uuid={props.uuid} "
      f"mem={props.total_memory // (1 << 20)}MiB")
base = f"/sys/class/net/{ifname}"
print(f"  {ifname} (macvlan)    : mac={read(base + '/address')} "
      f"ip={ipv4(ifname)} mtu={read(base + '/mtu')}")
print(f"  host parent nic   : {os.environ.get('SCALE_OUT_PHYS_NIC', '?')} "
      f"(host ifindex {read(base + '/iflink')})")
print(f"  rx/tx bytes now   : {read(base + '/statistics/rx_bytes')}/"
      f"{read(base + '/statistics/tx_bytes')}")
print(f"  ccl transport     : CCL_ATL_TRANSPORT={os.environ.get('CCL_ATL_TRANSPORT')} "
      f"CCL_ATL_SHM={os.environ.get('CCL_ATL_SHM')} "
      f"FI_PROVIDER={os.environ.get('FI_PROVIDER')}")
print(f"  ccl local view    : CCL_LOCAL_RANK=0 CCL_LOCAL_SIZE=1 "
      f"dp_master={os.environ.get('DP_MASTER_ADDR')}")
print(f"  socket ifaces     : FI_TCP_IFACE={ifname} GLOO_SOCKET_IFNAME={ifname}")
print("=============================================================")
PY

    # ENABLE_EP=0 drops the DP-group expert all-gather, which is the one
    # collective TP-only layouts never exercise.
    ep_args=""
    if [[ "${ENABLE_EP:-1}" != 0 ]]; then
        ep_args="--enable-expert-parallel --all2all-backend ${ALL2ALL_BACKEND:-allgather_reducescatter}"
    fi

    # The global DP rank remains DP_RANK, while the single visible accelerator
    # and CCL_LOCAL_RANK=0 make every engine use its own local xpu:0.
    exec env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        CCL_PROCESS_LAUNCHER=none \
        CCL_LOCAL_RANK=0 \
        CCL_LOCAL_SIZE=1 \
        CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT}" \
        CCL_ATL_SHM="${CCL_ATL_SHM}" \
        CCL_ATL_SYNC_COLL="${CCL_ATL_SYNC_COLL}" \
        CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}" \
        CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE="${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE}" \
        FI_PROVIDER="${FI_PROVIDER}" \
        FI_PROVIDER_PATH="${FI_PROVIDER_PATH}" \
        SYCL_QUEUE_THREAD_POOL_SIZE="${SYCL_QUEUE_THREAD_POOL_SIZE}" \
        FI_TCP_IFACE="${SCALE_OUT_IFNAME}" \
        FI_VERBS_IFACE="${SCALE_OUT_IFNAME}" \
        GLOO_SOCKET_IFNAME="${SCALE_OUT_IFNAME}" \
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
            --data-parallel-address "${DP_MASTER_ADDR}" \
            --data-parallel-rpc-port "${DP_RPC_PORT}" \
            --data-parallel-backend mp \
            --distributed-executor-backend mp \
            ${ep_args} \
            --enforce-eager \
            --no-async-scheduling \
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
CARDS="${CARDS:-1 3 5 7}"
NICS="${NICS:-ens809f0np0 ens808f0np0 enP1s910f0np0 enP1s911f0np0}"
RANK_IPS="${RANK_IPS:-192.168.100.6/24 192.168.100.5/24 192.168.100.7/24 192.168.100.8/24}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/8docker}"
VLLM_REPO="${VLLM_REPO:-/root/hlin76/vllm}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
FOLLOW_LOGS="${FOLLOW_LOGS:-1}"
WHEEL_DIR="${LOG_DIR}/wheels"

"${SCRIPT_DIR}/../kill.sh"

test -f "${MODEL}/config.json"
test -f "${PATCHED_CCL_LIB}"
test -d "${VLLM_REPO}/vllm" || {
    echo "ERROR: VLLM_REPO (${VLLM_REPO}) is not a vllm source checkout" >&2
    exit 1
}
docker image inspect "${IMAGE}" >/dev/null

read -r -a card_list <<<"${CARDS}"
read -r -a nic_list <<<"${NICS}"
read -r -a rank_ip_list <<<"${RANK_IPS}"
for list_name in card_list nic_list rank_ip_list; do
    declare -n list_ref="${list_name}"
    if [[ "${#list_ref[@]}" -ne "${DP_SIZE}" ]]; then
        echo "ERROR: ${list_name%_list} has ${#list_ref[@]} entries but DP_SIZE is ${DP_SIZE}" >&2
        exit 1
    fi
done

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    card="${card_list[rank]}"
    nic="${nic_list[rank]}"
    test -e "/dev/dri/card${card}"
    test -e "/dev/dri/renderD$((127 + card))"
    test -e "/sys/class/net/${nic}"
    if [[ "$(cat "/sys/class/net/${nic}/carrier" 2>/dev/null || echo 0)" != 1 ]]; then
        echo "ERROR: ${nic} has no physical carrier; cannot run isolated scale-out" >&2
        exit 1
    fi
done

DP_MASTER_ADDR="${rank_ip_list[0]%/*}"

mkdir -p "${LOG_DIR}"
rm -f "${LOG_DIR}"/rank*.log
rm -rf "${WHEEL_DIR}"
mkdir -p "${WHEEL_DIR}"

# Build once before launching the containers. Running `pip install` from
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

cleanup_failed_launch() {
    status=$?
    [[ "${status}" -eq 0 ]] && status=1
    trap - ERR
    "${SCRIPT_DIR}/../kill.sh" >/dev/null
    exit "${status}"
}
trap cleanup_failed_launch ERR

for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    port="$((BASE_PORT + rank))"
    name="vllm-xpu-8docker-rank${rank}"
    container_hostname="${CONTAINER_HOSTNAME//\{rank\}/${rank}}"
    card="${card_list[rank]}"
    nic="${nic_list[rank]}"
    rank_ip="${rank_ip_list[rank]}"

    docker run -d \
        --name "${name}" \
        --hostname "${container_hostname}" \
        --network none \
        --ipc private \
        --label "ai-infra.scaleout.nic=${nic}" \
        --label "ai-infra.scaleout.ip=${rank_ip}" \
        --shm-size 16g \
        --cap-add SYS_PTRACE \
        --cap-add SYS_NICE \
        --cap-add IPC_LOCK \
        --security-opt seccomp=unconfined \
        --security-opt apparmor=unconfined \
        --ulimit memlock=-1:-1 \
        --device "/dev/dri/card${card}" \
        --device "/dev/dri/renderD$((127 + card))" \
        -v /shared/models:/shared/models:ro \
        -v "${SELF}:/tmp/start.sh:ro" \
        -v "${WHEEL_DIR}:/wheels:ro" \
        -v "${PATCHED_CCL_LIB}:/opt/venv/lib/libccl.so.1:ro" \
        -e VLLM_TARGET_DEVICE=xpu \
        -e VLLM_USE_V2_MODEL_RUNNER=0 \
        -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
        -e VLLM_XPU_ENABLE_XPU_GRAPH=0 \
        -e CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT}" \
        -e CCL_ATL_SHM="${CCL_ATL_SHM}" \
        -e CCL_ATL_SYNC_COLL="${CCL_ATL_SYNC_COLL}" \
        -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}" \
        -e CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE="${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE}" \
        -e FI_PROVIDER="${FI_PROVIDER}" \
        -e FI_PROVIDER_PATH="${FI_PROVIDER_PATH}" \
        -e MODEL="${MODEL}" \
        -e SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
        -e DP_SIZE="${DP_SIZE}" \
        -e DP_RANK="${rank}" \
        -e DP_MASTER_ADDR="${DP_MASTER_ADDR}" \
        -e SCALE_OUT_IFNAME=cx7 \
        -e SCALE_OUT_PHYS_NIC="${nic}" \
        -e XPU_CARD="${card}" \
        -e PORT="${port}" \
        -e DP_RPC_PORT="${DP_RPC_PORT}" \
        -e ENABLE_EP="${ENABLE_EP:-1}" \
        -e ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-allgather_reducescatter}" \
        -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
        -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
        -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
        -e GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
        -e VLLM_WHEEL="${VLLM_WHEEL}" \
        --entrypoint /bin/bash \
        "${IMAGE}" \
        -lc 'while [[ ! -e "/sys/class/net/${SCALE_OUT_IFNAME}" ]]; do sleep 0.1; done; exec bash /tmp/start.sh' >/dev/null

    pid="$(docker inspect --format '{{.State.Pid}}' "${name}")"
    netns_name="${name}"
    mkdir -p /var/run/netns
    ln -sfn "/proc/${pid}/ns/net" "/var/run/netns/${netns_name}"

    macvlan="vllmmv${rank}"
    ip addr flush dev "${nic}"
    # passthru allows a single macvlan per lower device, and a previous run's
    # macvlan only disappears once its container's netns is fully torn down,
    # which lags `docker rm -f` by seconds while the XPU context is released.
    for attempt in {1..300}; do
        ip link add "${macvlan}" link "${nic}" type macvlan mode passthru 2>/dev/null && break
        if [[ "${attempt}" -eq 300 ]]; then
            echo "ERROR: ${nic} still holds a macvlan from a previous run" >&2
            cleanup_failed_launch
        fi
        sleep 0.5
    done
    ip link set "${macvlan}" netns "${netns_name}"
    ip -n "${netns_name}" link set "${macvlan}" name cx7
    ip -n "${netns_name}" addr add "${rank_ip}" dev cx7
    ip -n "${netns_name}" link set cx7 up
done
trap - ERR

cleanup_runtime_failure() {
    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        docker logs "vllm-xpu-8docker-rank${rank}" \
            >"${LOG_DIR}/rank${rank}.log" 2>&1 || true
    done
    "${SCRIPT_DIR}/../kill.sh" >/dev/null
}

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
    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        port="$((BASE_PORT + rank))"
        docker exec "vllm-xpu-8docker-rank${rank}" \
            curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 &&
            ready=$((ready + 1))
    done
    if [[ "${ready}" -eq "${DP_SIZE}" ]]; then
        printf '\nready: DP%s external LB in %s containers, ports %s-%s\nLogs: %s\n' \
            "${DP_SIZE}" "${DP_SIZE}" "${BASE_PORT}" "${last_port}" "${LOG_DIR}"
        if [[ "${FOLLOW_LOGS}" == 0 ]]; then
            kill "${log_pids[@]}" 2>/dev/null || true
            exit 0
        fi
        printf 'Still following container logs; Ctrl-C stops log streaming but leaves the services running.\n'
        wait "${log_pids[@]}"
        exit 0
    fi

    for rank in $(seq 0 "$((DP_SIZE - 1))"); do
        name="vllm-xpu-8docker-rank${rank}"
        docker ps --format '{{.Names}}' | grep -qx "${name}" || {
            echo "ERROR: container ${name} died" >&2
            cleanup_runtime_failure
            exit 1
        }
    done
    sleep 10
done

echo "ERROR: only ${ready}/${DP_SIZE} endpoints became ready within ${READY_TIMEOUT_S}s" >&2
cleanup_runtime_failure
exit 1
