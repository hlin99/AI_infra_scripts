#!/usr/bin/env bash
# Minimal UT for the DP+EP collective pattern.
#
# Why this exists: scale-out TP4 and TP4+EP4 both work, but scale-out DP4+EP4
# hangs with `Engine reset: engine_class=ccs`. tools/run_xccl_probe.sh already
# proved that the *even* collectives TP uses (all_gather_into_tensor /
# reduce_scatter_tensor) are fine over the CX7 fabric, so this bisects what
# DP+EP does on top of that, one collective at a time.
#
# FINDING: the ragged collectives are innocent. This UT reproduces a separate
# oneCCL defect -- every communicator doing a scale-out all_reduce reserves its
# own device-side staging buffer, 1 GiB by default, until the card runs dry:
#
#   STAGES=ar_many NUM_GROUPS=40 ./run_dpep_ut.sh   -> FAIL at group 30
#     oneCCL: comm.cpp:896 get_scaleout_device_buf: malloc ... failed
#   STAGES=ag_many NUM_GROUPS=40 ./run_dpep_ut.sh   -> PASS (all_gather is fine)
#   CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=8388608 STAGES=ar_many NUM_GROUPS=40 \
#     ./run_dpep_ut.sh                             -> PASS
#
# CAUTION: an earlier revision of this header blamed the *timing* of communicator
# creation (late_pg fails, pg_count passes). That was wrong -- the two stages
# differed in two variables. late_pg_noar (interleaved creation, no all_reduce)
# PASSES and pg_count_ar (pre-built, with all_reduce) FAILS, so timing is not it.
#
# This does not yet explain the vLLM hang: with the buffer capped at 128 MiB,
# DP4+EP4 still hangs in profile_run with `Engine reset: engine_class=ccs`.
#
# See DPEP_UT_FINDINGS.md and the module docstring in dpep_ut.py for detail.
#
# Two topologies, same UT, so the result can be attributed:
#   MODE=scale_out (default)  N containers, own netns/hostname, one card and
#                             one CX7 port each -> forces oneCCL over OFI.
#   MODE=scale_up             one container, host net/ipc/pid, all cards
#                             visible -> the configuration where DP+EP is
#                             known to work. Use it as the control.
#
# Usage:
#   ./run_dpep_ut.sh                              # full stage list, scale-out
#   STAGES=late_pg NUM_GROUPS=40 ./run_dpep_ut.sh # the repro
#   STAGES=ag_ragged ./run_dpep_ut.sh             # only one stage
#   MODE=scale_up ./run_dpep_ut.sh                # control run
#   BASE_TOKENS=512 ITERS=200 ./run_dpep_ut.sh    # soak
#   SIZE_PATTERN=onehot ./run_dpep_ut.sh          # ranks with zero tokens
#   STAGES=multi_pg REPEATS=20 ./run_dpep_ut.sh   # deterministic fail at #15
#
# On a hang: the last `BEGIN <stage>` line names the offending collective; the
# verdict block at the end prints it. `fi_cq_readerr: err: 265` (FI_ETRUNC) is
# logged on healthy runs too -- it is noise, do not read it as a failure.
# Always cross-check `dmesg -T | grep -E "Engine reset|VM worker"`.
set -euo pipefail

WORLD_SIZE="${WORLD_SIZE:-4}"
CARDS="${CARDS:-1 3 5 7}"
NICS="${NICS:-ens809f0np0 ens808f0np0 enP1s910f0np0 enP1s911f0np0}"
RANK_IPS="${RANK_IPS:-192.168.100.6/24 192.168.100.5/24 192.168.100.7/24 192.168.100.8/24}"
MODE="${MODE:-scale_out}"
IMAGE="${IMAGE:-vllm-xpu:latest}"
PATCHED_CCL_LIB="${PATCHED_CCL_LIB:-/root/hlin76/vllm-xpu-patches/oneccl-2022.0.0-image-idempotent/libccl.so.1}"
TIMEOUT_S="${TIMEOUT_S:-600}"

# UT knobs, forwarded to dpep_ut.py.
STAGES="${STAGES:-cpu_ar,dev_ar,ag_even,rs_even,ag_list,rs_list,ag_ragged,rs_ragged,moe_loop,sub_ar,sub_ag_even,sub_ag_ragged,sub_rs_ragged,multi_pg,alt_default_sub,alt_sub_sub,single_pg,pg_count,late_pg,late_pg_noar,pg_count_ar,ar_many,ag_many,dense_moe}"
HIDDEN="${HIDDEN:-2048}"
TOPK="${TOPK:-8}"
ITERS="${ITERS:-20}"
BASE_TOKENS="${BASE_TOKENS:-64}"
SIZE_PATTERN="${SIZE_PATTERN:-rotate}"
PG_TIMEOUT_S="${PG_TIMEOUT_S:-120}"
REPEATS="${REPEATS:-1}"
NUM_GROUPS="${NUM_GROUPS:-8}"

# oneCCL / libfabric, matching start_scale_out.sh.
CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"
CCL_ATL_SHM="${CCL_ATL_SHM:-0}"
CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE:-sockets}"
FI_PROVIDER="${FI_PROVIDER:-tcp}"
CCL_LOG_LEVEL="${CCL_LOG_LEVEL:-warn}"
# Each communicator allocates its own device-side staging buffer for scale-out
# collectives; these cap it. Empty means "leave oneCCL at its default".
CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE="${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE:-}"
CCL_SYCL_SCALEOUT_BUF_ALLOC_MODE="${CCL_SYCL_SCALEOUT_BUF_ALLOC_MODE:-}"

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
UT_PY="${SCRIPT_DIR}/dpep_ut.py"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs/dpep-ut}"

test -f "${UT_PY}"
docker image inspect "${IMAGE}" >/dev/null

read -r -a card_list <<<"${CARDS}"
read -r -a nic_list <<<"${NICS}"
read -r -a ip_list <<<"${RANK_IPS}"

if [[ "${#card_list[@]}" -lt "${WORLD_SIZE}" ]]; then
    echo "ERROR: CARDS has ${#card_list[@]} entries but WORLD_SIZE is ${WORLD_SIZE}" >&2
    exit 1
fi

mkdir -p "${LOG_DIR}"
rm -f "${LOG_DIR}"/rank*.log

"${SCRIPT_DIR}/../kill.sh" >/dev/null

common_env=(
    -e WORLD_SIZE="${WORLD_SIZE}"
    -e STAGES="${STAGES}"
    -e HIDDEN="${HIDDEN}"
    -e TOPK="${TOPK}"
    -e ITERS="${ITERS}"
    -e BASE_TOKENS="${BASE_TOKENS}"
    -e SIZE_PATTERN="${SIZE_PATTERN}"
    -e PG_TIMEOUT_S="${PG_TIMEOUT_S}"
    -e REPEATS="${REPEATS}"
    -e NUM_GROUPS="${NUM_GROUPS}"
    -e CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT}"
    -e CCL_ATL_SHM="${CCL_ATL_SHM}"
    -e CCL_ZE_IPC_EXCHANGE="${CCL_ZE_IPC_EXCHANGE}"
    -e CCL_LOG_LEVEL="${CCL_LOG_LEVEL}"
    -e FI_PROVIDER="${FI_PROVIDER}"
    -e FI_PROVIDER_PATH=/opt/venv/lib
)
if [[ -n "${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE}" ]]; then
    common_env+=(-e CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE="${CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE}")
fi
if [[ -n "${CCL_SYCL_SCALEOUT_BUF_ALLOC_MODE}" ]]; then
    common_env+=(-e CCL_SYCL_SCALEOUT_BUF_ALLOC_MODE="${CCL_SYCL_SCALEOUT_BUF_ALLOC_MODE}")
fi

if [[ "${MODE}" == "scale_out" ]]; then
    MASTER="${ip_list[0]%/*}"
    for rank in $(seq 0 $((WORLD_SIZE - 1))); do
        name="vllm-xpu-8docker-rank${rank}"
        card="${card_list[rank]}"
        nic="${nic_list[rank]}"
        rank_ip="${ip_list[rank]}"

        test -e "/dev/dri/card${card}"
        test -e "/sys/class/net/${nic}"

        docker run -d --name "${name}" \
            --hostname "dpep-ut-rank${rank}" \
            --network none --ipc private \
            --label "ai-infra.scaleout.nic=${nic}" \
            --label "ai-infra.scaleout.ip=${rank_ip}" \
            --shm-size 4g \
            --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
            --security-opt seccomp=unconfined \
            --security-opt apparmor=unconfined \
            --device "/dev/dri/card${card}" \
            --device "/dev/dri/renderD$((127 + card))" \
            -v "${UT_PY}:/tmp/dpep_ut.py:ro" \
            -v "${PATCHED_CCL_LIB}:/opt/venv/lib/libccl.so.1:ro" \
            "${common_env[@]}" \
            -e RANK="${rank}" \
            -e MASTER_ADDR="${MASTER}" -e MASTER_PORT=29513 \
            -e CCL_PROCESS_LAUNCHER=none -e CCL_LOCAL_RANK=0 -e CCL_LOCAL_SIZE=1 \
            -e FI_TCP_IFACE=cx7 -e FI_VERBS_IFACE=cx7 -e GLOO_SOCKET_IFNAME=cx7 \
            --entrypoint /bin/bash "${IMAGE}" \
            -lc "while [[ ! -e /sys/class/net/cx7 ]]; do sleep 0.1; done
                 cd /
                 exec timeout ${TIMEOUT_S} python3 -u /tmp/dpep_ut.py" >/dev/null

        pid="$(docker inspect --format '{{.State.Pid}}' "${name}")"
        mkdir -p /var/run/netns
        ln -sfn "/proc/${pid}/ns/net" "/var/run/netns/${name}"

        mv="dpepmv${rank}"
        ip addr flush dev "${nic}"
        # passthru allows one macvlan per lower device, and a previous run's
        # macvlan only disappears once its netns is fully torn down.
        for attempt in {1..300}; do
            ip link add "${mv}" link "${nic}" type macvlan mode passthru 2>/dev/null && break
            if [[ "${attempt}" -eq 300 ]]; then
                echo "ERROR: ${nic} still holds a macvlan from a previous run" >&2
                exit 1
            fi
            sleep 0.5
        done
        ip link set "${mv}" netns "${name}"
        ip -n "${name}" link set "${mv}" name cx7
        ip -n "${name}" addr add "${rank_ip}" dev cx7
        ip -n "${name}" link set cx7 up
    done
elif [[ "${MODE}" == "scale_up" ]]; then
    # Control: the topology where vLLM DP+EP is known to come up. One container,
    # every rank a plain process, shared memory and ZE IPC available.
    name="vllm-xpu-8docker-rank0"
    devices=()
    for rank in $(seq 0 $((WORLD_SIZE - 1))); do
        card="${card_list[rank]}"
        devices+=(--device "/dev/dri/card${card}"
                  --device "/dev/dri/renderD$((127 + card))")
    done
    docker run -d --name "${name}" \
        --network host --ipc host --pid host --privileged \
        --shm-size 16g --ulimit memlock=-1:-1 \
        "${devices[@]}" \
        -v "${UT_PY}:/tmp/dpep_ut.py:ro" \
        -v "${PATCHED_CCL_LIB}:/opt/venv/lib/libccl.so.1:ro" \
        "${common_env[@]}" \
        -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=29513 \
        --entrypoint /bin/bash "${IMAGE}" \
        -lc "cd /
             pids=()
             for r in \$(seq 0 \$((WORLD_SIZE - 1))); do
                 RANK=\${r} ZE_AFFINITY_MASK=\${r} \
                     timeout ${TIMEOUT_S} python3 -u /tmp/dpep_ut.py 2>&1 \
                     | sed -u \"s/^/[proc\${r}] /\" &
                 pids+=(\$!)
             done
             wait \"\${pids[@]}\"" >/dev/null
else
    echo "ERROR: MODE must be scale_out or scale_up, got ${MODE}" >&2
    exit 1
fi

echo "mode=${MODE} world=${WORLD_SIZE} stages=${STAGES} pattern=${SIZE_PATTERN} tokens=${BASE_TOKENS}"
echo "logs: ${LOG_DIR}"

if [[ "${MODE}" == "scale_out" ]]; then
    for rank in $(seq 0 $((WORLD_SIZE - 1))); do
        name="vllm-xpu-8docker-rank${rank}"
        docker logs --follow --tail 0 "${name}" \
            >"${LOG_DIR}/rank${rank}.log" 2>&1 &
    done
    for rank in $(seq 0 $((WORLD_SIZE - 1))); do
        docker wait "vllm-xpu-8docker-rank${rank}" >/dev/null
    done
else
    docker logs --follow --tail 0 vllm-xpu-8docker-rank0 \
        >"${LOG_DIR}/rank0.log" 2>&1 &
    docker wait vllm-xpu-8docker-rank0 >/dev/null
fi
sleep 1

# `fi_cq_readerr: err: 265` (FI_ETRUNC) is logged by oneCCL on every run,
# including runs that complete cleanly, so it must not be read as a failure.
# The only reliable verdicts are the `FAIL <stage>` line the UT prints, a
# missing `ALL PASS`, and the container exit code.
echo
echo "================ verdict ================"
overall=0
last_rank=$((WORLD_SIZE - 1))
[[ "${MODE}" == "scale_up" ]] && last_rank=0
for rank in $(seq 0 "${last_rank}"); do
    name="vllm-xpu-8docker-rank${rank}"
    log="${LOG_DIR}/rank${rank}.log"
    code="$(docker inspect --format '{{.State.ExitCode}}' "${name}" 2>/dev/null || echo "?")"
    if grep -q "ALL PASS" "${log}" 2>/dev/null && [[ "${code}" == 0 ]]; then
        echo "rank${rank}: PASS (exit ${code})"
    else
        overall=1
        last_begin="$(grep -o 'BEGIN .*' "${log}" 2>/dev/null | tail -1)"
        fail="$(grep -m1 -o 'FAIL .*' "${log}" 2>/dev/null || true)"
        echo "rank${rank}: FAIL (exit ${code}) last=${last_begin:-none}"
        [[ -n "${fail}" ]] && echo "           ${fail}"
        grep -m2 -oE '(EXCEPTION|caught internal exception).*' "${log}" 2>/dev/null \
            | sed 's/^/           /'
    fi
done
if [[ "${overall}" -eq 0 ]]; then
    echo "RESULT: PASS"
else
    echo "RESULT: FAIL"
    echo "--- dmesg ---"
    dmesg -T | grep -E "Engine reset|VM worker error|segfault" | tail -5
fi
exit "${overall}"
