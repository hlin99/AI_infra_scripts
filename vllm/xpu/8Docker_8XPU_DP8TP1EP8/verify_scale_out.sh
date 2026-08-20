#!/usr/bin/env bash
# Verify that a running scale-out layout really uses the intended hardware:
# every rank must own one distinct XPU and push its collective traffic through
# its own CX7 port. Run while start_scale_out.sh's containers are up.
set -euo pipefail

DP_SIZE="${DP_SIZE:-4}"
SAMPLE_S="${SAMPLE_S:-10}"
NAME_PREFIX=vllm-xpu-8docker-rank

declare -a rx0 tx0
uuids=()
for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    name="${NAME_PREFIX}${rank}"
    docker inspect "${name}" >/dev/null

    nic="$(docker inspect --format '{{index .Config.Labels "ai-infra.scaleout.nic"}}' "${name}")"
    want_ip="$(docker inspect --format '{{index .Config.Labels "ai-infra.scaleout.ip"}}' "${name}")"
    host_name="$(docker inspect --format '{{.Config.Hostname}}' "${name}")"
    devices="$(docker inspect --format '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "${name}")"
    have_ip="$(ip -n "${name}" -4 -o addr show cx7 | awk '{print $4}')"
    parent_index="$(ip -n "${name}" -o link show cx7 | sed -n 's/.*@if\([0-9]*\).*/\1/p')"
    parent_name="$(ip -o link show | awk -v i="${parent_index}:" '$1 == i {print $2}' | tr -d ':@')"
    [[ -n "${parent_name}" ]] || parent_name="${nic} (moved into netns)"

    printf '=== rank %s (%s) ===\n' "${rank}" "${host_name}"
    printf '  devices    : %s\n' "${devices}"
    printf '  cx7 ip     : %s (label says %s)\n' "${have_ip}" "${want_ip}"
    printf '  cx7 parent : host ifindex %s -> %s (label says %s)\n' \
        "${parent_index}" "${parent_name}" "${nic}"
    uuid="$(docker logs "${name}" 2>&1 | sed -n 's/.*xpu:0 *: .*uuid=\([0-9a-f-]*\).*/\1/p' | tail -1)"
    printf '  xpu uuid   : %s\n' "${uuid:-<binding banner not printed yet>}"
    [[ -n "${uuid}" ]] && uuids+=("${uuid}")
    if [[ "${have_ip}" != "${want_ip}" ]]; then
        echo "  ERROR: cx7 address does not match the rank's assigned IP" >&2
        exit 1
    fi

    rx0[rank]="$(ip netns exec "${name}" cat /sys/class/net/cx7/statistics/rx_bytes)"
    tx0[rank]="$(ip netns exec "${name}" cat /sys/class/net/cx7/statistics/tx_bytes)"
done

unique="$(printf '%s\n' "${uuids[@]:-}" | sort -u | grep -c .)"
if [[ "${#uuids[@]}" -eq "${DP_SIZE}" && "${unique}" -ne "${DP_SIZE}" ]]; then
    echo "ERROR: ranks report ${unique} distinct XPU uuids for ${DP_SIZE} ranks;" >&2
    echo "       at least two ranks share one physical device" >&2
    exit 1
fi

printf '\nsampling per-port collective traffic for %ss ...\n' "${SAMPLE_S}"
sleep "${SAMPLE_S}"

idle=0
for rank in $(seq 0 "$((DP_SIZE - 1))"); do
    name="${NAME_PREFIX}${rank}"
    rx1="$(ip netns exec "${name}" cat /sys/class/net/cx7/statistics/rx_bytes)"
    tx1="$(ip netns exec "${name}" cat /sys/class/net/cx7/statistics/tx_bytes)"
    d_rx=$((rx1 - rx0[rank]))
    d_tx=$((tx1 - tx0[rank]))
    printf 'rank %s cx7 delta: rx %s B  tx %s B\n' "${rank}" "${d_rx}" "${d_tx}"
    [[ "${d_rx}" -eq 0 && "${d_tx}" -eq 0 ]] && idle=$((idle + 1))
done

if [[ "${idle}" -eq "${DP_SIZE}" ]]; then
    echo "WARNING: no traffic on any CX7 port during the sample window;"
    echo "         ranks are either idle or stuck before/after a collective."
fi
