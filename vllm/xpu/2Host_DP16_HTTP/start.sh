#!/usr/bin/env bash
# Two hosts x DP8/EP8 = DP16 of aggregate capacity, joined at the HTTP layer.
#
# Every MoE all2all collective stays inside one host. Cross-host EP over oneCCL
# is NOT used here on purpose: it trips an xe driver bug (VM worker error: -16).
# nginx fans the two single-endpoint backends out to 8 virtual endpoints so
# clients still see :9000..:9007.
#
# Operating procedure (2 commands total):
#   host B:  1Docker_8XPU_DP8TP1EP8/internal_lb/start.sh
#   host A:  2Host_DP16_HTTP/start.sh
#
# This script brings up the local backend itself and waits for the remote one.
#
#   ./start.sh
#   BACKENDS="10.239.44.112:8000 10.239.11.159:8000" ./start.sh
#   SKIP_LOCAL=1 ./start.sh          # both backends already running
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BACKENDS="${BACKENDS:-10.239.44.112:8000 10.239.11.159:8000}"
IMAGE="${IMAGE:-nginx:alpine}"
NAME="${NAME:-vllm-xpu-http-lb}"
LB_BASE_PORT="${LB_BASE_PORT:-9000}"
LB_PORT_COUNT="${LB_PORT_COUNT:-8}"
SKIP_LOCAL="${SKIP_LOCAL:-0}"
REMOTE_TIMEOUT_S="${REMOTE_TIMEOUT_S:-1800}"
STATE_DIR="${STATE_DIR:-/root/hlin76/vllm-xpu-logs/http-lb}"

read -r -a backend_list <<<"${BACKENDS}"
if [[ "${#backend_list[@]}" -ne 2 ]]; then
    echo "ERROR: BACKENDS must list exactly 2 host:port entries" >&2
    exit 1
fi

is_healthy() {
    curl -sf --noproxy '*' -m 5 "http://$1/health" >/dev/null 2>&1
}

local_ips=" $(hostname -I 2>/dev/null) 127.0.0.1 localhost "
is_local() {
    [[ "${local_ips}" == *" ${1%%:*} "* ]]
}

mkdir -p "${STATE_DIR}"

for backend in "${backend_list[@]}"; do
    if is_healthy "${backend}"; then
        printf 'backend %s already healthy\n' "${backend}"
        continue
    fi
    if is_local "${backend}" && [[ "${SKIP_LOCAL}" != "1" ]]; then
        printf 'starting local backend %s\n' "${backend}"
        PORT="${backend##*:}" bash "${SCRIPT_DIR}/../1Docker_8XPU_DP8TP1EP8/internal_lb/start.sh"
        continue
    fi
    printf 'waiting for %s (run 1Docker_8XPU_DP8TP1EP8/internal_lb/start.sh there)\n' "${backend}"
    deadline=$((SECONDS + REMOTE_TIMEOUT_S))
    until is_healthy "${backend}"; do
        if [[ "${SECONDS}" -ge "${deadline}" ]]; then
            echo "ERROR: ${backend} never became healthy" >&2
            exit 1
        fi
        sleep 10
    done
    printf 'backend %s healthy\n' "${backend}"
done

listen_lines=""
for i in $(seq 0 "$((LB_PORT_COUNT - 1))"); do
    listen_lines+="        listen $((LB_BASE_PORT + i));"$'\n'
done

conf="${STATE_DIR}/nginx.conf"
cat >"${conf}" <<EOF
worker_processes auto;
error_log /var/log/nginx/error.log warn;
events { worker_connections 4096; }

http {
    access_log off;
    # Long generations must not be cut off by the proxy.
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
    proxy_connect_timeout 10s;
    proxy_buffering off;
    proxy_http_version 1.1;

    upstream vllm_pool {
        least_conn;
        server ${backend_list[0]} max_fails=3 fail_timeout=30s;
        server ${backend_list[1]} max_fails=3 fail_timeout=30s;
        keepalive 64;
    }

    server {
        # One virtual endpoint per port; every port fronts the same pool.
${listen_lines}
        location / {
            proxy_pass http://vllm_pool;
            proxy_set_header Host \$host;
            proxy_set_header Connection "";
        }
    }
}
EOF

docker rm -f "${NAME}" >/dev/null 2>&1 || true
docker run -d \
    --name "${NAME}" \
    --network host \
    -v "${conf}:/etc/nginx/nginx.conf:ro" \
    "${IMAGE}" >/dev/null

last_port="$((LB_BASE_PORT + LB_PORT_COUNT - 1))"
for _ in $(seq 1 30); do
    if is_healthy "127.0.0.1:${LB_BASE_PORT}"; then
        printf 'ready: ports %s-%s -> %s\n' "${LB_BASE_PORT}" "${last_port}" "${BACKENDS}"
        exit 0
    fi
    sleep 2
done

echo "ERROR: LB did not answer on ${LB_BASE_PORT}" >&2
docker logs "${NAME}" 2>&1 | tail -20 >&2
exit 1
