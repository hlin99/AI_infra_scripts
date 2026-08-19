#!/usr/bin/env bash
# Plan A: keep every MoE all2all collective inside a single host and load
# balance across hosts at the HTTP layer instead of over oneCCL.
#
# Each host runs its own native DP8/EP8 vLLM (1 endpoint). This proxy fans that
# out to 8 local ports so clients see 8 independent endpoints.
#
#   ./start_lb.sh
#   BACKENDS="10.239.44.112:8000 10.239.11.159:8000" ./start_lb.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-nginx:alpine}"
NAME="${NAME:-vllm-xpu-http-lb}"
BACKENDS="${BACKENDS:-10.239.44.112:8000 10.239.11.159:8000}"

read -r -a backend_list <<<"${BACKENDS}"
if [[ "${#backend_list[@]}" -ne 2 ]]; then
    echo "BACKENDS must list exactly 2 host:port entries" >&2
    exit 1
fi

conf="${SCRIPT_DIR}/nginx.conf"
sed -e "s|__BACKEND0__|${backend_list[0]}|" \
    -e "s|__BACKEND1__|${backend_list[1]}|" \
    "${SCRIPT_DIR}/nginx.conf.template" >"${conf}"

docker rm -f "${NAME}" >/dev/null 2>&1 || true
docker run -d \
    --name "${NAME}" \
    --network host \
    -v "${conf}:/etc/nginx/nginx.conf:ro" \
    "${IMAGE}" >/dev/null

printf 'HTTP LB up on ports 9000-9007 -> %s\n' "${BACKENDS}"
