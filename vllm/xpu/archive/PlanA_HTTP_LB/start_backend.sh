#!/usr/bin/env bash
# Start a per-host native DP8/EP8 vLLM and wait until it actually serves.
#
# Engine bring-up on XPU fails stochastically (either a driver crash during
# profile_run or a silent hang right after "Using AgRs manager"), so a single
# attempt is not enough for unattended deployment. This retries until the
# /health endpoint answers.
#
#   ./start_backend.sh                     # local host
#   HOST=10.239.11.159 ./start_backend.sh  # readiness check target
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STARTER="${STARTER:-${SCRIPT_DIR}/../1Docker_8GPU_DP8TP1EP8/start_native_dp8.sh}"
NAME="${NAME:-vllm-xpu-native-dp8tp1ep8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
LOG_DIR="${LOG_DIR:-/root/hlin76/vllm-xpu-logs}"
ATTEMPTS="${ATTEMPTS:-4}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"

test -x "${STARTER}" || test -f "${STARTER}"
mkdir -p "${LOG_DIR}"

is_ready() {
    curl -sf --noproxy '*' -m 5 "http://${HOST}:${PORT}/health" >/dev/null 2>&1
}

for attempt in $(seq 1 "${ATTEMPTS}"); do
    log="${LOG_DIR}/backend_attempt${attempt}.log"
    printf 'attempt %s/%s -> %s\n' "${attempt}" "${ATTEMPTS}" "${log}"
    docker rm -f "${NAME}" >/dev/null 2>&1 || true
    setsid nohup bash "${STARTER}" >"${log}" 2>&1 </dev/null &

    deadline=$((SECONDS + READY_TIMEOUT_S))
    while [[ "${SECONDS}" -lt "${deadline}" ]]; do
        if is_ready; then
            printf 'ready after %s attempt(s)\n' "${attempt}"
            exit 0
        fi
        if ! docker ps --format '{{.Names}}' | grep -qx "${NAME}"; then
            echo "container died, retrying"
            break
        fi
        sleep 10
    done
    echo "attempt ${attempt} did not become ready"
done

echo "failed to bring up ${NAME} after ${ATTEMPTS} attempts" >&2
exit 1
