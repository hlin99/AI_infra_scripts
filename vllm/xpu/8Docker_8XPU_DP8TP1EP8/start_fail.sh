#!/usr/bin/env bash
# Intentional failure reproducer for the cross-container oneCCL scale-out path.
#
# Each DP rank receives a distinct hostname, so oneCCL treats every container
# as a separate node. OFI/TCP is explicitly selected and its shared-memory
# provider is disabled. This is expected to reproduce the atl_ofi.cpp
# `req.is_completed` failure on the current image/driver stack.
#
# The normal, working layout is ./start.sh.
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

export CONTAINER_HOSTNAME='vllm-xpu-8docker-fail-rank{rank}'
export CCL_LOCAL_RANK=0
export CCL_LOCAL_SIZE=1
export CCL_ATL_TRANSPORT=ofi
export FI_PROVIDER=tcp
export CCL_ATL_SHM=0
export CCL_ZE_IPC_EXCHANGE=sockets

exec "${SCRIPT_DIR}/start.sh"
