#!/usr/bin/env bash
set -euo pipefail

node_rank=${1:-}
if [[ $# -ne 1 || ( "$node_rank" != 0 && "$node_rank" != 1 ) ]]; then
    echo "Usage: $0 <node-rank: 0|1>" >&2
    echo "Rank 0: 10.239.11.67; rank 1: 10.239.11.213" >&2
    exit 2
fi

master_addr=${MASTER_ADDR:-10.239.11.67}
master_port=${MASTER_PORT:-29501}
if [[ "$node_rank" == 0 ]]; then
    local_ip=${LOCAL_IP:-10.239.11.67}
else
    local_ip=${LOCAL_IP:-10.239.11.213}
fi
model=${MODEL_DIR:-/mnt/disk3/hf_models/Qwen3-8B}
ccl=${CCL_LIB_DIR:-/workspace/oneccl-v2-build-20261126/install/lib}

source /opt/gfx-deps/env.sh

if [[ ! -d "$model" || ! -r "$model/config.json" ]]; then
    echo "Error: model directory is missing or unreadable: $model" >&2
    exit 1
fi
if [[ ! -r "$ccl/libccl_legacy.so" ]]; then
    echo "Error: oneCCL plugin is missing or unreadable: $ccl/libccl_legacy.so" >&2
    exit 1
fi

unset PYTHONPATH
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0,1}
export VLLM_PLUGINS=
export VLLM_HOST_IP="$local_ip"
export VLLM_XPU_ENABLE_XPU_GRAPH=1
export LD_LIBRARY_PATH="$ccl:${LD_LIBRARY_PATH:-}"
export CCL_PLUGIN="$ccl/libccl_legacy.so"

export FI_PROVIDER=verbs
export CCL_ATL_TRANSPORT=ofi
export CCL_ATL_SHM=0
export CCL_TOPO_ALGO=1
export CCL_ENABLE_SYCL_KERNELS=1
export CCL_ALLREDUCE=topo
export CCL_ALLGATHERV=topo
export CCL_REDUCE_SCATTER=topo
export CCL_SYCL_P2P_LEVEL=none
export CCL_SYCL_HOST_TASK_TYPE=eventless
export CCL_SYCL_OUTPUT_EVENT=0

node_args=()
if [[ "$node_rank" == 1 ]]; then
    node_args=(--headless)
fi

echo "Qwen3 TP2x2 (total TP4): rank=$node_rank local=$local_ip master=$master_addr:$master_port"

exec /opt/gfx-deps/venv/bin/python -I -m vllm.entrypoints.cli.main serve \
    "$model" \
    --served-model-name qwen3 \
    --host 127.0.0.1 --port 8000 \
    --distributed-executor-backend mp \
    --nnodes 2 \
    --node-rank "$node_rank" \
    --master-addr "$master_addr" \
    --master-port "$master_port" \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 1 \
    --attention-backend TRITON_ATTN \
    --gpu-memory-utilization 0.6 \
    --max-model-len 8192 \
    --max-num-seqs 128 \
    "${node_args[@]}"
