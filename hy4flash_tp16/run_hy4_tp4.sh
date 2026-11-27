#!/usr/bin/env bash
set -euo pipefail
mode=${1:-scaleup}
if [[ $# -gt 1 || ( "$mode" != scaleup && "$mode" != scaleout ) ]]; then
    echo "Usage: $0 [scaleup|scaleout]" >&2
    exit 2
fi

source /opt/gfx-deps/env.sh

unset PYTHONPATH
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0,1,2,3}
export VLLM_PLUGINS=

export VLLM_XPU_ENABLE_XPU_GRAPH=1

ccl=/workspace/oneccl-v2-build-20261126/install/lib
export LD_LIBRARY_PATH="$ccl:$LD_LIBRARY_PATH"
export CCL_PLUGIN="$ccl/libccl_legacy.so"

if [[ "$mode" == scaleout ]]; then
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
else
    unset FI_PROVIDER CCL_ATL_TRANSPORT CCL_ATL_SHM CCL_TOPO_ALGO \
        CCL_ENABLE_SYCL_KERNELS CCL_ALLREDUCE CCL_ALLGATHERV CCL_REDUCE_SCATTER \
        CCL_SYCL_P2P_LEVEL CCL_SYCL_HOST_TASK_TYPE CCL_SYCL_OUTPUT_EVENT
fi

echo "HY4 TP4: $mode"

MODEL=/mnt/disk3/hf_models/Hy4-preview-FP8-20L
MODEL=/mnt/disk3/hf_models/Qwen3-8B

attention_args=()
model_name=${MODEL##*/}
if [[ "${model_name,,}" == qwen* ]]; then
    attention_args=(--attention-backend TRITON_ATTN)
fi

exec /opt/gfx-deps/venv/bin/python -I -m vllm.entrypoints.cli.main serve \
    "$MODEL" \
    "${attention_args[@]}" \
    --served-model-name hy4 \
    --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.6 \
    --max-model-len 8192 \
    --max-num-seqs 128
