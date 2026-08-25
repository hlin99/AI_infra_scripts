# XPU DP/TP external-LB benchmarks

Run all four 8-XPU topologies with expert parallelism, an xPyD aggregated
proxy, and `vllm bench serve`:

```bash
./run_all_dp_tp_benchmarks.sh
```

The matrix is:

| Topology | Model |
|---|---|
| DP8/TP1 | `/workspace/PowerMoE-3b` |
| DP4/TP2 | `/workspace/PowerMoE-3b` |
| DP2/TP4 | `/workspace/Qwen3-30B-A3B` |
| DP1/TP8 | `/workspace/Qwen3-30B-A3B` |

Results and a combined `summary.md` are written under `benchmark_results/`.
Logs are streamed to the terminal and saved in each run directory.

Set `VLLM_SOURCE_DIR` when the vLLM checkout is not `/workspace/vllm`.
Benchmark settings can be overridden with `BENCH_NUM_PROMPTS`,
`BENCH_INPUT_LEN`, `BENCH_OUTPUT_LEN`, and `BENCH_MAX_CONCURRENCY`.
