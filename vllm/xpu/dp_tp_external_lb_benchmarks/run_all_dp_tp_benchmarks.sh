#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
XPYD_BIN="${XPYD_BIN:-$ROOT_DIR/.venv/bin/xpyd}"
SUMMARY_PYTHON="${SUMMARY_PYTHON:-/opt/venv/bin/python}"
SUITE_ROOT="${SUITE_ROOT:-$ROOT_DIR/benchmark_results}"
SUITE_DIR="$SUITE_ROOT/all-topologies-$(date -u +%Y%m%dT%H%M%SZ)"

if [[ ! -x "$XPYD_BIN" ]]; then
  [[ -n "$UV_BIN" ]] || {
    echo "uv is required to install xpyd." >&2
    exit 1
  }
  if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
    "$UV_BIN" venv --python 3.12 "$ROOT_DIR/.venv"
  fi
  "$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" xpyd
fi

[[ -x "$SUMMARY_PYTHON" ]] || {
  echo "Python executable not found: $SUMMARY_PYTHON" >&2
  exit 1
}

mkdir -p "$SUITE_DIR"

scripts=(
  "run_dp8_tp1.sh"
  "run_dp4_tp2.sh"
  "run_dp2_tp4.sh"
  "run_dp1_tp8.sh"
)

for script in "${scripts[@]}"; do
  echo
  echo "===== Running $script ====="
  RUN_ROOT="$SUITE_DIR" "$ROOT_DIR/$script"
done

SUMMARY_PATH="$SUITE_DIR/summary.md"
"$SUMMARY_PYTHON" - "$SUITE_DIR" "$SUMMARY_PATH" <<'PY'
import json
import sys
from pathlib import Path

suite_dir = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
rows = []

for topology in ("dp8-tp1", "dp4-tp2", "dp2-tp4", "dp1-tp8"):
    matches = sorted(suite_dir.glob(f"{topology}-*/benchmark.json"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one benchmark result for {topology}, found {len(matches)}"
        )
    result = json.loads(matches[0].read_text())
    rows.append(
        (
            topology,
            result["model_id"],
            result["completed"],
            result["failed"],
            result["request_throughput"],
            result["output_throughput"],
            result["mean_ttft_ms"],
            result["mean_tpot_ms"],
        )
    )

lines = [
    "| Topology | Model | Success | Failed | Req/s | Output tok/s | Mean TTFT ms | Mean TPOT ms |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    topology, model, completed, failed, req_s, out_tok_s, ttft, tpot = row
    lines.append(
        f"| {topology} | {model} | {completed} | {failed} | {req_s:.2f} | "
        f"{out_tok_s:.2f} | {ttft:.2f} | {tpot:.2f} |"
    )

summary = "\n".join(lines) + "\n"
summary_path.write_text(summary)
print(summary)
PY

echo "All topology benchmarks completed. Results: $SUITE_DIR"
