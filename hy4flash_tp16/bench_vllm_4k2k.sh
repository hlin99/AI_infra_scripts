#!/usr/bin/env bash
set -euo pipefail

source /opt/gfx-deps/env.sh
unset PYTHONPATH
export VLLM_PLUGINS=

base_url=${BASE_URL:-http://127.0.0.1:8000}
input_len=4096
output_len=2048

curl --noproxy '*' --fail-with-body --silent --show-error \
    --connect-timeout 5 --max-time 10 "${base_url%/}/v1/models" |
    python3 -c '
import json
import sys

models = json.load(sys.stdin)["data"]
if not models:
    sys.exit("Error: /v1/models returned no models")
model = models[0]
model_id = model["id"]
limit = model.get("max_model_len")
if not isinstance(limit, int) or limit <= 0:
    sys.exit("Error: /v1/models returned no valid max_model_len")
required = int(sys.argv[1]) + int(sys.argv[2])
if limit < required:
    sys.exit(
        f"Error: model {model_id} allows {limit} tokens, but this benchmark "
        f"requires {required}. Restart both nodes with --max-model-len {required} "
        "or greater before benchmarking."
    )
print(f"Benchmark model: {model_id}; context limit: {limit}")
' "$input_len" "$output_len"

exec /opt/gfx-deps/venv/bin/python -I -m vllm.entrypoints.cli.main bench serve \
    --base-url "$base_url" \
    --backend openai \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len "$input_len" \
    --random-output-len "$output_len" \
    --random-range-ratio 0 \
    --num-warmups 1 \
    --num-prompts 1 \
    --max-concurrency 64 \
    --request-rate inf \
    --ignore-eos
