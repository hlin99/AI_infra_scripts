#!/usr/bin/env bash
set -euo pipefail

base_url=http://127.0.0.1:8000
curl_args=(--noproxy '*' --fail-with-body --silent --show-error
    --connect-timeout 5 --max-time 180)

payload=$(
    curl "${curl_args[@]}" "$base_url/v1/models" |
        python3 -c '
import json
import sys

models = json.load(sys.stdin)["data"]
if not models:
    sys.exit("Error: /v1/models returned no models")
model = models[0]["id"]
if not isinstance(model, str) or not model:
    sys.exit("Error: /v1/models returned an invalid model ID")
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "What is 1 + 1?"}],
    "temperature": 0,
    "max_tokens": 32,
}))
'
)

curl "${curl_args[@]}" "$base_url/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "$payload"
printf '\n'
