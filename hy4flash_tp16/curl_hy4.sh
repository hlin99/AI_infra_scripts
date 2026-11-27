#!/usr/bin/env bash
set -euo pipefail

curl --noproxy '*' --fail-with-body --silent --show-error \
    --connect-timeout 5 --max-time 180 \
    http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "hy4",
        "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        "temperature": 0,
        "max_tokens": 32
    }'
printf '\n'
