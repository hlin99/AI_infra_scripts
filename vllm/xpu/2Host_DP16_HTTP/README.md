# Two-Host DP16 HTTP Load Balancer

This layout provides aggregate DP16 serving capacity without cross-host vLLM
collectives:

- Each host runs one local DP8/TP1/EP8 `InternalLB` instance on port `8000`.
- The local nginx container balances HTTP requests across both backends.
- The local host exposes virtual endpoints on ports `9000` through `9007`.

MoE all-to-all communication remains within each host. This intentionally
avoids cross-host oneCCL/EP communication.

## Prerequisites

- The same model path is available on both hosts.
- Docker and the `vllm-xpu:latest` image are available on both hosts.
- Both hosts can reach each other's port `8000`.
- Choose hostnames or resolvable DNS names for `LOCAL_HOST` and `REMOTE_HOST`.

## Start

Start the remote backend first:

```bash
cd vllm/xpu/1Docker_8XPU_DP8TP1EP8/internal_lb
./start.sh
```

Wait until the remote backend responds:

```bash
curl -f http://REMOTE_HOST:8000/health
```

Then start the local backend and HTTP load balancer:

```bash
cd vllm/xpu/2Host_DP16_HTTP
BACKENDS="LOCAL_HOST:8000 REMOTE_HOST:8000" ./start.sh
```

`start.sh` starts the local InternalLB itself, waits for the remote backend,
then starts nginx on ports `9000` through `9007`.

## Verify

```bash
for port in $(seq 9000 9007); do
    curl -f "http://localhost:${port}/health"
done
```

Send requests to any virtual endpoint, for example:

```bash
curl http://localhost:9000/v1/models
```

## Options

| Variable | Default | Description |
| --- | --- | --- |
| `BACKENDS` | Script default | Exactly two whitespace-separated `host:port` backend addresses. |
| `LB_BASE_PORT` | `9000` | First nginx virtual endpoint port. |
| `LB_PORT_COUNT` | `8` | Number of nginx virtual endpoint ports. |
| `SKIP_LOCAL` | `0` | Set to `1` when the local InternalLB is already running. |
| `REMOTE_TIMEOUT_S` | `1800` | Seconds to wait for the remote backend. |

## Stop

Run `vllm/xpu/kill.sh` on each host to stop its local vLLM and load-balancer
containers.
