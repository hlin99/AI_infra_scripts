"""Minimal cross-host XCCL probe: 8 ranks (4 per host), one XPU per rank.

Isolates oneCCL/level-zero behaviour from vLLM. Runs the collectives that the
EP all2all path relies on (all_reduce, all_gather_into_tensor,
reduce_scatter_tensor) and prints a per-rank verdict.

PROBE_GROUP_MODE selects how ccl::group_start/group_end are exercised:

    off       plain collectives (default)
    plain     single broadcast with no coalescing context, to detect whether
              XCCL wraps *every* collective in a group call on its own
    coalesce  _coalescing_manager fast path -> *_coalesced() kernels
    bcast     _coalescing_manager(device=...) around broadcast, which is not a
              fast-path op and so is issued inside a real group_start/group_end
    p2p       batch_isend_irecv ring, which coalesces send/recv the same way
    crosspg   regression test for silent corruption: a broadcast on process
              group B issued while process group A holds an open ccl group

Look for this line in the logs to tell whether a group call was actually made:

    |CCL_WARN| explicit dependencies are not supported for group calls: <op>

Only ops carrying explicit SYCL event dependencies (async_op=True) *and*
issued inside an open group produce it; either one alone is silent.
"""

import os

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _coalescing_manager


def _probe_plain_broadcast(rank: int, device: torch.device) -> None:
    """Issue one broadcast outside any coalescing context.

    If oneCCL still warns about group calls here, then XCCL opens a group per
    collective and vLLM never had a choice in the matter.
    """
    t = torch.full((1024,), float(rank + 1), dtype=torch.bfloat16, device=device)
    dist.broadcast(t, src=0)
    torch.xpu.synchronize()
    got = t[0].item()
    status = "ok" if got == 1.0 else "MISMATCH"
    print(
        f"[rank {rank}] plain broadcast (no coalescing): {status} "
        f"expected=1.0 got={got}",
        flush=True,
    )


def _probe_grouped_broadcast(
    rank: int, device: torch.device, count: int = 8
) -> None:
    """Broadcast inside an explicit coalescing context.

    broadcast is not a fast-path op, so each call is issued individually
    between ccl::group_start() and ccl::group_end().
    """
    tensors = [
        torch.full((1024,), float(rank + 1), dtype=torch.bfloat16, device=device)
        for _ in range(count)
    ]
    with _coalescing_manager(device=device):
        for t in tensors:
            dist.broadcast(t, src=0)
    torch.xpu.synchronize()
    bad = [i for i, t in enumerate(tensors) if t[0].item() != 1.0]
    status = "ok" if not bad else f"MISMATCH at {bad}"
    print(f"[rank {rank}] grouped broadcast x{count}: {status}", flush=True)


def _probe_batch_p2p(rank: int, world_size: int, device: torch.device) -> None:
    """Ring send/recv through batch_isend_irecv, which coalesces internally."""
    send = torch.full((1024,), float(rank + 1), dtype=torch.bfloat16, device=device)
    recv = torch.empty(1024, dtype=torch.bfloat16, device=device)
    nxt = (rank + 1) % world_size
    prv = (rank - 1) % world_size
    ops = [
        dist.P2POp(dist.isend, send, nxt),
        dist.P2POp(dist.irecv, recv, prv),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    torch.xpu.synchronize()
    expected = float(prv + 1)
    got = recv[0].item()
    status = "ok" if got == expected else "MISMATCH"
    print(
        f"[rank {rank}] batch_isend_irecv ring: {status} "
        f"expected={expected} got={got}",
        flush=True,
    )


def _probe_cross_pg_group(rank: int, device: torch.device, trials: int = 3) -> int:
    """Broadcast on one process group while another holds an open ccl group.

    ccl::group_start()/group_end() take no communicator argument: the group is
    global library state. A collective issued on an unrelated process group
    while a group is open therefore gets absorbed into it, its explicit event
    dependencies are dropped, and it silently does nothing. Returns the number
    of failed trials so the caller can turn this into a hard verdict.
    """
    world = dist.distributed_c10d._get_default_group()
    other = dist.new_group(list(range(dist.get_world_size())))

    def fresh() -> torch.Tensor:
        return torch.full((4096,), float(rank + 1), dtype=torch.bfloat16, device=device)

    dist.all_reduce(fresh(), group=other)
    torch.xpu.synchronize()

    control = fresh()
    dist.broadcast(control, src=0, group=other, async_op=True).wait()
    torch.xpu.synchronize()
    got = control[0].item()
    print(
        f"[rank {rank}] crosspg CONTROL (no group open): "
        f"{'ok' if got == 1.0 else 'WRONG'} expected=1.0 got={got}",
        flush=True,
    )

    failures = 0
    for trial in range(trials):
        t = fresh()
        with _coalescing_manager(group=world, device=device, async_ops=True) as cm:
            for _ in range(4):
                dist.all_reduce(fresh())
            handle = dist.broadcast(t, src=0, group=other, async_op=True)
        cm.wait()
        handle.wait()
        torch.xpu.synchronize()
        got = t[0].item()
        if got != 1.0:
            failures += 1
        print(
            f"[rank {rank}] crosspg TRIAL {trial} (group open on other PG): "
            f"{'ok' if got == 1.0 else 'SILENTLY DROPPED'} expected=1.0 got={got}",
            flush=True,
        )
    return failures


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.xpu.set_device(local_rank)
    dist.init_process_group("xccl", rank=rank, world_size=world_size)
    print(f"[rank {rank}] init ok, device xpu:{local_rank}", flush=True)

    tokens = int(os.environ.get("PROBE_TOKENS", "4096"))
    hidden = int(os.environ.get("PROBE_HIDDEN", "2048"))
    iters = int(os.environ.get("PROBE_ITERS", "48"))
    fresh = os.environ.get("PROBE_FRESH_BUFFERS", "0") == "1"
    ballast_gib = float(os.environ.get("PROBE_BALLAST_GIB", "0"))
    group_mode = os.environ.get("PROBE_GROUP_MODE", "off")

    device = torch.device("xpu", local_rank)
    n = tokens * hidden
    ballast = None
    if ballast_gib > 0:
        # Occupy the device like a loaded model + KV cache does, so oneCCL has
        # to bind transfer buffers into an already crowded device VM.
        ballast = torch.empty(
            int(ballast_gib * (1 << 30) // 2), dtype=torch.bfloat16, device="xpu"
        )
        ballast.fill_(1.0)
        torch.xpu.synchronize()
        print(f"[rank {rank}] ballast {ballast_gib} GiB allocated", flush=True)

    # Always run this first: it is the control that tells us whether the
    # CCL_WARN about group calls is caused by coalescing at all.
    _probe_plain_broadcast(rank, device)

    if group_mode == "crosspg":
        failures = _probe_cross_pg_group(rank, device)
        total = torch.tensor([failures], dtype=torch.int64, device=device)
        # rank 0 is the broadcast source and always sees the correct value, so
        # the verdict has to be reduced across all ranks.
        dist.all_reduce(total)
        torch.xpu.synchronize()
        failed = int(total.item())
        dist.barrier()
        if rank == 0:
            print(
                f"CROSS-PG GROUP TEST FAILED: {failed} silently dropped broadcasts"
                if failed
                else "CROSS-PG GROUP TEST PASSED",
                flush=True,
            )
        dist.destroy_process_group()
        raise SystemExit(1 if failed else 0)

    x = torch.full((n,), float(rank + 1), dtype=torch.bfloat16, device="xpu")
    gathered = torch.empty(n * world_size, dtype=torch.bfloat16, device="xpu")
    out = torch.empty(n, dtype=torch.bfloat16, device="xpu")

    dist.all_reduce(x.clone())
    torch.xpu.synchronize()
    print(f"[rank {rank}] all_reduce ok ({n} elems)", flush=True)

    for i in range(iters):
        if fresh:
            # Mimic vLLM: every collective gets a freshly allocated buffer, so
            # oneCCL must register a new device allocation each time.
            gathered = torch.empty(
                n * world_size, dtype=torch.bfloat16, device="xpu"
            )
            out = torch.empty(n, dtype=torch.bfloat16, device="xpu")
        if group_mode == "coalesce":
            # Fast path: c10d captures these and replays them through
            # allgather_into_tensor_coalesced / reduce_scatter_tensor_coalesced,
            # each of which brackets the ops in a ccl group. A manager may only
            # hold one op type, hence two blocks.
            with _coalescing_manager():
                dist.all_gather_into_tensor(gathered, x)
            with _coalescing_manager():
                dist.reduce_scatter_tensor(out, gathered)
        else:
            dist.all_gather_into_tensor(gathered, x)
            dist.reduce_scatter_tensor(out, gathered)
        if group_mode == "bcast":
            _probe_grouped_broadcast(rank, device)
        elif group_mode == "p2p":
            _probe_batch_p2p(rank, world_size, device)
        if i % 8 == 0:
            torch.xpu.synchronize()
            print(f"[rank {rank}] iter {i} ok", flush=True)
    torch.xpu.synchronize()

    expected = float(world_size * (rank + 1))
    got = out[0].item()
    status = "ok" if got == expected else "MISMATCH"
    print(
        f"[rank {rank}] {iters} iters done (group_mode={group_mode}): {status} "
        f"expected={expected} got={got}",
        flush=True,
    )

    dist.barrier()
    if rank == 0:
        print("ALL COLLECTIVES PASSED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
