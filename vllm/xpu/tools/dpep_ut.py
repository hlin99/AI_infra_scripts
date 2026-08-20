"""Minimal reproduction of the collective pattern vLLM uses for DP+EP.

RESULT (4 containers, 1 BMG card + 1 CX7 port each, oneCCL/OFI tcp):

  The ragged collectives are NOT the problem. What this UT does reproduce is a
  distinct oneCCL defect: every communicator that performs a scale-out
  all_reduce grabs its own device-side staging buffer, 1 GiB by default
  (CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=1073741824). Enough communicators and the
  card runs dry:

      oneCCL: comm.cpp:896 get_scaleout_device_buf: EXCEPTION:
              malloc scaleout_device_buf failed

    ar_many  NUM_GROUPS=40   N communicators, all_reduce only    FAIL @ 30
    ag_many  NUM_GROUPS=40   N communicators, all_gather only    PASS
    ar_many + CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=8388608          PASS

  CAUTION -- an earlier version of this file blamed the *timing* of communicator
  creation, based on `late_pg` failing while `pg_count` passed. Those two stages
  differed in two ways, not one: late_pg also did an all_reduce. Controlled
  ablation reversed the conclusion:

    pg_count       pre-built groups, no all_reduce      PASS
    late_pg        interleaved groups, all_reduce       FAIL @ 6-10
    late_pg_noar   interleaved groups, no all_reduce    PASS      <-- timing is fine
    pg_count_ar    pre-built groups, all_reduce         FAIL @ 11 <-- all_reduce is it

  Creation timing is irrelevant. The varying failure index (6 / 11 / 30) just
  tracks how much other memory each stage holds, which is what you'd expect from
  exhaustion rather than a broken API.

  This does NOT yet explain the vLLM hang. With the buffer capped at 128 MiB,
  DP4+EP4 still hangs in profile_run with dmesg reporting
  `Engine reset: engine_class=ccs` -- a stuck kernel, not an allocation failure.
  Symptoms differ; the UT has not reproduced vLLM's failure mode yet.

  Ruled out along the way, each with a passing stage:
    - ragged all_gather / reduce_scatter, incl. 0-token ranks   (moe_loop)
    - 1:4 skewed token counts at 4096 tokens/rank               (SIZE_PATTERN=skew)
    - ragged collectives on a new_group() rather than the default (sub_*)
    - alternating two or three communicators per iteration      (alt_*, single_pg)
    - dense all-reduce interleaved with ragged collectives      (dense_moe)
    - up to 40 live communicators, all of them active           (pg_count)
    - creating communicators while others carry traffic         (late_pg_noar)

  NOTE: `fi_cq_readerr: err: 265` (FI_ETRUNC) appears in oneCCL's log on runs
  that complete cleanly. It is noise. Judge a run by the `FAIL <stage>` line,
  by a missing `ALL PASS`, or by the container exit code -- run_dpep_ut.sh
  prints a verdict block that does this.

Background: `MoEPrepareAndFinalizeNaiveDPEPModular` calls
`get_ep_group().dispatch()/combine()`, which land in `AgRsAll2AllManager`, which
call `XpuCommunicator.all_gatherv()/reduce_scatterv()`. When the DP ranks
disagree on their token count those two degrade to the ragged torch APIs:

    dist.all_gather(list_of_differently_shaped_tensors, input)   # dispatch
    dist.reduce_scatter(output, list_of_differently_shaped_inputs)  # combine

plus a per-step CPU-side (gloo) allreduce of the local token count. This script
replays those calls stage by stage, printing a heartbeat before and after every
collective so a hang can be attributed to one specific op.

Stages:
  cpu_ar     gloo allreduce of the per-rank token count (DP metadata exchange)
  dev_ar     xccl allreduce, dense/TP-style control
  ag_even    all_gather_into_tensor, control (this is what TP uses)
  rs_even    reduce_scatter_tensor, control
  ag_list    dist.all_gather with an output *list*, equal sizes
  rs_list    dist.reduce_scatter with an input *list*, equal sizes
  ag_ragged  dist.all_gather with unequal sizes  <-- DP+EP dispatch
  rs_ragged  dist.reduce_scatter with unequal sizes  <-- DP+EP combine
  moe_loop   full dispatch/combine loop with sizes reshuffling every iteration
  sub_ar/sub_ag_even/sub_ag_ragged/sub_rs_ragged
             same collectives, but on a new_group() instead of the default
             communicator, which is what vLLM does for the ep/dp group
  multi_pg   dense all-reduce and ragged dispatch/combine driven on three
             overlapping communicators, the way DP4/TP1/EP4 does. Fails at
             repeat #15, because REPEATS rebuilds the groups each time.
  alt_default_sub / alt_sub_sub
             bisect multi_pg into "default group + one subgroup" and
             "two subgroups", to tell which pairing breaks
  single_pg  multi_pg's workload with every collective on one communicator;
             the control that isolates "several live communicators"
  pg_count   NUM_GROUPS communicators built up front and all driven; passes at
             40, which rules out the communicator count itself
  late_pg    communicators built one at a time *while* the existing ones are
             already exchanging data  <-- THE REPRO, hangs at 6-10 groups
  dense_moe  dense all-reduce interleaved with the ragged collectives on the
             default communicator; passes, so the interleaving is not it
"""

import datetime
import os
import sys
import time
from typing import Any

import torch
import torch.distributed as dist

RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
HIDDEN = int(os.environ.get("HIDDEN", 2048))
TOPK = int(os.environ.get("TOPK", 8))
ITERS = int(os.environ.get("ITERS", 20))
BASE_TOKENS = int(os.environ.get("BASE_TOKENS", 64))
TIMEOUT_S = int(os.environ.get("PG_TIMEOUT_S", 120))
DTYPE = getattr(torch, os.environ.get("DTYPE", "bfloat16"))
SIZE_PATTERN = os.environ.get("SIZE_PATTERN", "rotate")
# Failures in this area are intermittent, so every stage can be repeated. A
# stage that builds process groups rebuilds them on each repeat, which is what
# makes the "fresh communicator, first large message" window testable.
REPEATS = int(os.environ.get("REPEATS", 1))
NUM_GROUPS = int(os.environ.get("NUM_GROUPS", 8))
STAGES = os.environ.get(
    "STAGES",
    "cpu_ar,dev_ar,ag_even,rs_even,ag_list,rs_list,ag_ragged,rs_ragged,moe_loop,sub_ar,sub_ag_even,sub_ag_ragged,sub_rs_ragged,multi_pg,alt_default_sub,alt_sub_sub,single_pg,pg_count,late_pg,late_pg_noar,pg_count_ar,ar_many,ag_many,dense_moe",
).split(",")

_t0 = time.time()


def log(msg):
    print(f"[r{RANK} {time.time() - _t0:8.2f}s] {msg}", flush=True)


def enabled(stage):
    return stage in STAGES


def run(stage, fn):
    """Run one collective with begin/end markers so a hang points at a stage."""
    if not enabled(stage):
        log(f"SKIP  {stage}")
        return
    for attempt in range(REPEATS):
        tag = stage if REPEATS == 1 else f"{stage}#{attempt}"
        log(f"BEGIN {tag}")
        try:
            fn()
            torch.xpu.synchronize()
        except Exception as exc:  # noqa: BLE001 - we want the class name
            log(f"FAIL  {tag}: {type(exc).__name__}: {exc}")
            raise
        log(f"OK    {tag}")


def token_counts(iteration):
    """Per-rank token counts, mirroring the ragged batches DP ranks produce.

    SIZE_PATTERN picks how uneven the split is:
      rotate  BASE_TOKENS + a rank offset that rotates every iteration; the
              mild skew of DP ranks running similar batches.
      skew    rank r gets (r + 1) * BASE_TOKENS; a 1:N spread, what happens
              when one DP rank prefills while the others decode.
      zero    every rank but one contributes 0 tokens. vLLM hits this whenever
              a DP rank has nothing scheduled, and it is the only pattern that
              makes a peer's gather buffer empty.
      onehot  like zero, but the non-empty rank rotates each iteration.
    """
    if SIZE_PATTERN == "skew":
        return [(r + 1) * BASE_TOKENS for r in range(WORLD)]
    if SIZE_PATTERN == "zero":
        return [BASE_TOKENS if r == 0 else 0 for r in range(WORLD)]
    if SIZE_PATTERN == "onehot":
        live = iteration % WORLD
        return [BASE_TOKENS if r == live else 0 for r in range(WORLD)]
    return [BASE_TOKENS + ((r + iteration) % WORLD) * 8 for r in range(WORLD)]


def main():
    log(f"pattern={SIZE_PATTERN} world={WORLD} xpu_count={torch.xpu.device_count()} hidden={HIDDEN}")
    timeout = datetime.timedelta(seconds=TIMEOUT_S)
    dist.init_process_group(
        backend="xccl", rank=RANK, world_size=WORLD, timeout=timeout
    )
    torch.xpu.set_device(0)
    log("xccl process group ready")

    # vLLM keeps a parallel gloo group for the CPU-side DP metadata exchange.
    cpu_group = dist.new_group(backend="gloo", timeout=timeout)
    log("gloo process group ready")

    dev = "xpu"

    # --- CPU metadata exchange -------------------------------------------
    def _cpu_ar():
        t = torch.tensor([BASE_TOKENS + RANK], dtype=torch.int64)
        dist.all_reduce(t, group=cpu_group)
        log(f"  cpu allreduce -> {t.item()}")

    run("cpu_ar", _cpu_ar)

    # --- dense / TP-style controls ---------------------------------------
    run(
        "dev_ar",
        lambda: dist.all_reduce(
            torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        ),
    )

    def _ag_even():
        src = torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        out = torch.empty((BASE_TOKENS * WORLD, HIDDEN), dtype=DTYPE, device=dev)
        dist.all_gather_into_tensor(out, src)

    run("ag_even", _ag_even)

    def _rs_even():
        src = torch.full(
            (BASE_TOKENS * WORLD, HIDDEN), RANK + 1, dtype=DTYPE, device=dev
        )
        out = torch.empty((BASE_TOKENS, HIDDEN), dtype=DTYPE, device=dev)
        dist.reduce_scatter_tensor(out, src)

    run("rs_even", _rs_even)

    # --- list-based variants at equal sizes ------------------------------
    # Isolates "torch used the list API" from "the sizes were unequal".
    def _ag_list():
        src = torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        outs = [
            torch.empty((BASE_TOKENS, HIDDEN), dtype=DTYPE, device=dev)
            for _ in range(WORLD)
        ]
        dist.all_gather(outs, src)

    run("ag_list", _ag_list)

    def _rs_list():
        ins = [
            torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
            for _ in range(WORLD)
        ]
        out = torch.empty((BASE_TOKENS, HIDDEN), dtype=DTYPE, device=dev)
        dist.reduce_scatter(out, ins)

    run("rs_list", _rs_list)

    # --- the actual DP+EP path: ragged sizes ------------------------------
    sizes = token_counts(0)
    log(f"ragged sizes={sizes}")

    def _ag_ragged():
        # XpuCommunicator.all_gatherv(): every rank allocates one output buffer
        # per peer, each with that peer's own token count.
        src = torch.full((sizes[RANK], HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        outs = [
            torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in sizes
        ]
        dist.all_gather(outs, src)
        got = torch.cat(outs, dim=0)
        assert got.shape[0] == sum(sizes), got.shape

    run("ag_ragged", _ag_ragged)

    def _rs_ragged():
        # XpuCommunicator.reduce_scatterv(): the gathered buffer is split back
        # into per-rank chunks of unequal length.
        full = torch.full((sum(sizes), HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        ins = list(full.split(sizes, dim=0))
        out = torch.empty((sizes[RANK], HIDDEN), dtype=DTYPE, device=dev)
        dist.reduce_scatter(out, ins)

    run("rs_ragged", _rs_ragged)

    # --- full dispatch/combine loop --------------------------------------
    def _moe_loop():
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]

            # Every decode step first agrees on the token counts over gloo.
            meta = torch.tensor([n], dtype=torch.int64)
            dist.all_reduce(meta, group=cpu_group)

            hidden = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            topk_w = torch.randn((n, TOPK), dtype=torch.float32, device=dev)
            topk_id = torch.randint(0, 128, (n, TOPK), dtype=torch.int32, device=dev)

            # dispatch: all_gatherv over three tensors of different dtypes
            gathered = []
            for src in (hidden, topk_w, topk_id):
                outs = [
                    torch.empty(
                        (s,) + src.shape[1:], dtype=src.dtype, device=dev
                    )
                    for s in cur
                ]
                dist.all_gather(outs, src)
                gathered.append(torch.cat(outs, dim=0))

            # experts would run here; emulate with a cheap elementwise op
            expert_out = gathered[0] * 2.0

            # combine: reduce_scatterv back to the local token count
            ins = list(expert_out.split(cur, dim=0))
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, ins)
            torch.xpu.synchronize()
            if it % 5 == 0 or it == ITERS - 1:
                log(f"  moe_loop iter={it} sizes={cur} out={tuple(out.shape)}")

    run("moe_loop", _moe_loop)

    # --- subgroup communicators ------------------------------------------
    # The stages above all ran on the default (world) communicator. vLLM never
    # does: dispatch/combine run on the ep/dp group, which is a `new_group()`
    # even when it covers every rank. These stages bisect "ragged collective"
    # against "ragged collective on a non-default communicator".
    _subgroups: dict[str, Any] = {}

    def _subgroup(tag):
        if tag not in _subgroups:
            _subgroups[tag] = dist.new_group(
                ranks=list(range(WORLD)), backend="xccl", timeout=timeout
            )
            log(f"  built subgroup {tag}")
        return _subgroups[tag]

    def _sub_ar():
        pg = _subgroup("ar")
        dist.all_reduce(
            torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev),
            group=pg,
        )

    run("sub_ar", _sub_ar)

    def _sub_ag_even():
        pg = _subgroup("ag_even")
        src = torch.full((BASE_TOKENS, HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        out = torch.empty((BASE_TOKENS * WORLD, HIDDEN), dtype=DTYPE, device=dev)
        dist.all_gather_into_tensor(out, src, group=pg)

    run("sub_ag_even", _sub_ag_even)

    def _sub_ag_ragged():
        # The exact call MoEPrepareAndFinalizeNaiveDPEPModular makes: a ragged
        # all_gather on the ep group.
        pg = _subgroup("ag_ragged")
        src = torch.full((sizes[RANK], HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in sizes]
        dist.all_gather(outs, src, group=pg)

    run("sub_ag_ragged", _sub_ag_ragged)

    def _sub_rs_ragged():
        pg = _subgroup("rs_ragged")
        full = torch.full((sum(sizes), HIDDEN), RANK + 1, dtype=DTYPE, device=dev)
        out = torch.empty((sizes[RANK], HIDDEN), dtype=DTYPE, device=dev)
        dist.reduce_scatter(out, list(full.split(sizes, dim=0)), group=pg)

    run("sub_rs_ragged", _sub_rs_ragged)

    # --- overlapping communicators ---------------------------------------
    # DP4/TP1/EP4 builds several process groups that cover the *same* four
    # ranks (world, dp, ep) and alternates collectives between them within one
    # forward pass: the dense part all-reduces on the tp/world group while the
    # MoE part all-gathers on the dp/ep group. Pure TP only ever drives one of
    # them.
    def _multi_pg():
        ranks = list(range(WORLD))
        dp_pg = dist.new_group(ranks=ranks, backend="xccl", timeout=timeout)
        ep_pg = dist.new_group(ranks=ranks, backend="xccl", timeout=timeout)
        log("  built dp/ep groups over the same ranks")
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]

            meta = torch.tensor([n], dtype=torch.int64)
            dist.all_reduce(meta, group=cpu_group)

            # dense part -> default (world/tp) communicator
            dense = torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev)
            dist.all_reduce(dense)

            # MoE dispatch -> ep communicator
            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [
                torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur
            ]
            dist.all_gather(outs, src, group=ep_pg)
            full = torch.cat(outs, dim=0)

            # MoE combine -> dp communicator
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=dp_pg)
            torch.xpu.synchronize()
            if it % 5 == 0 or it == ITERS - 1:
                log(f"  multi_pg iter={it} sizes={cur}")

    run("multi_pg", _multi_pg)

    # Bisect multi_pg: is it "default + subgroup" or "subgroup + subgroup"?
    def _alt_default_sub():
        pg = dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
        log("  built one subgroup, alternating with the default group")
        for it in range(ITERS):
            cur = token_counts(it)
            dist.all_reduce(
                torch.full((BASE_TOKENS, HIDDEN), 1, dtype=DTYPE, device=dev)
            )
            src = torch.randn((cur[RANK], HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=pg)
            torch.xpu.synchronize()
            if it % 5 == 0 or it == ITERS - 1:
                log(f"  alt_default_sub iter={it} sizes={cur}")

    run("alt_default_sub", _alt_default_sub)

    def _alt_sub_sub():
        ranks = list(range(WORLD))
        a = dist.new_group(ranks=ranks, backend="xccl", timeout=timeout)
        b = dist.new_group(ranks=ranks, backend="xccl", timeout=timeout)
        log("  built two subgroups, alternating between them")
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]
            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=a)
            full = torch.cat(outs, dim=0)
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=b)
            torch.xpu.synchronize()
            if it % 5 == 0 or it == ITERS - 1:
                log(f"  alt_sub_sub iter={it} sizes={cur}")

    run("alt_sub_sub", _alt_sub_sub)

    # Control for multi_pg: the identical workload, but every collective on a
    # single communicator. If this survives the repeat count that multi_pg dies
    # at, the fault is in having several oneCCL communicators live at once
    # rather than in any individual collective.
    def _single_pg():
        pg = dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]

            meta = torch.tensor([n], dtype=torch.int64)
            dist.all_reduce(meta, group=cpu_group)

            dense = torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev)
            dist.all_reduce(dense, group=pg)

            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=pg)
            full = torch.cat(outs, dim=0)

            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=pg)
            torch.xpu.synchronize()

    run("single_pg", _single_pg)

    # Quantify the communicator count itself. multi_pg/single_pg only fail once
    # REPEATS has accumulated a couple of dozen groups, while moe_loop -- the
    # same ragged collectives on the default group, and no new_group() at all --
    # survives the same number of iterations. So build NUM_GROUPS communicators
    # up front, then drive the ragged loop on the last one, and bisect on
    # NUM_GROUPS. vLLM creates a fixed handful (world/tp/pp/dp/ep/pcp), so this
    # tells us how close DP+EP sits to the limit.
    def _pg_count():
        pgs = [
            dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
            for _ in range(NUM_GROUPS)
        ]
        log(f"  built {NUM_GROUPS} communicators")
        # Merely creating groups is cheap; oneCCL only materialises the OFI
        # endpoints on first use. multi_pg fails after ~32 groups have actually
        # carried traffic, so drive a collective on every one of them.
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]
            for idx, pg in enumerate(pgs):
                src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
                outs = [
                    torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur
                ]
                dist.all_gather(outs, src, group=pg)
                full = torch.cat(outs, dim=0)
                out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
                dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=pg)
                if it == 0:
                    torch.xpu.synchronize()
                    log(f"  activated communicator {idx + 1}/{NUM_GROUPS}")
            torch.xpu.synchronize()
            log(f"  pg_count iter={it} groups={NUM_GROUPS}")

    run("pg_count", _pg_count)

    # multi_pg is the only stage that fails, and it fails deterministically at
    # repeat #15 -- i.e. after ~32 groups. But pg_count with 40 groups, all of
    # them carrying traffic, passes. The remaining difference is *when* the
    # groups are built: pg_count builds them all up front, multi_pg interleaves
    # new_group() with collectives on communicators that are already live.
    # vLLM does the latter: the all2all manager is lazily constructed on the
    # first forward pass, so the ep communicator is created while world/tp are
    # already exchanging data -- which is exactly where DP+EP hangs.
    def _late_pg():
        pgs = []
        for round_idx in range(NUM_GROUPS):
            cur = token_counts(round_idx)
            n = cur[RANK]

            # traffic on the existing communicators first
            dist.all_reduce(
                torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev)
            )
            for pg in pgs:
                dist.all_reduce(
                    torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev),
                    group=pg,
                )

            # only now build the next one, and immediately drive it ragged
            pg = dist.new_group(
                ranks=list(range(WORLD)), backend="xccl", timeout=timeout
            )
            pgs.append(pg)
            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=pg)
            full = torch.cat(outs, dim=0)
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=pg)
            torch.xpu.synchronize()
            log(f"  late_pg built and used communicator {len(pgs)}")

    run("late_pg", _late_pg)

    # Ablation for late_pg vs pg_count. Those two differ in *two* ways, not one:
    # when the groups are built, and whether all-reduces are interleaved. These
    # stages vary one factor at a time.
    #   late_pg_noar: interleaved creation, no all-reduce
    #   pg_count_ar:  up-front creation, with the same all-reduce pattern
    def _late_pg_noar():
        pgs = []
        for round_idx in range(NUM_GROUPS):
            cur = token_counts(round_idx)
            n = cur[RANK]
            # existing communicators carry ragged traffic, not all-reduces
            for pg in pgs:
                src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
                outs = [
                    torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur
                ]
                dist.all_gather(outs, src, group=pg)

            pg = dist.new_group(
                ranks=list(range(WORLD)), backend="xccl", timeout=timeout
            )
            pgs.append(pg)
            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=pg)
            full = torch.cat(outs, dim=0)
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=pg)
            torch.xpu.synchronize()
            log(f"  late_pg_noar built and used communicator {len(pgs)}")

    run("late_pg_noar", _late_pg_noar)

    def _pg_count_ar():
        pgs = [
            dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
            for _ in range(NUM_GROUPS)
        ]
        log(f"  built {NUM_GROUPS} communicators up front")
        for round_idx in range(NUM_GROUPS):
            cur = token_counts(round_idx)
            n = cur[RANK]

            # same all-reduce pattern late_pg uses, over the groups that would
            # have existed by this round
            dist.all_reduce(
                torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev)
            )
            for pg in pgs[:round_idx]:
                dist.all_reduce(
                    torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev),
                    group=pg,
                )

            pg = pgs[round_idx]
            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src, group=pg)
            full = torch.cat(outs, dim=0)
            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)), group=pg)
            torch.xpu.synchronize()
            log(f"  pg_count_ar used communicator {round_idx + 1}")

    run("pg_count_ar", _pg_count_ar)

    # The ablation above flipped the conclusion: late_pg_noar (interleaved
    # creation, no all-reduce) passes at 40 groups, while pg_count_ar (all
    # groups built up front, all-reduces interleaved) hangs at 11. So creation
    # timing is irrelevant and the all-reduce matters. But dense_moe and
    # single_pg both all-reduce happily -- on a single communicator. This stage
    # strips everything else away: N communicators, nothing but all-reduce.
    def _ar_many():
        pgs = [
            dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
            for _ in range(NUM_GROUPS)
        ]
        log(f"  built {NUM_GROUPS} communicators up front")
        for it in range(ITERS):
            for idx, pg in enumerate(pgs):
                dist.all_reduce(
                    torch.randn((BASE_TOKENS, HIDDEN), dtype=DTYPE, device=dev),
                    group=pg,
                )
                if it == 0:
                    torch.xpu.synchronize()
                    log(f"  all-reduced on communicator {idx + 1}/{NUM_GROUPS}")
            torch.xpu.synchronize()
            log(f"  ar_many iter={it}")

    run("ar_many", _ar_many)

    # Control for ar_many: same N communicators, same message size, but an
    # even all_gather instead of an all-reduce. Tells us whether the fault is
    # specific to all-reduce or applies to any collective spread over many
    # communicators.
    def _ag_many():
        pgs = [
            dist.new_group(ranks=list(range(WORLD)), backend="xccl", timeout=timeout)
            for _ in range(NUM_GROUPS)
        ]
        log(f"  built {NUM_GROUPS} communicators up front")
        for it in range(ITERS):
            for idx, pg in enumerate(pgs):
                src = torch.randn((BASE_TOKENS, HIDDEN), dtype=DTYPE, device=dev)
                out = torch.empty(
                    (BASE_TOKENS * WORLD, HIDDEN), dtype=DTYPE, device=dev
                )
                dist.all_gather_into_tensor(out, src, group=pg)
                if it == 0:
                    torch.xpu.synchronize()
                    log(f"  all-gathered on communicator {idx + 1}/{NUM_GROUPS}")
            torch.xpu.synchronize()
            log(f"  ag_many iter={it}")

    run("ag_many", _ag_many)

    # Final bisect. moe_loop (ragged all_gather + reduce_scatter, default group,
    # 100 iterations) passes; single_pg fails at the same volume. Communicator
    # count is ruled out by pg_count. The one op single_pg adds is the dense
    # all-reduce interleaved with the ragged collectives -- exactly what a DP+EP
    # decoder layer does (attention/dense all-reduce, then MoE dispatch/combine)
    # and exactly what pure TP never does, because TP has no ragged collective
    # to interleave with. Run that combination alone.
    def _dense_moe():
        for it in range(ITERS):
            cur = token_counts(it)
            n = cur[RANK]

            dense = torch.randn((max(n, 1), HIDDEN), dtype=DTYPE, device=dev)
            dist.all_reduce(dense)

            src = torch.randn((n, HIDDEN), dtype=DTYPE, device=dev)
            outs = [torch.empty((s, HIDDEN), dtype=DTYPE, device=dev) for s in cur]
            dist.all_gather(outs, src)
            full = torch.cat(outs, dim=0)

            out = torch.empty((n, HIDDEN), dtype=DTYPE, device=dev)
            dist.reduce_scatter(out, list(full.split(cur, dim=0)))
            torch.xpu.synchronize()
            if it % 10 == 0 or it == ITERS - 1:
                log(f"  dense_moe iter={it} sizes={cur}")

    run("dense_moe", _dense_moe)

    log("ALL PASS")
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
