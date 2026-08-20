# DP+EP scale-out 挂死：最小复现与结论

面向：在单机 8×BMG (Intel Arc Pro B70) + 4×CX7 的机器上，用互相隔离的容器强制走
scale-out 网络路径部署 vLLM XPU。

- 状态：**部分定位。** UT 里找到并复现了一个真实的 oneCCL 缺陷（每 communicator
  1GB 的 scale-out device buffer），但它**不是** vLLM DP4+EP4 挂死的直接原因 ——
  端到端仍然挂在 `profile_run`。
- 复现工具：`vllm/xpu/tools/dpep_ut.py` + `vllm/xpu/tools/run_dpep_ut.sh`
- 最后更新：2026-08-20

> **修订说明**：本文件的第一版结论（"根因是懒创建 communicator 的时机"）**是错的**，
> 已被下面第 2.2 节的消融实验推翻。原始对比 `late_pg` vs `pg_count` 有两个未受控
> 变量，不能归因到时机。

---

## 1. 问题

同样的 4 容器隔离拓扑（每容器 1 张卡 + 1 个 CX7 口 + 独立 netns/hostname）：

| 并行方式 | 脚本 | 结果 |
| --- | --- | --- |
| TP4 | `4Docker_4XPU_TP4_Ray/start_ray_tp4.sh` | 能 ready，推理正确 |
| TP4 + EP4 | 同上，`ENABLE_EP=1` | 能 ready，推理正确 |
| DP4 + EP4 | `8Docker_8XPU_DP8TP1EP8/start_scale_out.sh` | **挂死在 `profile_run`** |
| DP4 + EP4（scale-up 对照） | `8Docker_8XPU_DP8TP1EP8/start_scale_up.sh` | 能 ready |

DP 挂死的现象：权重加载正常完成（`Model loading took 16.38 GiB`），随后卡在
`profile_run`，其余 rank 在 `shm_broadcast` 上等到超时，`dmesg -T` 出现
`Engine reset: engine_class=ccs` —— GPU kernel 永不返回。

---

## 2. 结论

### 2.1 UT 找到的真实缺陷：每 communicator 1GB 的 scale-out device buffer

```
oneCCL: comm.cpp:896 get_scaleout_device_buf: EXCEPTION: malloc scaleout_device_buf failed
CCL_WARN| value of CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE changed to be 8388608 (default:1073741824)
```

**每个 oneCCL communicator 在走 scale-out `all_reduce` 时，都会独占一块 device 侧
staging buffer，默认 1 GiB。** communicator 一多就把显存吃光。

关键性质是它 **只发生在 all_reduce 上**：

| Stage | 内容 | NUM_GROUPS=40 |
| --- | --- | --- |
| `ar_many` | N 个 communicator，**只做 all_reduce** | **FAIL @ 第 30 个** |
| `ag_many` | N 个 communicator，只做等长 all_gather | PASS |
| `ar_many` + `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=8388608` | 同上，buffer 调到 8 MiB | **PASS** |

这也解释了为什么 scale-up 不受影响：`get_scaleout_device_buf` 只在跨节点（OFI）
路径才需要，scale-up 走 ZE IPC / shm 根本不分配它。

对 vLLM 的量级估算：DP4/TP1/EP4 会建 world / tp / pp / dp / ep 等约 6~8 个组，
若都走过 scale-out all_reduce，就是 **6~8 GiB 显存被 oneCCL 吃掉**，再加模型
16.38 GiB，在 32 GiB 的卡上配 `GPU_MEM_UTIL=0.75`（24 GiB）已经非常紧。

### 2.2 被推翻的第一版结论

第一版说根因是"在已有 communicator 正在通信时才创建新 communicator"，依据是：

```
STAGES=late_pg  NUM_GROUPS=40  -> FAIL @ 6~10
STAGES=pg_count NUM_GROUPS=40  -> PASS
```

但这两个 stage 差了 **两处**，不止建组时机：`late_pg` 还多做了 all_reduce。
一次只变一个因素的消融直接把结论翻了过来：

| Stage | 建组时机 | all_reduce | 结果 |
| --- | --- | --- | --- |
| `pg_count` | 预建 | 无 | PASS |
| `late_pg` | 交错 | 有 | FAIL @ 6~10 |
| `late_pg_noar` | 交错 | **无** | **PASS**（40 个全过） |
| `pg_count_ar` | 预建 | **有** | **FAIL @ 11** |

**建组时机无关，all_reduce 才是变量。** 失败点从 6 到 30 不等，取决于该 stage 里
其它 tensor 占了多少显存 —— 完全符合"显存耗尽"而非"某个 API 有 bug"。

### 2.3 但这还没解释 vLLM 的挂死

把修复灌进 `start_scale_out.sh` 后端到端验证：

- `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=8388608`（8 MiB）→ oneCCL 报
  `atl_ofi_comm.cpp:81 atl_ofi_comm: EXCEPTION: init transport failed`（调过头了）
- `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=134217728`（128 MiB）→ **回到原样**：
  权重加载完成，`profile_run` 挂死，dmesg `Engine reset: engine_class=ccs`

所以 2.1 的缺陷是真实的、值得修的，但 **不是 DP4+EP4 挂死的直接原因**。
UT 目前复现出的是 `malloc` 失败/异常，而 vLLM 的症状是 ccs 引擎 kernel hang，
**两者症状不同，UT 尚未复现出 vLLM 的那一种**。

---

## 3. 复现步骤

### 3.1 前置条件

- 宿主机 4 张可用 XPU（默认 card 1/3/5/7）和 4 个有 carrier 的 CX7 口。
- 镜像 `vllm-xpu:latest`（`IMAGE=` 可覆盖）。
- oneCCL patch：`/root/hlin76/vllm-xpu-patches/oneccl-2022.0.0-image-idempotent/libccl.so.1`
  （`PATCHED_CCL_LIB=` 可覆盖）。
- 需要 root（脚本要建 macvlan、进 netns）。

脚本会在开始时自动调用 `vllm/xpu/kill.sh` 清理上一轮容器并恢复物理网口 IP。

### 3.2 复现 scale-out device buffer 耗尽（约 3 分钟）

```bash
cd vllm/xpu/tools

# N 个 communicator 只做 all_reduce -> 第 30 个挂掉
STAGES=ar_many NUM_GROUPS=40 ITERS=3 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh
#   -> RESULT: FAIL
#   -> oneCCL: comm.cpp:896 get_scaleout_device_buf: malloc scaleout_device_buf failed

# 同样 40 个 communicator，改成 all_gather -> 全过（证明是 all_reduce 特有）
STAGES=ag_many NUM_GROUPS=40 ITERS=3 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh
#   -> RESULT: PASS

# 把 buffer 从默认 1GiB 调到 8MiB -> ar_many 40 个全过（证明就是这块 buffer）
CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=8388608 \
  STAGES=ar_many NUM_GROUPS=40 ITERS=3 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh
#   -> RESULT: PASS
```

### 3.3 复现"时机无关"的消融（约 5 分钟）

```bash
STAGES=late_pg_noar NUM_GROUPS=40 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh  # PASS
STAGES=pg_count_ar  NUM_GROUPS=40 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh  # FAIL @ 11
```

### 3.4 跑全部"应该通过"的阶段（回归基线，约 2 分钟）

```bash
STAGES=cpu_ar,dev_ar,ag_even,rs_even,ag_list,rs_list,ag_ragged,rs_ragged,moe_loop,dense_moe \
  ITERS=20 BASE_TOKENS=512 ./run_dpep_ut.sh
#   -> RESULT: PASS
```

### 3.5 复现 vLLM 端到端挂死（约 15 分钟）

```bash
cd vllm/xpu/8Docker_8XPU_DP8TP1EP8
DP_SIZE=4 CARDS="1 3 5 7" \
  NICS="ens809f0np0 ens808f0np0 enP1s910f0np0 enP1s911f0np0" \
  RANK_IPS="192.168.100.6/24 192.168.100.5/24 192.168.100.7/24 192.168.100.8/24" \
  MAX_MODEL_LEN=2048 MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=2048 \
  READY_TIMEOUT_S=900 ./start_scale_out.sh
#   -> ERROR: only 0/4 endpoints became ready within 900s
#   -> rank0 日志停在 "Model loading took 16.38 GiB"，之后 profile_run 无输出
#   -> dmesg -T | grep "Engine reset"  出现 engine_class=ccs
```

**注意**：改 `DP_SIZE` 时 `CARDS` / `NICS` / `RANK_IPS` 必须同时改，条数要一致。

### 3.6 怎么判定结果

脚本结尾会打印 verdict 块：

```
================ verdict ================
rank0: PASS (exit 0)
...
RESULT: PASS
```

**注意坑**：oneCCL 会在**完全正常**的运行里也刷
`|CCL_ERROR| atl_ofi.cpp:1245 prov_ep_handle_cq_err: fi_cq_readerr: err: 265`
（265 = `FI_ETRUNC`）。这是噪声，**不要**当成失败信号——排查过程中曾被它误导一次，
导致得出过一个错误结论。只认三样东西：UT 打印的 `FAIL <stage>` 行、缺少
`ALL PASS`、容器退出码。

挂死时，日志里最后一行 `BEGIN <stage>` 就指向出问题的那个 collective。
同时对照 `dmesg -T | grep -E "Engine reset|VM worker error|segfault"`。

日志落在 `/root/hlin76/vllm-xpu-logs/dpep-ut/rank*.log`（UT）和
`/root/hlin76/vllm-xpu-logs/8docker/rank*.log`（vLLM）。

---

## 4. UT 设计

`dpep_ut.py` 是裸 `torch.distributed`，**不加载 vLLM、不加载模型**，只复刻
`MoEPrepareAndFinalizeNaiveDPEPModular` 的调用链：

```
MoEPrepareAndFinalizeNaiveDPEPModular.prepare/finalize
  -> get_ep_group().dispatch()/combine()
    -> AgRsAll2AllManager.dispatch()/combine()
      -> XpuCommunicator.all_gatherv()/reduce_scatterv()
        -> dist.all_gather(不同 shape 的 list, input)      # DP ranks token 数不等时
           dist.reduce_scatter(output, 不同 shape 的 list)
```

外加每步 CPU 侧（gloo）的 num_tokens allreduce。

每个 collective 前后各打一行 `BEGIN` / `OK`，所以挂死能精确归因到某一个 op。
通过 `STAGES=` 选择要跑的阶段，`REPEATS=` 重复次数（会重建 process group）。

### 主要环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `MODE` | `scale_out` | `scale_out` = N 个隔离容器；`scale_up` = 单容器 host net/ipc/pid（对照） |
| `STAGES` | 全部 | 逗号分隔的阶段列表 |
| `WORLD_SIZE` | 4 | rank 数 |
| `NUM_GROUPS` | 8 | `pg_count` / `late_pg` / `ar_many` / `ag_many` 创建的 communicator 数 |
| `REPEATS` | 1 | 每个 stage 重复次数（建组的 stage 会重建组） |
| `ITERS` | 20 | 循环类 stage 的迭代数 |
| `BASE_TOKENS` | 64 | 每 rank 基础 token 数 |
| `SIZE_PATTERN` | `rotate` | token 数分布：`rotate` / `skew` / `zero` / `onehot` |
| `HIDDEN` | 2048 | hidden size |
| `TIMEOUT_S` | 600 | 容器内 `timeout` 秒数 |
| `PG_TIMEOUT_S` | 120 | process group 超时 |
| `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE` | 空（= oneCCL 默认 1 GiB） | 每 communicator 的 scale-out device buffer |
| `CARDS` / `NICS` / `RANK_IPS` | card 1/3/5/7 等 | 硬件映射，三者条数必须一致 |

---

## 5. 完整结果矩阵

所有测试均在 4 容器隔离拓扑、oneCCL over OFI(tcp) 下进行。

### 通过的（= 排除的假设）

| Stage | 配置 | 排除的假设 |
| --- | --- | --- |
| `cpu_ar` | — | gloo CPU 侧 num_tokens allreduce |
| `dev_ar` / `ag_even` / `rs_even` | — | 等长集合（TP 用的那些） |
| `ag_list` / `rs_list` | 等长 | list 版 API 本身 |
| `ag_ragged` / `rs_ragged` | 不等长 | 变长集合单次调用 |
| `moe_loop` | 100 轮 | 变长 dispatch/combine 循环 |
| `moe_loop` | `SIZE_PATTERN=skew`, 1024→4096 token/rank | 1:4 极端倾斜 |
| `moe_loop` | `SIZE_PATTERN=onehot` | 有 rank 是 0 token |
| `sub_*` | — | 集合跑在 `new_group()` 而非 default |
| `alt_default_sub` / `alt_sub_sub` | 30 轮 | 2 个组交替驱动 |
| `single_pg` | `REPEATS=20`，跑 3 次 | 单 communicator 上混合所有 op |
| `dense_moe` | 100 轮 | dense allreduce 与变长集合交织（单组） |
| `pg_count` | `NUM_GROUPS` 8→40，全部激活 | communicator 数量本身 |
| `late_pg_noar` | `NUM_GROUPS=40` | **建组时机**（交错建组但不 all_reduce） |
| `ag_many` | `NUM_GROUPS=40` | 多 communicator 上的 all_gather |

### 失败的

| Stage | 配置 | 结果 | 报错 |
| --- | --- | --- | --- |
| `ar_many` | `NUM_GROUPS=40` | FAIL @ 第 30 个 | `get_scaleout_device_buf: malloc scaleout_device_buf failed` |
| `pg_count_ar` | `NUM_GROUPS=40` | FAIL @ 第 11 个 | 同上 |
| `late_pg` | `NUM_GROUPS=40` | FAIL @ 第 6~10 个 | 同上 |
| `multi_pg` | `REPEATS=20`，跑 5 次 | 5/5 挂在 `#15` | `send_entry.hpp:109` / `recv_entry.hpp:63` `EXCEPTION: SEND/RECV entry failed`，rank0 SIGABRT，`libccl.so.1` segfault |

失败点数值不同（6 / 11 / 30）是因为各 stage 里其它 tensor 占的显存不同，
符合"显存被 1GiB×N 的 staging buffer 耗尽"这一解释。

---

## 6. 排查过程中确认的其他事实

这些是本次 scale-out 调试的副产品，记下来免得重复踩：

1. **Docker 默认 seccomp/apparmor 会让 xe 驱动偶发 VM bind 失败。**
   表现为 dmesg `xe <bdf>: [drm] VM worker error: -16`（EBUSY），Python 侧伪装成
   `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY(39)` / `OUT_OF_RESOURCES(40)` / `DEVICE_LOST(20)`，
   而卡上还空着 10+ GiB。必须加
   `--security-opt seccomp=unconfined --security-opt apparmor=unconfined`。
   **看到 OOM 一定先 `dmesg -T | tail` 确认是不是假的。**
2. **一个容器里放 2 张卡（2 个 worker 进程）几乎必然复现同一 VM bind 失败**，
   即使 seccomp 已放开。必须 1 卡/容器。
3. **async scheduling** 的输出拷贝走第二条 XPU stream，`gpu_model_runner.py`
   的 `wait_stream` 会 `Enqueue process failed`。用 `--no-async-scheduling` 关掉。
4. 以上都修好后，TP4/EP4 仍有约一半运行随机命中同样的 VM bind EBUSY。
   `PRIVILEGED=1` 能降低频率但不能根除。属驱动缺陷。
5. **Ray 在 XPU 上不设 `ZE_AFFINITY_MASK`**，设备靠 `local_rank` 选。
   Ray worker 的 cwd 默认是镜像 WORKDIR，若为 `/workspace/vllm` 会 import 到源码目录
   而非 site-packages wheel，导致 head 与 worker 代码不一致——启动前 `cd /`。
6. `CCL_ZE_ENABLE=0` 不可用：oneCCL 报 `ze_data was not initialized`。
7. `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE` 调太小（8 MiB）会让 oneCCL 直接
   `atl_ofi_comm: init transport failed`。128 MiB 可以正常初始化。
8. macvlan passthru 每个物理口只能有一个，上轮容器 netns 释放滞后会导致
   `RTNETLINK answers: Invalid argument`，脚本里已有 300 次 × 0.5s 重试。
9. **不要在脚本运行期间编辑该脚本文件**，bash 会读到损坏内容报语法错误。

---

## 7. 下一步

主线问题（DP4+EP4 的 ccs kernel hang）**仍未解决**。UT 目前复现的是显存耗尽类
异常，不是 kernel hang，所以还缺一步。

1. **拿到挂死时的调用栈**，这是目前最缺的证据。
   DP4 挂死后用 `py-spy dump --pid <worker pid>` 抓每个 rank 的栈，
   确认 `profile_run` 里到底停在哪个 collective。有了这个才能把 UT 对准。
2. 用 `CCL_SYCL_SCALEOUT_DEVICE_BUF_SIZE=134217728` 配合更低的
   `GPU_MEM_UTIL`（比如 0.5）再试，排除"显存紧张 + kernel hang"的叠加因素。
3. 试其它 all2all 后端：`ALL2ALL_BACKEND=naive`（开关已在
   `start_scale_out.sh` 里加好）。
4. 若能拿到一个 **dense 小模型**，跑 `ENABLE_EP=0` 的 DP4，即可判定是
   "DP 协调"还是"NaiveDPEP 变长集合"的问题。开关已加好，
   目前 `/shared/models` 只有 MoE 模型，不带 EP 每 rank 装不下。
5. 上游反馈：2.1 节的 1GiB/communicator staging buffer 是独立于主线的真实问题，
   最小复现是 `ar_many`，可以直接交给 oneCCL 团队。
6. 独立的遗留问题：xe 驱动的 VM bind EBUSY（见第 6 节第 1、4 条），
   需要单独跟驱动团队追。

---

## 8. 相关文件

| 路径 | 说明 |
| --- | --- |
| `vllm/xpu/tools/dpep_ut.py` | UT 本体，裸 torch.distributed |
| `vllm/xpu/tools/run_dpep_ut.sh` | 容器编排 + verdict 判定 |
| `vllm/xpu/kill.sh` | 统一清理容器并恢复物理网口 IP，**每次实验前后都要跑** |
| `vllm/xpu/4Docker_4XPU_TP4_Ray/start_ray_tp4.sh` | 唯一跑通跨容器 TP4 / TP4+EP4 的脚本 |
| `vllm/xpu/8Docker_8XPU_DP8TP1EP8/start_scale_out.sh` | 原始目标脚本（DP+EP），仍未跑通 |
| `vllm/xpu/8Docker_8XPU_DP8TP1EP8/start_scale_up.sh` | 已验证可用的对照基线 |
