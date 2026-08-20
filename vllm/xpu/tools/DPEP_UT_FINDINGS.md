# DP+EP scale-out 挂死：最小复现与结论

面向：在单机 8×BMG (Intel Arc Pro B70) + 4×CX7 的机器上，用互相隔离的容器强制走
scale-out 网络路径部署 vLLM XPU。

- 状态：**根因已定位并可 100% 复现**；vLLM 侧修复未实施、未验证。
- 复现工具：`vllm/xpu/tools/dpep_ut.py` + `vllm/xpu/tools/run_dpep_ut.sh`
- 最后更新：2026-08-20

---

## 1. 问题

同样的 4 容器隔离拓扑（每容器 1 张卡 + 1 个 CX7 口 + 独立 netns/hostname）：

| 并行方式 | 脚本 | 结果 |
| --- | --- | --- |
| TP4 | `4Docker_4XPU_TP4_Ray/start_ray_tp4.sh` | 能 ready，推理正确 |
| TP4 + EP4 | 同上，`ENABLE_EP=1` | 能 ready，推理正确 |
| DP4 + EP4 | `8Docker_8XPU_DP8TP1EP8/start_scale_out.sh` | **挂死在 `profile_run`** |
| DP4 + EP4（scale-up 对照） | `8Docker_8XPU_DP8TP1EP8/start_scale_up.sh` | 能 ready |

DP 挂死时 `dmesg -T` 是 `Engine reset: engine_class=ccs` + Xe device coredump，
即 GPU kernel 永不返回——集合通信 device kernel 等不到数据的典型特征。

之前的 `tools/run_xccl_probe.sh` 已经证明 CX7 fabric 上 **等长** 集合
（`all_gather_into_tensor` / `reduce_scatter_tensor`，也就是 TP 用的那些）全部正常，
所以问题出在 DP+EP 额外做的事情上。

---

## 2. 结论（先说答案）

**变长（ragged）集合是无辜的。真凶是"在已有 communicator 正在收发数据时，
才去创建新的 oneCCL communicator 并立刻使用"。**

决定性的一对实验，除了建组时机外所有条件完全相同：

```bash
STAGES=pg_count NUM_GROUPS=40 ./run_dpep_ut.sh   # 先建好 40 个组，再全部跑变长集合 -> PASS
STAGES=late_pg  NUM_GROUPS=40 ./run_dpep_ut.sh   # 边通信边逐个建组，建完立刻用     -> 第 6~10 个组挂死
```

两者驱动的集合类型、消息大小、communicator 数量都一样。唯一差别是
`new_group()` 与已有流量是否交错。

**为什么这解释 vLLM 的现象：**

- vLLM 的 all2all manager（`AgRsAll2AllManager`）是 **懒构造** 的，EP communicator
  在第一次 forward（也就是 `profile_run`）才建起来，而此时 world/tp/dp group 已经
  在收发数据了 —— 正好是 `late_pg` 的场景。
- DP4/TP1/EP4 会创建 world / tp / pp / dp / ep / pcp 等约 6~8 个组，**正好落在
  `late_pg` 的失败区间（第 6~10 个）**。
- 纯 TP 在 init 阶段一次性建完所有组，之后不再新增 communicator，所以在同一套
  fabric 上完全正常。

---

## 3. 复现步骤

### 3.1 前置条件

- 宿主机 4 张可用 XPU（默认 card 1/3/5/7）和 4 个有 carrier 的 CX7 口。
- 镜像 `vllm-xpu:latest`（`IMAGE=` 可覆盖）。
- oneCCL patch：`/root/hlin76/vllm-xpu-patches/oneccl-2022.0.0-image-idempotent/libccl.so.1`
  （`PATCHED_CCL_LIB=` 可覆盖）。
- 需要 root（脚本要建 macvlan、进 netns）。

脚本会在开始时自动调用 `vllm/xpu/kill.sh` 清理上一轮容器并恢复物理网口 IP。

### 3.2 跑最小复现（约 4 分钟）

```bash
cd vllm/xpu/tools

# 挂死的那个：边通信边建组
STAGES=late_pg NUM_GROUPS=40 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh
#   -> RESULT: FAIL，rank0 exit 124（超时挂死）
#   -> 看 rank0.log 里 "late_pg built and used communicator N" 的最大 N，稳定落在 6~10

# 对照：同样 40 个组、同样的集合，但先建好再用
STAGES=pg_count NUM_GROUPS=40 BASE_TOKENS=1024 TIMEOUT_S=240 ./run_dpep_ut.sh
#   -> RESULT: PASS
```

### 3.3 跑全部"应该通过"的阶段（回归基线，约 2 分钟）

```bash
STAGES=cpu_ar,dev_ar,ag_even,rs_even,ag_list,rs_list,ag_ragged,rs_ragged,moe_loop,dense_moe \
  ITERS=20 BASE_TOKENS=512 ./run_dpep_ut.sh
#   -> RESULT: PASS
```

### 3.4 另一个确定性失败（可选，约 3 分钟）

```bash
STAGES=multi_pg REPEATS=20 ITERS=5 BASE_TOKENS=1024 ./run_dpep_ut.sh
#   -> 5/5 都失败，且全部卡在 multi_pg#15（REPEATS 每轮重建 2 个组，同一机理）
```

### 3.5 怎么判定结果

脚本结尾会打印 verdict 块：

```
================ verdict ================
rank0: PASS (exit 0)
...
RESULT: PASS
```

**注意坑**：oneCCL 会在**完全正常**的运行里也刷
`|CCL_ERROR| atl_ofi.cpp:1245 prov_ep_handle_cq_err: fi_cq_readerr: err: 265`
（265 = `FI_ETRUNC`）。这是噪声，**不要**当成失败信号——排查过程中曾被它误导一次。
只认三样东西：UT 打印的 `FAIL <stage>` 行、缺少 `ALL PASS`、容器退出码。

挂死时，日志里最后一行 `BEGIN <stage>` 就指向出问题的那个 collective。
同时对照 `dmesg -T | grep -E "Engine reset|VM worker error|segfault"`。

日志落在 `/root/hlin76/vllm-xpu-logs/dpep-ut/rank*.log`。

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
| `NUM_GROUPS` | 8 | `pg_count` / `late_pg` 创建的 communicator 数 |
| `REPEATS` | 1 | 每个 stage 重复次数（建组的 stage 会重建组） |
| `ITERS` | 20 | 循环类 stage 的迭代数 |
| `BASE_TOKENS` | 64 | 每 rank 基础 token 数 |
| `SIZE_PATTERN` | `rotate` | token 数分布：`rotate` / `skew` / `zero` / `onehot` |
| `HIDDEN` | 2048 | hidden size |
| `TIMEOUT_S` | 600 | 容器内 `timeout` 秒数 |
| `PG_TIMEOUT_S` | 120 | process group 超时 |
| `CARDS` / `NICS` / `RANK_IPS` | card 1/3/5/7 等 | 硬件映射，三者条数必须一致 |

---

## 5. 结果矩阵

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
| `sub_ar` / `sub_ag_even` / `sub_ag_ragged` / `sub_rs_ragged` | — | 集合跑在 `new_group()` 而非 default |
| `alt_default_sub` | 30 轮 | default group + 1 个子组交替 |
| `alt_sub_sub` | 30 轮 | 2 个子组交替 |
| `single_pg` | `REPEATS=20`，跑 3 次 | 单 communicator 上混合所有 op |
| `dense_moe` | 100 轮 | dense allreduce 与变长集合交织 |
| `pg_count` | `NUM_GROUPS=8/16/24/30/32/40`，全部激活 | communicator 数量上限 |

### 失败的

| Stage | 配置 | 结果 | 报错 |
| --- | --- | --- | --- |
| `late_pg` | `NUM_GROUPS=40` | **稳定挂死在第 6~10 个组** | exit 124 超时 |
| `multi_pg` | `REPEATS=20`，跑 5 次 | **5/5 确定性挂在 `#15`** | `send_entry.hpp:109` / `recv_entry.hpp:63` `EXCEPTION: SEND/RECV entry failed. atl_status: FAILURE`，rank0 SIGABRT (134)，其余 rank 超时 (124)，`libccl.so.1` segfault |

`multi_pg` 与 `late_pg` 是同一机理：`REPEATS` 让 `multi_pg` 每轮重建 2 个组，
到 `#15` 时累计 32 个，且都是在已有流量的情况下建的。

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
4. 以上都修好后，TP4/EP4 仍有约一半运行随机命中同样的 VM bind EBUSY，
   可发生在任意 H2D 拷贝。`PRIVILEGED=1` 能降低频率但不能根除。属驱动缺陷。
5. **Ray 在 XPU 上不设 `ZE_AFFINITY_MASK`**，设备靠 `local_rank` 选。
   Ray worker 的 cwd 默认是镜像 WORKDIR，若为 `/workspace/vllm` 会 import 到源码目录
   而非 site-packages wheel，导致 head 与 worker 代码不一致——启动前 `cd /`。
6. `CCL_ZE_ENABLE=0` 不可用：oneCCL 报 `ze_data was not initialized`。
7. macvlan passthru 每个物理口只能有一个，上轮容器 netns 释放滞后会导致
   `RTNETLINK answers: Invalid argument`，脚本里已有 300 次 × 0.5s 重试。
8. **不要在脚本运行期间编辑该脚本文件**，bash 会读到损坏内容报语法错误。

---

## 7. 下一步

1. **验证修复方向：预热 communicator。**
   在 vLLM 初始化阶段就把 ep/dp communicator 建好并跑一次 dummy collective，
   而不是等到 `profile_run` 懒构造。
   本 UT 已经证明"先建后用"这条路是通的（`pg_count` 40 组 PASS），
   所以这个改法在 UT 层面是已验证的。
   落地点：`vllm/distributed/device_communicators/base_device_communicator.py`
   的 `All2AllManagerBase` / `Cache.get_or_create`，以及
   `vllm/distributed/parallel_state.py` 里 EP group 的初始化。
2. 收敛 `late_pg` 的失败阈值：目前观察到 6/7/10 三个值，跑更多次拿分布，
   并试 `NUM_GROUPS` 小到 4/6 是否安全。
3. 试 oneCCL 参数是否能绕过：`CCL_ATL_TRANSPORT=mpi`、
   `CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0`、`FI_PROVIDER=verbs`。
4. 上游反馈：这是 oneCCL 2022.0.0 + libfabric tcp provider 上的缺陷，
   最小复现就是 `late_pg`，可以直接交给 oneCCL 团队。
5. 独立的遗留问题：xe 驱动的 VM bind EBUSY（见第 6 节第 1、4 条），
   与本文结论无关，需要单独跟驱动团队追。

---

## 8. 相关文件

| 路径 | 说明 |
| --- | --- |
| `vllm/xpu/tools/dpep_ut.py` | UT 本体，裸 torch.distributed |
| `vllm/xpu/tools/run_dpep_ut.sh` | 容器编排 + verdict 判定 |
| `vllm/xpu/tools/run_xccl_probe.sh` | 更早的 xccl 基准，只覆盖等长集合 |
| `vllm/xpu/kill.sh` | 统一清理容器并恢复物理网口 IP，**每次实验前后都要跑** |
| `vllm/xpu/4Docker_4XPU_TP4_Ray/start_ray_tp4.sh` | 唯一跑通跨容器 TP4 / TP4+EP4 的脚本 |
| `vllm/xpu/8Docker_8XPU_DP8TP1EP8/start_scale_out.sh` | 原始目标脚本（DP+EP），仍未跑通 |
| `vllm/xpu/8Docker_8XPU_DP8TP1EP8/start_scale_up.sh` | 已验证可用的对照基线 |
| `/root/hlin76/vllm-xpu-logs/dpep-ut/rank*.log` | UT 日志 |
