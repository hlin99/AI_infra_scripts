# vLLM XPU 多实例 / 多机 DP 部署 —— 进展与状态

> 最后更新:2026-08-19(第二轮验证)
> 机器:test3 (10.239.44.112) / test4 (10.239.11.159),各 8 张 Intel XPU(BMG)
> 模型:`/shared/models/Qwen3-30B-A3B` (MoE)
> vLLM 版本:`0.1.dev20092+g49b688974`,宿主仓库 `/root/hlin76/vllm`

---

## 1. 目标

原始需求:**DP8 / TP1 / EP8,8 个 DP rank,8 个独立 vLLM server(8 个 endpoint)**。

对照组:`start_native_dp8.sh` 能跑通 DP8,但只有 **1 个 endpoint**(internal LB),不满足需求。

---

## 2. 结论速览

| 方案 | 状态 |
|---|---|
| **单机 external LB(8 进程 / 8 endpoint)** | ✅ **已跑通(2026-08-19)** —— 需挂载宿主仓库的 `xpu_worker.py` 修复,详见 §0 |
| 单机 internal LB(`start_native_dp8.sh`,1 endpoint) | ✅ 可用,但**启动期**仍会随机静默挂起,需重试 |
| 单机 DP4 / EP4(test4,card1-4) | ✅ 稳定可用,输出正确,健康基线,详见 §5.1 |
| 机内 EP + HTTP 跨机负载均衡(方案 A) | ✅ 已验证,详见 §6 |
| **双机 internal DP8(每机 4 rank,1 endpoint)** | ❌ **不可用** —— 跨机 EP all2all 触发 `xe` 驱动崩溃,详见 §5 |
| `--data-parallel-multi-port-external-lb` | ⏳ 未测,§0 修复后风险评估需重做,详见 §6.1 |

---

## 0. ✅ 最终方案:单机 external LB,8 卡 8 endpoint(推荐)

**这就是最初的需求,已经完全达成。**

### 根因(推翻了 §3 的旧结论)

镜像里烘焙的 `xpu_worker.py` **缺少 external LB 的设备分配逻辑**:

- external LB 每个进程带 `--data-parallel-size-local 1`,
  `core.py:1284` 把 `data_parallel_rank_local = local_dp_rank = 0`;
- 镜像版 `XPUWorker.init_device()` 取 `dp_local_rank = data_parallel_rank_local = 0`
  ——因为它**不是 `None`**,所以不会回退到 `data_parallel_index`;
- 于是 `self.local_rank += 0`,**8 个进程全部选中 `xpu:0`**。

8 个 30B 实例挤在同一张 32GB 卡上,驱动被打死、整机需要重启也就不奇怪了。
§3 里"oneCCL 拓扑退化 / 驱动死锁"的推测是**错的**,那只是表象。

### 修复

宿主仓库 `/root/hlin76/vllm` 的 `vllm/v1/worker/xpu_worker.py` 已有改动
(`git status` 显示 `M`,**未提交**),思路正是"全设备可见 + 进程自己算卡号":

```python
if parallel_config.data_parallel_external_lb:
    global_offset = parallel_config.data_parallel_index * tp_pp_world_size
    if self.local_rank + global_offset < visible_device_count:
        dp_local_rank = parallel_config.data_parallel_index
```

关键在于**不收窄 `ZE_AFFINITY_MASK`**:8 张卡对每个进程都可见,oneCCL 因此能看到
完整拓扑;每个进程只是用自己的**全局 DP rank** 去 `torch.xpu.set_device()`。
这与 NCCL 的做法等价(见 §0.1)。

**这个补丁此前从未真正生效过**——容器加载的是镜像 site-packages,
宿主仓库的改动根本没进容器,所以 §3 是在没有修复的情况下测的。
`ExternalLB_Patched/start.sh` 用 docker mount 把它覆盖进去。

### 验证结果(2026-08-19,test3 单机)

| 项目 | DP4 / 4 卡 | DP8 / 8 卡 |
|---|---|---|
| 全部 rank `Application startup complete` | ✅ 4/4 | ✅ 8/8 |
| 各卡显存(`xpu-smi`) | ✅ 23.0/23.0/23.0/23.7 GB | ✅ 22.1 GB × 7 + 23.5 GB |
| 每个 endpoint 单独核对输出 | ✅ 4/4 `Tokyo` | ✅ 8/8 `Tokyo` |
| 并发压测(逐条核对算术答案) | ✅ 32/32、128/128 | ✅ 64/64、**256/256** |
| 压测耗时 | 128 并发 5.1s | 256 并发 9.3s |
| 压测后 dmesg | ✅ 无新报错 | ✅ 无新报错 |

显存均匀分布是**卡号真的分开了**的硬证据(修复前应当是 1 张卡爆掉、其余 7 张空闲)。

### 用法

```bash
cd ExternalLB_Patched
./start.sh                                  # DP4,xpu:0-3,端口 8000-8003
DP_SIZE=8 CARDS="1 2 3 4 5 6 7 8" ./start.sh # DP8,xpu:0-7,端口 8000-8007
```

### 待办

- [ ] 把 `xpu_worker.py` 的改动**提交并重新构建镜像**,消除 mount 依赖。
- [ ] 该修复应当推给上游 vLLM:CUDA 靠收窄 `CUDA_VISIBLE_DEVICES` 解决,
      XPU 不能这么做,需要走 `data_parallel_index` 这条路。

### §0.1 为什么 CUDA 能收窄可见设备而 XPU 不能

NCCL 是「1 进程 : 1 GPU」模型,**从不枚举本机所有 GPU**:

- 建连靠带外 bootstrap(`ncclUniqueId` → TCP),各 rank 在这个通道上
  **互相告知**自己那张卡的 PCI busId;
- 拓扑路径从 **sysfs** 读,而 sysfs 不受 `CUDA_VISIBLE_DEVICES` 影响;
- 同机数据搬运走 **CUDA IPC**:对端 `cudaIpcOpenMemHandle` 只是把远端显存
  映射进自己的地址空间,**从未 open 过那张不可见的 GPU**。

所以 CUDA 上每进程只给一张卡完全没问题。而 oneCCL 在被 `ZE_AFFINITY_MASK`
收窄后无法正确重建全局视图(§3 里的
`comm_dev_uuids size 8, node_dev_uuids size 1`),因此 XPU 上**必须保持全设备可见**,
由应用层自己决定用哪张卡。

---

## 3. 单机 external LB 排障记录(⚠️ 本节结论已被 §0 推翻,保留作过程记录)

> **重要**:本节记录的是**未打设备分配补丁**时的现象。当时把失败归因于
> "oneCCL 拓扑退化 / 驱动死锁",现已证明真实原因是
> **8 个进程全部落在 `xpu:0`**(详见 §0)。补丁生效后本方案完全可用。
> 阅读下文时请注意这一点。

脚本:`1Docker_8GPU_DP8TP1EP8/start_external_lb_inside_docker.sh`

### Bug 1 —— 环境变量冲突(✅ 已修复)

`start_reference_style_inside_docker.sh` export 了 `RANK` / `LOCAL_RANK` /
`WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT`,与 vLLM 的 DP 引导冲突。

- 现象:rank0 前端从不绑定 `--data-parallel-rpc-port 6300`,rank1-7 在
  `core.py startup_handshake` 处 5 分钟超时。
- 修复:启动时用 `env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT`。
- 结果:**8/8 server 成功启动**在 8000-8007。

### Bug 2 —— 设备可见性 / oneCCL 拓扑(❌ 未解决)

`ZE_AFFINITY_MASK=<rank>` 让每个进程只枚举到 1 个 device,却要建 8-rank 通信域。

```
|CCL_WARN| comm_dev_uuids is not sub-vector of node_dev_uuids,
          comm_dev_uuids size 8, node_dev_uuids size 1
```

oneCCL 只发 WARN 就退回保守路径,所以**启动 100% 成功、推理 100% 挂**:
启动期的对称集合(allgather/allreduce)在退化路径下仍算得对,
真实推理的 group call 引入跨进程事件依赖后立刻死锁。

### 已排除的尝试

| 尝试 | 结果 |
|---|---|
| `--no-async-scheduling` | 启动阶段就死锁,更糟 |
| `CCL_ZE_ENABLE=0` | `ze_data was not initialized`,XPU 强依赖 |
| `CCL_ZE_DEPS_SYNC=1` | 1.4s 返回但**输出乱码**(数据损坏),仍有 rank 超时 |
| `CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0` | 启动 OK,推理仍死锁 |
| `ZE_AFFINITY_MASK` 轮转(如 `1,0,2,3`) | **确定性触发内核 oops**,见下 |
| 完全移除 `ZE_AFFINITY_MASK` | Worker 卡在 `xe_wait_user_fence_ioctl`,0/4 启动 |
| 改 vLLM 代码(见 §4)+ 无 mask | 仍 0/4,Worker 进 D 状态 |

### ⚠️ 内核级风险

`ZE_AFFINITY_MASK` 设为非自然顺序排列会必现:

```
BUG: kernel NULL pointer dereference at xe_evict_flags+0xf8/0x140 [xe]
```

后果:进程卡 **D 状态**(SIGKILL 无效)、`xpu-smi` 无响应、`xe` 模块引用计数不归零、
`rmmod` 不可行 —— **只能重启整机**。已复现多次,本次调试共重启 2 次。

排查手法备忘:

```bash
ps -eo pid,stat,comm --no-headers | awk '$2 ~ /^D/'   # 找 D 状态
cat /proc/<pid>/stack                                  # 看卡在哪个 ioctl
dmesg -T | grep -iE 'BUG:|oops|xe_evict'
```

注:D 状态有时会在数分钟后自行清除(GPU fence 超时回收),
先等待再决定是否重启。

---

## 4. vLLM 代码补丁(已应用于宿主仓库,未提交)

文件:`/root/hlin76/vllm/vllm/v1/worker/xpu_worker.py` → `init_device()`

**问题**:external LB 模式下,`launch_core_engines` 里
`local_start_index=local_start_index or 0`,导致每个进程的
`data_parallel_rank_local` 都是 **0**,于是 `xpu_worker` 给所有 rank 都算出
`xpu:0` —— 4 个进程挤在同一张卡上。

**补丁**:external LB 且所有设备可见时,改用全局 `data_parallel_index` 选卡。

```python
if parallel_config.data_parallel_external_lb:
    global_offset = parallel_config.data_parallel_index * tp_pp_world_size
    if self.local_rank + global_offset < visible_device_count:
        dp_local_rank = parallel_config.data_parallel_index
```

**效果**:设备分配确实修对了(`narrow device affinity` 警告归零,
各 rank 分到不同卡),但推理/启动仍卡在 `xe_wait_user_fence_ioctl`,
说明**瓶颈在驱动层而非 vLLM**。

> 注:该补丁只影响 `data_parallel_external_lb` 分支,对 internal / hybrid DP
> 完全惰性,保留无害。CUDA 侧 `gpu_worker.py` 逻辑相同,说明 vLLM 的 external LB
> 设计本就依赖每进程设 `CUDA_VISIBLE_DEVICES`(XPU 对应 `ZE_AFFINITY_MASK`),
> 而 XPU 上收窄 mask 会破坏 oneCCL 拓扑 —— 两头堵,这是架构性冲突。

---

## 5. 双机 internal DP8(已验证:可跑通但不稳定)

脚本:`2Host_DP8TP1EP8/start_node.sh`(**本次新建**)

拓扑:DP8 / TP1 / EP8,每机 4 个 DP rank,**node0 提供唯一 HTTP endpoint**,
node1 `--headless` 只贡献引擎。

```bash
# node0 = test3,ranks 0-3,serves :8000
cd 2Host_DP8TP1EP8 && NODE_RANK=0 DP_ADDRESS=192.168.100.1 ./start_node.sh

# node1 = test4,ranks 4-7,headless
NODE_RANK=1 DP_ADDRESS=192.168.100.1 /root/start_dp8_node.sh
```

### 关键设计点(踩过的坑)

1. **head 节点绝不能传 `--data-parallel-start-rank`**
   非 headless 节点传了会被 `arg_utils.py:2164` 推断成 **hybrid LB** 而非 internal LB。
   脚本里只有 `NODE_RANK=1` 才加 `--headless --data-parallel-start-rank 4`。

2. **`CCL_ZE_IPC_EXCHANGE=pidfd`,不要用 `drmfd`**
   容器内只挂载了部分 `/dev/dri` 节点,`drmfd` 会报
   `ze_fd_manager.cpp:144 init_device_fds: opendir failed`,导致 node1 全部 Worker 启动失败。

3. **不设 `ZE_AFFINITY_MASK`**
   容器已通过 `--device` 限定为自己那 4 张卡,再收窄 mask 会重蹈 §3 的覆辙。

4. **跨机网络**:两机共享 `192.168.100.0/24` 高速网段
   (test3: .1-.4 / test4: .5-.8,四张网卡全通)。
   `GLOO_SOCKET_IFNAME=ens809f0np0`(两机同名),`FI_PROVIDER=tcp`。

### 当前状态(2026-08-19 已完成一轮完整验证)

| 项 | 结果 |
|---|---|
| 8/8 引擎就绪 + `Application startup complete` ×8 | ✅ 达成过一次(配置见下) |
| 单次 curl 推理 | ✅ 输出正确:`" Paris. The capital of the United Kingdom is London..."`,`system_fingerprint` 含 `dp8-ep` |
| 24 并发请求压测 | ❌ **必崩**,全部 500,引擎组集体退出 |
| 重复启动稳定性 | ❌ 4 次尝试仅 1 次成功,其余卡死或崩溃在 `profile_run` |

**唯一成功过的配置**(其余参数同脚本默认):

```bash
MAX_NUM_BATCHED_TOKENS=2048 MAX_MODEL_LEN=2048 GPU_MEMORY_UTILIZATION=0.6 \
  NODE_RANK=0 DP_ADDRESS=192.168.100.1 ./start_node.sh
```

原始的 `4096 / 4096 / 0.75` 配置 **2/2 必失败**;降到 `2048 / 2048 / 0.6` 后成功过一次,
但后续用同一配置重试仍会失败 —— 所以**降低显存占用只是提高了成功率,不是修复**。

### §5.1 单机 DP4 / EP4 基线(健康对照)

test4 上仅用 card1-4 起 `--data-parallel-size 4 --enable-expert-parallel`:
4 个 ApiServer 全部 `Application startup complete`,curl 输出 `" Paris..."` 正确,
零 `Enqueue` 报错。**同一批卡、同一镜像、同一模型**,所以硬件本身没坏。

### §5.2 失败签名(4 次失败完全一致)

```
# 内核(dmesg -T)
xe 0000:<bdf>: [drm] VM worker error: -16          # -16 = EBUSY
xe 0000:<bdf>: [drm] Tile0: GT0: Engine reset: engine_class=bcs, ...

# oneCCL(紧邻崩溃前)
|CCL_WARN| explicit dependencies are not supported for group calls: broadcast

# 进程
terminate called after throwing an instance of 'sycl::_V1::exception'
  what():  Enqueue process failed.
  level_zero backend failed with error: 0 (UR_RESULT_SUCCESS)
```

Python 侧调用栈**每次都落在 EP all2all 的 combine 上**:

```
gpu_model_runner.profile_run → _dummy_run → Qwen3MoE.forward → experts
  → modular_kernel._finalize → naive_dp_ep.finalize
  → get_ep_group().combine → xpu_communicator.combine
  → all2all.combine → reduce_scatterv
  → xpu_communicator.py:107 dist.reduce_scatter_tensor   ← 抛出
```

出错的卡**每次都不同**(test4 的 `1d:00.0` / `6d:00.0` / `68:00.0`,test3 的 `19:00.0`),
两台机器都出现过 —— **不是某张坏卡**。

### §5.3 已排除的怀疑(用独立探针证伪)

新增 `xccl_probe.py` + `run_xccl_probe.sh`:不加载 vLLM,直接用 `torchrun`
起 2 机 × 4 rank = 8 rank 的 xccl 通信域,跑 vLLM 同款集合通信。

| 探针配置 | 结果 |
|---|---|
| 小 buffer,各 1 次 allreduce / allgather / reduce_scatter | ✅ 通过,数值正确 |
| MoE 真实尺寸(4096×2048 bf16),48 轮 | ✅ 通过,数值正确 |
| 同上 + **每轮重新分配 buffer**,400 轮 | ✅ 通过,数值正确 |
| 同上 + **每卡 22 GiB ballast**(卡共 32 GB),200 轮 | ✅ 通过,数值正确 |

结论:**跨机 oneCCL / xccl 通道本身没问题**,大尺寸、高频次、反复分配、
显存吃紧这四个因素单独或组合都**复现不了** `VM worker error: -16`。

### §5.4 已排除的规避手段(全部实测证伪)

| 尝试 | 作用层 | 结果 |
|---|---|---|
| `MAX_NUM_BATCHED_TOKENS/MAX_MODEL_LEN` 4096→2048,`util` 0.75→0.6 | vLLM 配置 | 成功率提高(拿到唯一一次成功),但不能根治 |
| `--no-async-scheduling`(§3 中单机也试过) | vLLM 调度 | ❌ 无效,同样 `VM worker error: -16`,这次崩在 test3 侧 |
| `torch.xpu.synchronize()` 包住 `dispatch`/`combine`(见 `patches/`) | 应用层 / torch 队列 | ❌ 无效,且崩得更重:`UR_RESULT_ERROR_DEVICE_LOST` + `Tile0: GT0: reset started/done` 全 GT 复位 |
| `CCL_ZE_DEPS_SYNC=1` | oneCCL 库内 | ❌ 无效,node1 两次 `Enqueue process failed`,dmesg `VM worker error: -16`(`1d:00.0` / `6d:00.0`),全组级联卡死 13 分钟 |

补丁的生效性已确认:日志行号从 `xpu_communicator.py:34` 变为 `:49`。
`CCL_ZE_DEPS_SYNC` 的有效性也已确认:`ldd` 显示运行时加载的 `libccl.so.1`(210 MB)
里同时含有 `CCL_ZE_DEPS_SYNC` 符号与那条 group call 警告字符串
(`libccl_openmp.so` / `libccl.so.2.0` 里都没有,设错库等于没设)。

### §5.5 group call:两个必须分开看的结论

先给出可直接触达 `ccl::group_start/group_end` 的 Python API(镜像里已核实符号):

| 路径 | Python API | C++ 落点 |
|---|---|---|
| A. fast-path 合并 | `_coalescing_manager(group)` 包住 N 个**同类型** `all_reduce` / `all_gather_into_tensor` / `reduce_scatter_tensor` | `ProcessGroupXCCL::*_coalesced()` |
| B. 老式显式包裹 | `_coalescing_manager(group, device=xpu:N)` 包住**非** fast-path 算子(如 `broadcast`) | `startCoalescing` → `ccl::group_start` |
| C. P2P | `dist.batch_isend_irecv` | 内部即 B(`distributed_c10d.py:3051`) |
| D. 裸接口 | `pg._start_coalescing(dev)` / `pg._end_coalescing(dev)` | 同上 |

`_coalescing_manager` 在 `torch.distributed.distributed_c10d`(私有 API)。
UT 见 `xccl_probe.py` 的 `PROBE_GROUP_MODE`。

#### 结论 1:group call **不是** `VM worker error: -16` 的原因

UT 矩阵(单机 2 卡,1 分钟)结果:

| 用例 | 是否出现 group call 告警 |
|---|---|
| 单个 `broadcast`(同步 / `async_op=True`) | ❌ 否 |
| 连续 5 个 `async_op=True` broadcast 后统一 wait(**vLLM `broadcast_tensor_dict` 的原样模式**) | ❌ 否 |
| `all_gather`/`gather`/`scatter`/`all_to_all`/`reduce_scatter` 列表形式 | ❌ 否 |
| `_coalescing_manager(device=...)` + 同步 `broadcast` / `all_to_all_single` | ❌ 否 |
| `_coalescing_manager(async_ops=True)` + `all_reduce` | ✅ `...: allreduce` |
| `batch_isend_irecv` | ✅ `...: send` |
| `_coalescing_manager(async_ops=True)` + `broadcast(async_op=True)` | ✅ `...: broadcast` |

**触发条件是两个都要满足:算子带显式 SYCL 事件依赖(`async_op=True`)+ 处在已打开的 group 内。**
单独任一条都不会告警。这也纠正了一个中途的猜测:XCCL **并不会**给每个集合通信自动开 group。

结合 §5.4(应用层 sync、库内 `CCL_ZE_DEPS_SYNC=1` 都堵不住崩溃),
可以判定这条告警与 `-16` 崩溃**没有因果关系**,应停止在这个方向投入。

#### 结论 2:但顺手挖出一个真正的 bug —— 跨 PG group 静默丢通信 🔴

`ccl::group_start()` / `group_end()` **不带 communicator 参数,是全局库状态**。
于是:**A 进程组的 group 打开期间,在 B 进程组上发起的集合通信会被吞进这个 group,
显式依赖被丢弃,该通信静默不执行,且不报任何错误。**

复现(`PROBE_GROUP_MODE=crosspg`,单机 4 卡,约 1 分钟):

```bash
NNODES=1 NPROC=4 XPU_CARDS="1 2 3 4" PROBE_GROUP_MODE=crosspg ./run_xccl_probe.sh
```

```
[rank N] crosspg CONTROL (no group open):          ok  expected=1.0 got=1.0
[rank 1] crosspg TRIAL 0 (group open on other PG): SILENTLY DROPPED expected=1.0 got=2.0
[rank 2] crosspg TRIAL 0 (group open on other PG): SILENTLY DROPPED expected=1.0 got=3.0
[rank 3] crosspg TRIAL 0 (group open on other PG): SILENTLY DROPPED expected=1.0 got=4.0
CROSS-PG GROUP TEST FAILED: 9 silently dropped broadcasts
```

- 所有非 src rank 全错,3/3 轮 100% 确定性,对照组全对 → 不是竞态,是必然行为。
- `got` 恰好等于广播前的本地值,说明 broadcast 完全没发生,而 `work.wait()` 正常返回。
- 这是**静默数据损坏**,比崩溃更危险,而且很可能就是 §3 里
  `CCL_ZE_DEPS_SYNC=1` 出现"输出乱码"的机理。

**影响面**:vLLM 一定会建多个进程组(TP / PP / DP / EP)。只要有任一路径打开 group,
同期其它组的通信就有被吞的风险。当前代码里唯一确认会开 group 的是
`distributed/eplb/eplb_communicator.py:149,232` 的 `batch_isend_irecv`(EPLB,默认不开),
所以本次 DP8 故障大概率没踩到;但**一旦启用 EPLB 或将来引入 coalescing,就会踩**。

**建议单独向 oneCCL 报这个 bug**,它与驱动那个 `-16` 是两件独立的事,
且这个有 40 行的最小复现、不需要双机、不需要 vLLM。

### §5.6 当前结论

排除项已经覆盖得比较全:

| 已排除 | 依据 |
|---|---|
| 硬件坏卡 | 出错卡每次不同,两台机都出现过;同一批卡单机 DP4/EP4 稳定 |
| 跨机 oneCCL / xccl 通道 | 独立探针 8 rank × 400 轮 fresh buffer,数值全对 |
| 单纯显存压力 | 探针带 22 GiB ballast × 200 轮仍全过 |
| 计算↔通信时序竞争 | 应用层与库内两处 sync 均无效(§5.5) |
| vLLM 调度模式 | `--no-async-scheduling` 无效 |

剩下的共同点只有一条:**`xe` 驱动在"跨机 8-rank EP 通信 + 真实模型显存占用"叠加下,
VM bind 必然撞 EBUSY(`VM worker error: -16`)**。探针复现不了,
说明触发条件比"大 buffer + 高频 + 显存紧"更微妙,
怀疑与 oneCCL 为跨机路径做的 host staging / IPC 句柄注册有关。

**建议:按驱动 bug 上报**(材料已齐:稳定复现步骤 + 内核日志 + 上述五项排除),
短期需要可用服务则退回单机 DP8 internal LB 或单机 DP4/EP4。

失败日志存档:`/root/hlin76/vllm-xpu-logs/deps_sync_node{0,1}.log`

### 验证命令

```bash
# 启动进度
docker logs vllm-xpu-dp8tp1ep8-node0 2>&1 | grep -c 'Application startup complete'   # 期望 8
sshpass -e ssh root@10.239.11.159 'docker logs vllm-xpu-dp8tp1ep8-node1 2>&1 | tail -5'

# 单次 curl(注意 --noproxy,否则会被公司代理拦成 HTML 错误页)
curl -s --noproxy '*' -m 180 http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-30B-A3B","prompt":"The capital of France is","max_tokens":16,"temperature":0}'

# 跨机通信探针(不依赖 vLLM,1 分钟出结果)
PROBE_FRESH_BUFFERS=1 PROBE_ITERS=400 NODE_RANK=0 MASTER_ADDR=192.168.100.1 ./run_xccl_probe.sh
PROBE=/root/xccl_probe.py PROBE_FRESH_BUFFERS=1 PROBE_ITERS=400 \
  NODE_RANK=1 MASTER_ADDR=192.168.100.1 /root/run_xccl_probe.sh
```

**务必检查输出内容是否合理**,不能只看 HTTP 200 ——
曾出现过返回 `2.2.2.2...` 这类乱码(数据损坏)的情况。

---

## 6. ✅ 方案 A:机内 EP + HTTP 层跨机负载均衡(已验证可用,当前推荐)

### 思路

崩溃只发生在**跨机** EP all2all,机内 EP 是健康的。所以把跨机通信从 oneCCL
降级到 HTTP:每台机各跑一套完整的 native DP8/EP8(1 endpoint),
两机之间用 nginx 做 HTTP 负载均衡,并把它扇出成 8 个端口满足"多 endpoint"需求。

```
nginx :9000-9007  (least_conn)
   ├── test3:8000  native DP8/EP8   (8 卡)
   └── test4:8000  native DP8/EP8   (8 卡)
```

MoE 的 all2all 全部留在机内,跨机只走 HTTP。两机各持一份模型副本,显存足够。

### 验证结果(2026-08-19)

| 项目 | 结果 |
|---|---|
| 两机各自 8 个 API server `Application startup complete` | ✅ |
| 直连各机单次推理,核对输出内容 | ✅ `Tokyo` / `4` |
| 8 个代理端口逐一核对内容 | ✅ 8/8 全对 |
| 并发 24 / 96 / 128,逐条核对算术答案 | ✅ **24/24、96/96、128/128 全对**,128 并发耗时 5.6s |
| 双机分流(`vllm:request_success_total` 前后差) | ✅ 64 请求精确 32 / 32 |
| 压测后 dmesg | ✅ 无 `VM worker error` / engine reset |

**同样的 128 并发,正是跨机 internal DP8 必崩的场景**(§5),方案 A 下零错误。

### ⚠️ 重要更正:单机 DP8 的启动也不是 100% 可靠

本次 test4 **第一次启动静默挂起**(形态见 §5.2),重试一次即成功。所以:

- 之前"单机 DP8 = 已验证稳定"的说法只对**运行期**成立,**启动期仍是随机失败**。
- 失败时 dmesg **干净**,无任何驱动报错,8 个 worker 打印完
  `Using AgRs manager on XPU device.` 后日志冻结,worker 进程处于 **R 状态自旋**
  (oneCCL barrier 空转),模型权重尚未开始加载。
- 因此无人值守部署**必须带启动重试**,见 `PlanA_HTTP_LB/start_backend.sh`。

顺带排除:test3(uptime 4h)与 test4(uptime 15 天)内核、`xe` srcversion、
卡型号与 PCI 布局完全一致,重试即成功也说明**不是 test4 这台机被跑坏了**,
就是随机失败。

### 用法

```bash
# 每台机各执行一次(带重试)
cd PlanA_HTTP_LB && ./start_backend.sh
HOST=10.239.11.159 ./start_backend.sh    # 在 test4 上执行

# 在任一台机上起代理
BACKENDS="10.239.44.112:8000 10.239.11.159:8000" ./start_lb.sh
```

### 局限

- 两机各占一份模型副本,不是一个 16 卡的大实例,单请求延迟不会因为加机器而降低。
- 但跨机 EP 的 all2all 本来就走 TCP/ofi、是性能瓶颈,砍掉它在吞吐上没有损失。

---

## 6.1 多 endpoint 候选:multi-port external LB(⏳ 需重新评估)

> **注意**:下文的风险评估建立在"每子进程被 `ZE_AFFINITY_MASK` 收窄到单卡"这个
> 前提上。§0 已证明 XPU 平台在 `_set_visible_devices` 里对 XPU 是 `pass`
> (不收窄),且带补丁的 external LB 完全可用。因此**这里的"不建议"结论需要重测**,
> 但由于 §0 的方案已经满足需求,优先级不高。

当前 vLLM 版本有 **`--data-parallel-multi-port-external-lb`**
(见 `vllm/entrypoints/cli/serve.py:76-143` 与 `vllm/entrypoints/openai/dp_supervisor.py`)。

机制:一个 supervisor 进程 fork 出 N 个子 API server,每个 local DP rank 一个端口:

```python
child_args.port = args.port + local_rank            # 8000, 8001, ... 8007
child_args.data_parallel_rank = start_rank + local_rank
child_args.data_parallel_size_local = 1
child_args.data_parallel_external_lb = True          # ← 注意
child_args.device_ids = _build_device_ids(args, local_rank)   # ← 注意
```

硬性约束(`validate_multi_port_external_lb_args`):`--api-server-count=1`、
`dp-size-local >= 2`、`dp_size % dp_size_local == 0`、
supervisor 端口不得落在子端口区间 `[port, port+local_size-1]`、不支持 `--grpc` / `--uds`。

### ⚠️ 之前的乐观结论是错的

原文写"进程模型与 `start_native_dp8.sh` 相同,不会触发 §3 的驱动死锁" —— **读码后确认该判断错误**:

1. 每个子进程是 `data_parallel_external_lb=True` + `size_local=1`,
   **本质上就是 §3 里那 8 个独立 external LB 进程**,supervisor 只是帮忙拼命令行。
2. `_build_device_ids` 给每个子进程分配 `[local_rank*TP*PP, ...)`,
   而 XPU 平台 `platforms/xpu.py:112` 的
   `device_control_env_var = "ZE_AFFINITY_MASK"` ——
   等于**每个子进程被收窄到自己那张卡**,正是 §3 Bug 2 的成因
   (`comm_dev_uuids size 8, node_dev_uuids size 1`),
   而且 mask 非自然顺序会**必现内核 oops、只能重启整机**。

**结论:在 XPU 上它大概率等价于 §3,且带整机重启风险。**
若仍要试,务必先小规模探路:**单机 / DP2 / 2 张卡**,不要直接上 DP8。

---

## 7. 下一步建议(按优先级)

1. **把 `xpu_worker.py` 的修复提交并重建镜像**(§0)——当前靠 docker mount,
   属于临时手段。同时应推给上游 vLLM:CUDA 靠收窄 `CUDA_VISIBLE_DEVICES` 解决,
   XPU 不能这么做,必须走 `data_parallel_index`。
2. **向 Intel 报 `xe` 驱动 bug** —— 跨机 EP all2all 的 `VM worker error: -16`。
   材料齐备:复现步骤、内核日志、固定 Python 栈、§5.6 五项排除证据,
   外加 `xccl_probe.py` 可证明"纯集合通信不触发"。
   注意这条**只影响跨机**,§0 的单机方案不受其影响。
2. **单独向 oneCCL 报跨 PG group 静默丢通信 bug(§5.5 结论 2)** ——
   与上面那条互相独立。最小复现只需单机 4 卡、不需要 vLLM:
   `NNODES=1 NPROC=4 XPU_CARDS="1 2 3 4" PROBE_GROUP_MODE=crosspg ./run_xccl_probe.sh`。
   优先级高,因为它是**静默数据损坏**。
2. **短期出服务** —— 退回已验证稳定的方案:
   单机 DP8 internal LB(1 endpoint,`start_native_dp8.sh`)或单机 DP4/EP4。
   若必须多 endpoint,在前面自建反向代理转发到这一个 endpoint。
3. **换 all2all 后端** —— 当前固定 `allgather_reducescatter`,
   确认 XPU 上是否还有其它可用实现;换掉后 `reduce_scatterv` 这条路径可能绕开。
4. **升级 driver / oneCCL / torch-xpu 栈后重测** —— 用同一套脚本回归即可。
5. **(不建议)multi-port external LB** —— 见 §6,读码后判定等价于 §3 且有整机重启风险。
   真要试请先用单机 DP2 / 2 卡探路。

已证伪、不必再试:`torch.xpu.synchronize()` 补丁、`CCL_ZE_DEPS_SYNC=1`、
`--no-async-scheduling`、降低 `max-num-batched-tokens` / `gpu-memory-utilization`(详见 §5.4)。

---

## 8. 文件清单

目录已按"一个部署形态 = 一个目录 = 一个脚本"重排。四个 `start.sh` 都是
**宿主 / 容器自适应**的:在宿主上执行会拉起容器并把自己挂进去,在容器里执行则直接
起 vLLM。判定方式是 `[[ -f /.dockerenv ]]`。

| 路径 | 说明 |
|---|---|
| `1Docker_InternalLB/start.sh` | ✅ 单容器 DP8/EP8,vLLM 内建 LB,**1 个 endpoint**(:8000) |
| `1Docker_ExternalLB/start.sh` | ✅ 单容器 DP8/EP8,**8 个独立 endpoint**(:8000-8007),见 §0 |
| `2Host_DP16_HTTP/start.sh` | ✅ 双机各 DP8 + nginx 汇聚,对外 8 个虚拟 endpoint(:9000-9007),见 §6 |
| `8Docker_DP8/start.sh` | ❌ 8 容器单机 DP8,**仍跑不通**,需 `FORCE=1` 才会执行 |
| `stop.sh` | 清掉本树能起的所有容器 |
| `tools/xccl_probe.py` + `run_xccl_probe.sh` | 脱离 vLLM 的 xccl 探针;`PROBE_GROUP_MODE=crosspg` 复现 oneCCL 跨 PG 静默丢通信 |
| `archive/` | 被上述四个脚本取代的历史版本,保留作过程证据 |
| `/root/hlin76/vllm/vllm/v1/worker/xpu_worker.py` | 承载 §0 修复,**未提交**;external LB 脚本会自动挂载它 |

常用参数(四个脚本通用):`DP_SIZE`、`CARDS`、`MODEL`、`GPU_MEM_UTIL`、`ATTEMPTS`。

```bash
./1Docker_ExternalLB/start.sh                        # DP8,8 endpoint
DP_SIZE=4 CARDS="1 2 3 4" ./1Docker_ExternalLB/start.sh
./1Docker_InternalLB/start.sh                        # DP8,1 endpoint
```

双机 DP16(共 2 条命令):

```bash
# 机器 B
./1Docker_InternalLB/start.sh
# 机器 A —— 自动起本机后端、等对端就绪、再拉起 nginx
./2Host_DP16_HTTP/start.sh
```

### 启动重试是内建的

XPU 引擎启动存在**随机静默挂起**(日志停在 `Using AgRs manager`)。四个脚本都内建
`/health` 探活 + 自动重试(`ATTEMPTS` 默认 3),不需要人工盯着。

### 关键源码位置

- `vllm/v1/worker/xpu_worker.py::init_device` —— XPU 设备号推导
  (`local_rank += dp_local_rank * PP * TP`,TP=PP=1 时即 `xpu:<dp_rank>`)
- `vllm/engine/arg_utils.py:2122-2190` —— external / hybrid LB 判定
- `vllm/v1/engine/utils.py:1070+` `launch_core_engines` —— DP 引导与握手
- `vllm/entrypoints/cli/serve.py:78-100` —— 三种 LB 模式的互斥判定

---

## 9. 环境备忘

- test4 密码登录:`sshpass -e ssh root@10.239.11.159`(`SSHPASS` 环境变量传入,**勿写进脚本**)
- 两机镜像一致:`vllm-xpu:latest`
- `/dev/dri`:card1-8 对应 renderD128-135(`renderD = 127 + card`),card0 为显示设备
- test4 上另有他人容器 `hlin-graph-cx7`,勿动
- 容器内装不了 py-spy(源里没有)
- 清理:`docker rm -f vllm-xpu-dp8tp1ep8-node0` / node1;
  调试日志散落在容器内 `/root/vllm-logs/` 各子目录
