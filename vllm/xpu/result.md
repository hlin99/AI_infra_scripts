# XPU DP8/EP8 四种部署形态实测结果

- 日期:2026-08-19
- 机器:test3 = 10.239.44.112,test4 = 10.239.11.159(各 8 张 Intel BMG,32GB)
- 模型:Qwen3-30B-A3B(MoE),镜像 `vllm-xpu:latest`
- 配置:TP1 / EP8 / `allgather_reducescatter` / `--enforce-eager` / `gpu-mem-util 0.75`
- 压测口径:**不只看 HTTP 200**,每条请求问一道算术题并逐条核对答案文本

## 总览

| 形态 | 目录 | endpoint | 结果 |
|---|---|---|---|
| 单容器 internal LB | `1Docker_InternalLB/` | 1 个(:8000) | ✅ 通过 |
| 单容器 external LB | `1Docker_ExternalLB/` | 8 个(:8000-8007) | ✅ 通过 |
| 双机 HTTP 汇聚 | `2Host_DP16_HTTP/` | 8 个虚拟(:9000-9007) | ✅ 通过 |
| 8 容器单机 | `8Docker_DP8/` | 8 个 | ❌ 失败(卡死在首个 EP 集合通信) |

三个通过的形态**均一次启动成功**(`attempt 1/3`),耗时 1m40s-1m50s,
测试期间两机 dmesg **零新增驱动报错**。

---

## 1. `1Docker_InternalLB` ✅

单容器 DP8/EP8,vLLM 内建 DP 负载均衡,对外 1 个 endpoint。

```bash
./1Docker_InternalLB/start.sh
```

| 项目 | 结果 |
|---|---|
| 就绪 | `attempt 1/3`,1m40s |
| 内容核对 | `Tokyo` ✅ |
| 显存(8 卡) | 24175 / 22468 / 22478 / 22478 / 22468 / 22468 / 22468 / 22466 MiB |
| 并发 64 | **64/64 正确**,1.6s |
| 并发 128 | **128/128 正确**,2.5s |
| dmesg | 无新增驱动报错 |

## 2. `1Docker_ExternalLB` ✅(推荐,原始需求)

单容器 DP8/EP8,8 个**真正独立**的 endpoint,每个 rank 独占一张卡。

```bash
./1Docker_ExternalLB/start.sh
```

启动时脚本自动探测镜像是否已含 external LB 设备分配修复,未含则挂载宿主仓库
`xpu_worker.py`。本次输出 `mounting external-LB fix from /root/hlin76/vllm/...`。

| 项目 | 结果 |
|---|---|
| 就绪 | `attempt 1/3`,1m50s |
| 内容核对 | 8/8 端口全部 `Tokyo` ✅ |
| 显存(8 卡) | 24024 / 22488 / 22488 / 22488 / 22488 / 22487 / 22487 / 22486 MiB |
| 并发 64 | **64/64 正确**,1.2s |
| 并发 128 | **128/128 正确**,1.9s |
| 并发 256 | **256/256 正确**,3.7s |
| dmesg | 无新增驱动报错 |

显存在 8 张卡上均匀分布,是"卡号真的分开了"的硬证据。修复前 8 个进程会全部
落在 `xpu:0`。

## 3. `2Host_DP16_HTTP` ✅

两机各跑一份 DP8/EP8(每机 1 endpoint),nginx 汇聚成 8 个虚拟 endpoint。
**MoE all2all 全部留在机内**,跨机只走 HTTP,规避了跨机 EP 的驱动 bug。

```bash
# test4
./1Docker_InternalLB/start.sh
# test3 —— 自动起本机后端、等对端就绪、再拉起 nginx
./2Host_DP16_HTTP/start.sh
```

| 项目 | 结果 |
|---|---|
| 就绪 | 本机 `attempt 1/3`,1m42s;test4 亦 `attempt 1/3` |
| 内容核对 | :9000-9007 全部 `Tokyo` ✅ |
| test4 显存 | 24219 / 22503 / 22503 / 21551 / 22511 / 21551 / 22511 / 21549 MiB |
| 并发 64 | **64/64 正确**,2.5s |
| 并发 128 | **128/128 正确**,3.0s |
| 并发 256 | **256/256 正确**,5.8s |
| 跨机分流 | test3 **227** / test4 **221**(共 448,`least_conn`) |
| dmesg | 两机均无新增驱动报错 |

## 4. `8Docker_DP8` ❌

8 个容器各跑一个 rank。**本次仍未跑通**,但失败点已经前移。

```bash
./8Docker_DP8/start.sh          # 被守卫拒绝,exit 1
FORCE=1 ./8Docker_DP8/start.sh  # 实际执行
```

### 现象

- 8 个容器全部 `Up`,权重加载成功(`Loading weights took 6.96 seconds`,
  `Model loading took 9.63 GiB`)
- **显存均匀分布**:21013 / 19536 / 19536 / 19536 / 19536 / 19531 / 19536 / 19534 MiB
- 随后在**首个 EP 集合通信**处刷屏报错:

  ```
  |CCL_ERROR| atl_ofi.cpp:767 check: condition !req.is_completed failed
  request is already completed
  ```

- 之后永久卡死,每 60 秒一条:

  ```
  shm_broadcast.py:801 No available shared memory broadcast block found in 60 seconds
  ```

- 10 分钟内 `ready 0/8`,最终超时退出
- **dmesg 无任何新增驱动报错**(两机现存报错均为 15:03 及更早的历史记录)

### 与上一轮失败的区别(重要)

| | 旧版 | 本次 |
|---|---|---|
| 设备可见性 | 每容器 1 张卡 + `ZE_AFFINITY_MASK=0` | 每容器 8 张卡全可见 |
| 卡号分配 | 全挤 `xpu:0` | **正确分开**(显存均匀) |
| 失败点 | 拓扑退化,起不来 | 起得来,**卡在 oneCCL 传输层** |
| 驱动 | 会打死驱动 | **驱动完好** |

也就是说 §0 那个设备分配修复在 8 容器模式下**同样生效**,阻塞点已经从
"选错卡"转移到"跨容器的 oneCCL 句柄交换"。

### 根因推断

单容器模式下 8 个 rank 是同一进程树的兄弟进程,oneCCL 走共享内存 / IPC 通路。
拆成 8 个容器后,尽管加了 `--ipc host --pid host --network host`,oneCCL 仍
退回 **ATL/OFI(网络)传输**,而 OFI 路径上出现了 `!req.is_completed` 断言失败
——同一个请求被重复标记完成,说明请求生命周期管理在这种部署下出了问题。

### 后续可试方向(尚未验证)

1. `CCL_ATL_TRANSPORT=mpi` 替换默认 ofi
2. `CCL_ZE_IPC_EXCHANGE=drmfd`(当前用 pidfd)
3. `FI_PROVIDER=shm` 强制 OFI 走共享内存 provider
4. 容器间共享 `/dev/shm`(`-v /dev/shm:/dev/shm`)

**结论:除非确实需要进程级隔离,否则用 `1Docker_ExternalLB`,它同样提供 8 个
独立 endpoint 且已完全验证。**

---

## 附:测试方法

压测脚本对每条请求提一道不同的加法题,校验返回文本中是否包含正确答案:

```python
d = {"messages":[{"role":"user","content":f"What is {a}+{b}? Reply with only the number."}],
     "max_tokens":12,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
ok = str(a+b) in response_text
```

跨机分流通过两机 `/metrics` 的 `vllm:request_success_total` 差值统计。

curl 必须加 `--noproxy '*'`,Python 需 `ProxyHandler({})`,否则被代理拦成 403。
