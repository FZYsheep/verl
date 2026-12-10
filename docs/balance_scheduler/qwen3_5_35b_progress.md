# Qwen3.5-35B-A3B（32×A100）实测进展与 Debug Trial 交接日志

> **用途**：实时记录每一步代码改造、标定结果、数据集路径、单机并行摸底数据、commit SHA 与 HDFS 落盘路径。启动 32 卡 Debug Trial 后可直接按本文档无缝接力，避免容器回收造成任何信息丢失。
>
> **HDFS 持久化根目录**：`/mnt/hdfs/__MERLIN_USER_DIR__/edp_aware_exp/`
> - `docs/`：计划与本日志实时镜像
> - `data/non_agentic/`：4K / 8K / 16K / 32K 多域混合 RLVR parquet 及分布报告
> - `calibration/`：`Qwen3.5-35B-A3B` 8×A100 标定原始点位、NNLS 拟合参数 JSON 与 Profiler 剖析
> - `results/`：本机单机摸底与 32 卡 Trial 全部原始 JSONL 与汇总表

---

## 一、环境与仓库基线快照

| 项目 | 当前值 |
| :--- | :--- |
| 本机硬件 | 8 × NVIDIA A100-SXM4-80GB（空闲） |
| 模型路径 | `/mnt/hdfs/__MERLIN_USER_DIR__/modelscope/hub/models/Qwen3.5-35B-A3B` |
| Agentic 数据集 | `/mnt/hdfs/__MERLIN_USER_DIR__/verl_project/data/swe_agent/uni_agent/mimo_train_react_cn_2762.parquet` |
| Debug Trial 模板 | `https://seed.bytedance.net/development/template/jobs/edp_aware_scheduling_debug?version=1`（4×8=32×A100） |
| `uni_agent` 分支 / 基线提交 | `feat/eplb-aware-balancing` / `f468dbe58d3b068a04f237417814b68ece1e0b24` |
| `open_verl` 分支 / 基线提交 | `feat/eplb-aware-balancing` / `0e6ac81a016443b00183ed15b4ec23e6d0200fd8` |
| 本机软件栈 | `torch 2.11.0+cu130`, `megatron-core 0.18.0`, `megatron-bridge 0.5.2`, `vllm 0.24.0`, `veomni 0.1.14`, `fla 0.5.2`, `TQ 0.1.9`（隔离 `0.1.12` 在 `/tmp/verl-reviewed-tq0912/lib`） |

---

## 二、第一大块（本机 8×A100 前置工作）进度追踪

| 编号 | 任务 | 状态 | 产物 / Commit / HDFS 路径 |
| :--- | :--- | :---: | :--- |
| 1.0 | 实验计划与进度交接文档初始化 | ✅ 完成 | `verl/docs/balance_scheduler/qwen3_5_35b_benchmark_plan.md` & 本文件 |
| 1.1 | `verl`：`ModelCostSpec` 混合注意力支持 + 三策略解耦 (`off`/`lightweight`/`full`) + 分层开关 + 单测 | ✅ 完成 | 172 passed；`Qwen3.5-35B-A3B` 理论 `c_lin_fwd=89075.2`, `c_lin_train=56295.5`, `full_attention_ratio=0.25` |
| 1.2 | `uni_agent`：R3 `routed_expert_counts` 与 `eplb_route` tag 接线 + 新版 `verl` 导入兼容修复 + 单测 | ✅ 完成 | 8 passed；修复 15 处 `uni_agent -> verl` 路径变更，补齐 `AgentFrameworkRolloutAdapter.create(..., eplb_count_consumer)` 与分组写 TQ |
| 1.3 | 数据集：非 Agentic 4K/8K/16K/32K 多域构建与 vLLM 实测校验 + Agentic 256K 边界核查 | 🔄 进行中 | 9 个开源候选集经 `hf-mirror.com` 均可达；开始下载构建与摸底 |
| 1.4 | 标定：`Qwen3.5-35B-A3B` 本机 8×A100 Megatron 真机 NNLS 标定（fwd+train）与 Profiler 剖析 | ⏳ 待开始 | 待填写 |
| 1.5 | 并行摸底：非 Agentic 与 Agentic 单机 8 卡显存/安全 `max_token_len`/吞吐边界表 | ⏳ 待开始 | 待填写 |
| 1.6 | 评测套件：Trace 录制 + ABBA 配对回放 + 4 层 Metrics + HDFS/Git 同步 + 本机 8 卡验收 | ⏳ 待开始 | 待填写 |

---

## 三、详细工作流水日志（按时间倒序追加）

### 2026-12-10 22:22 — 完成任务 1.1（`verl`）与任务 1.2（`uni_agent`），全部单测通过
- **`open_verl`**：
  - `ModelCostSpec` 新增混合 `linear_attention`（GDN）+ `full_attention` 解析及 `attn_output_gate`、`with_calibration(...)` 外部 NNLS 参数覆盖；实查真实 `Qwen3.5-35B-A3B`：`full_attention_ratio=0.25`、`c_lin_fwd=89075.2`（原误估 `18636.8`，偏差 4.8×）、`c_lin_train=56295.53`。
  - 修复无路由时误将 MoE 模型按纯 Dense 计算 `dense_linear_coeff` 的问题。
  - 新增独立轻量压行函数 `plan_lightweight_pack`，新增 `trainer.v1.eplb_pack_mode` (`auto|off|lightweight|full`)、`trainer.v1.eplb_stratify_minibatch` (`null|false|true`) 与 `trainer.v1.eplb_pack_cost_calibration`；`lightweight` 模式零 R3 consumer 注册、零 TQ 路由读取，同时上报 `route_fetch_ms` / `route_hit_ratio` / `pack_mode_id`。
  - 全部 172 个 CPU 单测通过（`test_edp_packing_pp_on_cpu.py`, `test_eplb_balancing_on_cpu.py`, `test_phase_packing_dispatch_on_cpu.py`, `test_eplb_tq_counts_on_cpu.py`）。
- **`uni_agent`**：
  - 修复 `uni_agent` 对新版 `open_verl` 拆包后的 15 处导入路径（`rl_insight`、`gateway`、`framework`），全仓 `verl` 导入破损清零。
  - 补齐 `AgentFrameworkRolloutAdapter.create(..., eplb_count_consumer=None)` -> `AgentFrameworkWorker` -> `GatewayAgentFramework.set_eplb_count_consumer` -> `_actor_replay_counts` 与分组写 TQ（写入 `[L, E]` `routed_expert_counts` 与版本化 `eplb_route` tag，对尾段 tool tokens 短路由安全跳过不写假零）。
  - 新增 `tests/uni_agent/framework/test_eplb_counts_wiring_on_cpu.py`，8/8 单测通过。

### 2026-12-10 22:05 — 初始化实验目录与计划文档
- 创建 HDFS 归档目录 `/mnt/hdfs/__MERLIN_USER_DIR__/edp_aware_exp/{docs,data/non_agentic,calibration,scripts,results}`。
- 归档完整两阶段计划至 `verl/docs/balance_scheduler/qwen3_5_35b_benchmark_plan.md`，并同步至 HDFS。
- 开始执行任务 1.1（`verl` 混合注意力 `ModelCostSpec` 升级与三策略解耦）。
