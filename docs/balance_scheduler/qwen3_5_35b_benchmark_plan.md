# Qwen3.5-35B-A3B（32×A100）EDP-Aware Scheduling 决定性实测计划

> **目标**：在新模型 `Qwen3.5-35B-A3B`（`/mnt/hdfs/__MERLIN_USER_DIR__/modelscope/hub/models/Qwen3.5-35B-A3B`）、32×A100-80GB 环境下，覆盖 **非 Agentic（4K/8K/16K/32K）** 与 **Agentic `uni_agent`（64K/128K/256K）** 两大场景，系统对比 `verl main` 基线（S0）、独立轻量压行策略（S1）与完整 `edp_aware_scheduling`（S2），给出“完整复杂方案是否值得保留”的量化 Go/No-Go 决策。

---

## 0. 模型架构核查与前置关键发现

对 `/mnt/hdfs/__MERLIN_USER_DIR__/modelscope/hub/models/Qwen3.5-35B-A3B/config.json` 实查结果：

- **模型类型**：`Qwen3_5MoeForConditionalGeneration`（`qwen3_5_moe`），`max_position_embeddings = 262,144`（严格 256K），`vocab_size = 248,320`（untied）。
- **3:1 混合注意力（核心特征）**：`num_hidden_layers = 40`，`full_attention_interval = 4`：
  - **30 层 `linear_attention`（Gated DeltaNet, $O(S)$）**：`linear_num_key_heads = 16`, `linear_key_head_dim = 128`, `linear_num_value_heads = 32`, `linear_value_head_dim = 128`, `linear_conv_kernel_dim = 4`。
  - **10 层 `full_attention`（$O(S^2)$）**：`num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`（`attn_dim = 4096`），`attn_output_gate = true`（`q_proj` 2× 宽度），mRoPE（Megatron 需 `apply_rope_fusion=False`）。
- **全层 MoE**：40/40 层均为 MoE（`num_experts = 256`, `top_k = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, 1 共享专家）。
- **参数与显存分布**：总参数 ~34.66B（BF16 ~64.6 GiB），其中 **routed MoE 占 32.21B（92.9%，60.0 GiB）**，non-expert 仅 2.44B（4.6 GiB）。因此 `EP` 是最关键显存杠杆；`vocab_size = 248,320` 决定了 16K+ 必须开启 `use_fused_kernels=True`（Fused Linear CE）。
- **并行整除约束（已核查 Megatron 源码）**：`16 % (TP * CP) == 0`、`TP ∈ {1, 2}` 无 KV 头复制浪费、`256 % EP == 0`（`EP ∈ {2, 4, 8}`，且强制 `EP ≤ 8` 位于单机内）、`40 % PP == 0`（`PP=2` 严格对称：每 stage 5 Full + 15 GDN）。

### 三个关键前置问题与方法论升级

1. **`ModelCostSpec` 混合注意力失配**：原 `ModelCostSpec` 假定全部 40 层都是二次 Full-Attention，会 ~4× 低估线性项与 MoE 权重。需先升级 `ModelCostSpec` 支持 `full_attention_ratio` 与 GDN 线性 FLOPs，并支持真机标定覆盖。
2. **`uni_agent` 尚未写入 `routed_expert_counts` 与 `eplb_route` tag**：需在 `AgentFrameworkRolloutAdapter` / `AgentFrameworkWorker` 补齐 `eplb_count_consumer` 接线，否则 S2 在 Agentic 下会静默退回纯长度计划。
3. **三策略彻底解耦 + 双层实验协议**：
   - 显式拆出 `eplb_pack_mode ∈ {"off", "lightweight", "full"}`（S0 / S1 / S2）与独立的跨 mini-batch 分层开关 `eplb_stratify_minibatch`（主对比默认 `false`，保证同优化器窗口、同梯度语义）。
   - 采用 **Layer A（冻结真实 Rollout Trace 的 ABBA 配对回放，消除 ±20–40% rollout/沙箱方差，精度 < 0.3%，且使 32 卡维持 >70% 高利用率）+ Layer B（精选配置端到端在线 RL 验证）**。

---

## 第一大块：本机（8×A100-80GB）前置工作（不启动 32 卡 Trial）

1. **任务 1.1（`verl` 代码升级）**：
   - 升级 `ModelCostSpec` 支持混合 `linear_attention` / `full_attention`、GDN FLOPs 及外部 per-phase 标定覆盖（`c_lin`, `beta`, `c0`）；修复无路由时仍按真实 MoE 架构计算 `dense_linear_coeff` 的偏差。
   - 新增 `eplb_pack_mode: off | lightweight | full`（S0 / S1 / S2）及独立开关 `eplb_stratify_minibatch`（默认 `false`）；提供零冗余独立函数 `plan_lightweight_pack`（跳过 TQ counts 与 MoE 精化，规划 `< 5 ms`）。
   - 完善相关配置校验与单元测试。
2. **任务 1.2（`uni_agent` R3 counts 接线）**：
   - 接通 `AgentFrameworkRolloutAdapter.create(..., eplb_count_consumer=...)` -> `AgentFrameworkWorker` -> `_trajectory_to_tq_field_and_tag` 写入 jagged `routed_expert_counts` 与 `eplb_route` tag。
   - 核查多轮 ReAct + Prefix Caching/Mooncake 下 `routed_experts` 完整性并补齐单测。
3. **任务 1.3（数据集构建与核查，全部落盘 HDFS）**：
   - **Setting 1 非 Agentic（4K / 8K / 16K / 32K）**：4 领域混合 RLVR 套组（数学 + 代码 + STEM + 逻辑/几何，规则验证器），按 4 档不同难度配比构建 parquet（`train=4096, probe=256`），并用本机 8×A100 `Qwen3.5-35B-A3B` vLLM 实测真实长度分布（P10/P50/P90/截断率）与跨域路由异质性后落盘 `/mnt/hdfs/__MERLIN_USER_DIR__/edp_aware_exp/data/non_agentic/`。
   - **Setting 2 Agentic（64K / 128K / 256K）**：固定 `/mnt/hdfs/__MERLIN_USER_DIR__/verl_project/data/swe_agent/uni_agent/mimo_train_react_cn_2762.parquet`；核查 prompt 长度、镜像覆盖与 256K 位置编码边界（`max_prompt=8192, max_response=253952` 严格对齐 262,144 或验证 override）。
4. **任务 1.4（`Qwen3.5-35B-A3B` 本机 8×A100 重标定与算子剖析）**：
   - 在 Megatron (`EP=8` / `EP=4`, THD + Fused CE + Full Recompute) 上用真实 R3 replay 构造 1K–32K × 4 档专家偏斜度工况，分别对 `forward_only` 与 `forward_backward` 做 NNLS 拟合 $(\alpha_{\text{cal}}, \beta_{\text{cal}}, c_0)$（验收 $R^2 \ge 0.96$）；同步采集算子耗时占比（GDN / Full-Attn / MoE GEMM / EP A2A / Fused CE）。
5. **任务 1.5（单机 8×A100 并行候选摸底）**：
   - 非 Agentic 候选：`S1-N1 (TP1,CP1,PP1,EP8)`、`S1-N2 (TP1,CP1,PP1,EP4)`、`S1-N3 (TP2,CP1,PP1,EP8)`、`S1-N4 (TP1,CP2,PP1,EP8)`、`S1-N5 (TP1,CP1,PP2,EP4)`。
   - Agentic 候选：`S2-N1 (TP1,CP2,PP1,EP8)`、`S2-N2 (TP1,CP4,PP1,EP8)`、`S2-N3 (TP1,CP4,PP1,EP4)`、`S2-N4 (TP2,CP4,PP1,EP8)`、`S2-N5 (TP1,CP8,PP1,EP8)`。
   - 实测各配置的峰值显存、安全 `max_token_len_per_gpu` 与单卡 tok/s，产出单机边界表及 32 卡多机推荐配置。
6. **任务 1.6（自动化评测与防丢数据基础设施 + 单机端到端验收）**：
   - 编写 Trace 录制、ABBA 配对回放、4 层 Metrics 统计、HDFS+Git 自动同步及 32 卡 GPU 利用率 watchdog 脚本，在本机 8×A100 跑通全流程并全部 commit+push。

---

## 第二大块：32×A100 Debug Trial 执行计划

- **模板**：`https://seed.bytedance.net/development/template/jobs/edp_aware_scheduling_debug?version=1`（4 机 × 8×A100 = 32 卡 + Mido sandbox）。
- **防查杀纪律**：启动 10 分钟内进入 GPU 满载任务；任何耗时 >15 分钟的代码修复回本机做完推分支；每个 Phase 自动同步 HDFS 并 commit+push；监控 12h 平均 GPU 利用率 $\ge 50\%$（远高于 30% 查杀线）。
- **Step 0（20–30 min）**：32 卡环境体检 + MCore 0.19.2 镜像下 24 点快速标定复核。
- **Phase 1（Setting 1：非 Agentic 4K/8K/16K/32K）**：每档录 4 个真实 rollout step 至 HDFS -> 3 并行配置 × 3 策略（S0/S1/S2）ABBA 配对训练回放 + 16K 跨 mini-batch 分层消融 + Profiler 采样。
- **Phase 2（Setting 2：Agentic `uni_agent` 64K/128K/256K）**：每档录 4 个真实 Mido SWE-ReAct step 至 HDFS（同步测 rollout 侧 counts 写入开销） -> 3 并行配置 × 3 策略 ABBA 配对回放 + 128K Profiler 采样。
- **Phase 3（Layer B 端到端在线 RL 验证）**：挑 2 个代表性配置（如 16K + 128K）跑 5–10 步完整在线 `main_ppo`，校验端到端整步占比与收敛健康度。

---

## 4 层 15 项 Metrics 体系与 Go/No-Go 准则

- **L1 核心性能**：`T_train_total`（含规划与路由读取总耗时）、分阶段耗时及 `Gain_S1_vs_S0` / `Gain_S2_vs_S0` / **`Delta_S2_vs_S1`（含 95% CI 与配对 $p$ 值）**、有效 `Valid_Tok/s/GPU` & `MFU`、Layer B 端到端单步占比。
- **L2 工程代价**：规划器 CPU 耗时（P50/P95/Max）、R3 路由 I/O 耗时与带宽载荷、全集群峰值显存与距 80 GiB 裕度。
- **L3 机理归因**：压行率 `R_compress`、真机同步空泡率 `Straggler_Bubble_%`、MoE 热点不均衡度 `EP_Hotspot_Ratio`（均值/P95）、Profiler 算子占比、代价模型预测 $R^2$ / $\rho$、回退原因分布。
- **L4 护栏**：同批数值等价性（`old_log_prob` / `pg_loss` / `kl_loss` / `grad_norm`）、在线多步 `reward / kl / entropy / grad_norm` 健康度。

**Go / No-Go 决策**：
- **Keep Full**：主流高吞吐配置扣除全部开销后 **`Delta_S2_vs_S1 >= +2.5%`**（$p < 0.05$，同行数 $R$ 下仍显式压低热点/空泡），显存回归 $\le 2$ GiB，数值过关。
- **Keep Lightweight Only**：全矩阵 **`Delta_S2_vs_S1 < +1.5%`**（而 S1 相对 S0 明确受益），则精简移除复杂路由链路。
- **Gated Keep**：仅特定高自由度/强异质工况 $\ge +3\%$ 而高 CP/低 G 场景 $< 1\%$，则默认走轻量、按拓扑与偏斜度自动门控。
