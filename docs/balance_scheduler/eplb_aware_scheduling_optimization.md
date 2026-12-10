# MoE RL 训练 Sample Schedule 极致优化方案（面向 Static EP 主流场景）

> 适用仓库：`verl` V1（`TransferQueue` + `KVBatchMeta` + Megatron / FSDP / VeOmni / AutoModel / TorchTitan）  
> 核心定位：不侵入 Expert 物理重排/复制（独立于 Trainer 侧动态 EPLB），聚焦 **Trajectory / Sample Schedule**，在 **Static EP** 作为长期主流配置的前提下，尽可能消除同步 Straggler、压缩执行行数、最大化端到端训练吞吐；同时通过可插拔 `expert_placement` 接口无缝兼容未来的 step-level EPLB。  
> 实现状态：**Step 1 分层 Profile 与 P0 / P1 / P2 / P3（FSDP2 / VeOmni / HSDP 多后端同步域统一建模 + 普适 Dense/MoE 模型支持）已全部代码落地并完成 8×A100 Megatron + VeOmni 双引擎实测验证**，各步数据与结论详见 [`progress.md`](./progress.md)。

---

## 一、物理执行时间轴与问题本质

在一个 PPO optimizer mini-batch（或单次全批前向推理）中，设集群共有 $D = M \cdot G$ 个 DP rank，划分为 $M = \text{edp\_size}$ 个等大小、互不相交的 EDP shard（EP 组）$\mathcal{D}_0, \dots, \mathcal{D}_{M-1}$，每个 EP 组内有 $G = |\mathcal{D}_g|$ 个 DP rank、物理 EP 并行度为 $P = \text{ep\_size}$。当每个 DP rank 执行 $R$ 个对齐的 micro-batch（execution rows $r = 0, \dots, R-1$）时，真实硬件存在**双粒度同步**：

1. **$2R$ 次 Micro-batch 级同步（作用域 = 单个 EP group $\mathcal{D}_g$ 内部）**：
   - 每个 micro-batch 的每层 MoE 均执行 Forward + Backward 两次 All-to-All Dispatch/Combine 屏障；
   - 进入 MoE 前，同组 $G$ 个 DP rank 对齐 Dense（Attention / Router / Linear）最慢卡；进入 MoE 后，被接收 token 最多的物理 EP rank $p$ 拖慢：
   $$
   J_{r, g} = A_{r, g} + E_{r, g}, \qquad A_{r, g} = \max_{d \in \mathcal{D}_g} F_{\text{dense}}(B_{r, d}), \qquad E_{r, g} = \sum_{l \in \mathcal{L}_{\text{MoE}}} F_{\text{moe}}\!\left(\sum_{d \in \mathcal{D}_g} W_{r, d, l}\right)
   $$
2. **$1$ 次 Mini-batch 级同步（作用域 = 跨全部 $M$ 个 EDP shard 的全局 DP 梯度 `all-reduce`）**：
   - 在全部 $R$ 个 micro-batch 执行期间，不同 EDP shard 之间异步独立；直到 mini-batch 末尾才执行全局同步，因此真实墙钟耗时由最慢的 EDP shard 决定：
   $$
   U_g = \sum_{r=0}^{R-1} J_{r, g}, \qquad T_{\text{mini-batch}} = \max_{0 \le g < M} U_g
   $$
   对应字典序目标（借鉴 [RoutePack (`arXiv:2608.12146`)](https://arxiv.org/abs/2608.12146) Eq. 16）：
   $$
   \operatorname{Score}(x) = \left(\max_{g} U_g,\;\; \sum_{g} U_g,\;\; \max_{r, g} J_{r, g}\right)
   $$

### Static EP 下的数学下界与优化杠杆识别

在固定静态物理映射 $\pi_l$（恒等分块）下，对单个同步窗口，无论样本如何重排，全窗口总需求满足 **RoutePack Eq. 4 不可突破下界**：
$$
\sum_{r=0}^{R-1} \sum_{g=0}^{M-1} \max_{0 \le p < P} W_{r, g, l, p} \;\ge\; \max_{0 \le p < P} \sum_{i \in \mathcal{S}} q_{i, l, p}
$$
我们在 8×A100 (`Qwen3-30B-A3B-Base`) 的 V3 `EDPAwarePack` 实测中发现：
- **单窗口行内 MoE 峰值已逼近理论下界 99.5%–100.0%**（如 `EP=8 static` 下 `short_1k_4k` 理论下界 `1.6859`，V3 已达 `1.6869`；`long_4k_16k` 理论下界 `1.6730`，V3 已达 `1.6730`）；
- **真正的超额红利来自行压缩（`R=6 -> R=5`）与硬件真实 Overhead 匹配**：在变长双峰分布 `long_bimodal_2k_16k` 下，V3 打破等样本数 DP 划分把行数从 `6` 压至 `5`，静态 EP 下直接带来 Forward **`+3.02% ~ +3.67%`**、Full Train **`+2.50%`** 的端到端提速；同时在高显存（`72.6GB / 80GB`）下暴露出 CUDA Allocator 碎片整理抖动（`std=826ms`）。

因此，要把 Static EP 下的 Sample Schedule 做到极致，必须跳出纯解析 FLOPs 近似，按 **“先分层 Profile 建真模型 $\to$ P0 $\to$ P1 $\to$ P2”** 逐步推进。

---

## 二、第一步：分层 Profiling 与精细化 Overhead 建模

### 1. 当前解析代价模型的 4 个误差源
当前 `verl/utils/tensor/edp_aware_packing.py` 采用单卡理论 FLOPs 比值：
$$
A_{r,g} = \max_{d \in \mathcal{D}_g} \sum_{i \in B_{r,d}} \left(\frac{6H}{2C}\frac{t_i}{C} + \left(\frac{t_i}{C}\right)^2\right), \qquad \lambda_{\text{phys}} E_{r,g} = \gamma_{\text{moe}} \frac{3 d_{\text{moe}} \cdot \text{CP}}{L_{\text{all}} C} \cdot \frac{1}{C} \sum_{l} \max_p W_{r,g,l,p}
$$
与真实 GPU 墙钟耗时存在 4 处可被 Profile 量化修复的偏差：
1. **缺少每 micro-batch 固定启动与屏障底噪 $\tau_0$**：每多 1 行 $R$，多出 $48 \times 2 = 96$ 次 All-to-All 屏障和上千次 kernel launch；解析 FLOPs 严重低估了 `R -> R-1` 的收益。
2. **Varlen FlashAttention 的最长单序列尾延迟（`max_i t_i`）**：1 条 16K 序列与 4 条 8K 序列具有相同的 $\sum t_i^2$，但在 SM wave 调度和 Causal Mask 负载分布上耗时显著不同。
3. **All-to-All 非对称双边等待 + Grouped-GEMM 同卡内专家碎片度**：
   - All-to-All 耗时既受接收端最忙卡 $\max_p W^{\text{recv}}_{r,g,l,p}$ 制约，也受发送端远端发包量与跨机带宽制约；
   - 同卡内若总 token 相同但全堆在 1 个局部专家 vs 均匀分布在 16 个局部专家，Grouped-GEMM P50 存在 ~3–5% 差异（`intra_rank_cv` / `max_e`）。
4. **Forward-Only（`old_log_prob`/`ref_log_prob`）与 Full Train（Fwd+Bwd+Full Recompute）算子占比迥异**：开启 `recompute_granularity="full"` 后，Attention 需执行 **2×Fwd + 1×Bwd**，且伴随高显存压力下的 CUDA Caching Allocator 碎片整理（`alloc_retries` / `cudaFree` 同步停顿）。

### 2. 分层 Profile 实验设计
在 8×A100 (`Qwen3-30B-A3B-Base`, Megatron `R3`) 上通过 **PyTorch Profiler + CUDA Events + Megatron Hook + `torch.cuda.memory_stats()`** 采集以下拆解指标（覆盖 `short_1k_4k`、`long_4k_16k`、`long_bimodal_2k_16k`、`ultralong_8k_32k` 的 Forward-Only 与 Full Train，`EP ∈ {8, 4, 2}`）：
- **子阶段耗时拆解（ms & 占比）**：
  1. `Attention`（FlashAttention Fwd/Bwd + QKV/Proj）；
  2. `MoE Router & Token Permute/Unpermute`；
  3. `All-to-All Dispatch & Combine`（通信 + 跨卡同步等待 Wait）；
  4. `MoE Grouped-GEMM`（局部专家计算）；
  5. `Non-MoE Overhead`（LayerNorm / Embedding / LM Head / Loss / Python Launch & CPU Stall）；
  6. `CUDA Allocator GC`（`num_alloc_retries`、`num_ooms`、`reserved_bytes` 抖动）。
- **逐 micro-batch 回归拟合**：记录每个 micro-batch $(r, d)$ 的特征向量 $(\sum t_i,\ \sum t_i^2,\ \max_i t_i,\ \text{num\_seqs},\ \max_p W_{r,g,l,p},\ \text{send\_remote},\ \text{intra\_rank\_cv})$ 与实测每行耗时 $T_{r,g}^{\text{real}}$，用非负最小二乘（NNLS）分别标定 `infer` 与 `train` 两套物理耗时模型：
$$
\widehat{T}^{\text{dense}}(B) = \tau_{\text{dense}} + \alpha_1 \sum_{i \in B} t_i + \alpha_2 \sum_{i \in B} t_i^2 + \alpha_{\max} \max_{i \in B} t_i
$$
$$
\widehat{T}^{\text{moe}}(r, g) = \tau_{\text{moe}} + \sum_{l \in \mathcal{L}_{\text{MoE}}} \Big(\beta_{\text{recv}} \max_p W_{r,g,l,p} + \beta_{\text{a2a}} \max_d S^{\text{remote}}_{r,g,d,l} + \beta_{\text{cv}} \cdot \text{Skew}_{r,g,l}\Big)
$$

---

## 三、分阶段演进路线（P0 $\to$ P1 $\to$ P2）

### P0：单机 + 多机普适高 ROI 优化（行压缩极限 + 显存防抖 + Profile 标定代价）

#### P0.1 紧凑 $R^\star$ 探底：BFD / 2-to-1 装箱合并替代 LPT 探底
- **现状痛点**：当前 `_pack_fixed_cells_lpt` 用 LPT（按 `dense_cost` 均衡）寻找可行行数 $R^\star$，在偏斜/多峰长度分布下常比最优装箱多用 1 行（例如 4K/8K/12K/16K 混合长度时，LPT 把中等序列均匀摊开，导致某条 12K 塞不进而被迫 $R^\star + 1$）。
- **方案**：
  1. 在 Step 1 探底阶段，并行尝试 **Best-Fit Decreasing (BFD)** 与 **First-Fit Decreasing (FFD)**（按剩余容量最小的合法 bin 优先填满），加上轻量 **1-swap / 2-to-1 装箱修复**，找出真正的全局最小可行行数 $R^\star_{\min}$；
  2. 一旦锁死 $R^\star_{\min}$，再把 BFD/FFD/LPT/RandomizedBestFit 多路可行解同时送入 `EDPAwarePair` 与精化阶段，确保**行数最省且均衡最优**。

#### P0.2 Profile 标定的精细化耗时模型（双阶段 + `max_seqlen` + `intra_rank` 修正）
- **方案**：
  - 将 Step 1 Profile 拟合出的 `infer` 与 `train` 两套系数注入 `edp_aware_packing.py`（默认按模型架构自动推导，支持通过 `ProfiledCostModel` / 配置覆盖）；
  - 在 `F_dense(B)` 中加入 `max_i t_i` 尾项（避免把超长序列与极短序列混装在同一行导致 Varlen Attention wave 拖尾）；
  - 当检测到高显存训练（Full Recompute）时自动调整 `Dense/MoE` 比例，使 `old_log_prob` 与 `update_actor` 各自用最贴合真实硬件的权重求解。

#### P0.3 Activation 显存软均衡守卫（根治高显存下的 Allocator GC 尾抖动）
- **现状痛点**：在 `T2-Train` (`72.6GB / 80GB`) 上，V3 将 `R=6 -> R=5` 后，单 iter 均值领先 V2（`32.99s vs 33.07s`），但因个别 micro-batch 接近显存上限导致 1 次 iter 触发 CUDA Caching Allocator `alloc_retry` 产生 `std=826ms` 抖动。
- **方案**：
  1. 定义 cell 级显存峰值代理 $M(B_{r,d}) = \sum_{i \in B_{r,d}} t_i + \eta_{\text{mem}} \sum_{i \in B_{r,d}} t_i^2$（以及该行最忙 EP rank 接收的 routed tokens 峰值 $\max_p W_{r,g,l,p}$——因为 MoE 激活显存与接收 token 数成正比！）；
  2. 在 `plan_edp_aware_pack` 中支持可选软容量余量 `cap_safety_margin`（默认 `1.0` 不牺牲 `R*`，高显存压力下可配 `0.95`）并在同 `R*` 下将 $\max_{r,d} M(B_{r,d})$ 作为精化 tie-breaker 与硬阈值检查，消除高显存碎片抖动。

---

### P1：多机 Static EP 杀手锏——Node-Locality-Aware $G \times G$ DP 槽位亲和指派

- **物理背景**：当集群扩展至多机 Static EP（例如 `EP=16 / 32 / 64`，跨 2–8 个节点，每节点 8 卡），机内 NVLink 带宽（~600–900 GB/s）与机间 InfiniBand 带宽（~50–100 GB/s）存在 **6×–10×** 鸿沟。
- **核心洞察**：
  - 在 `EDPAwarePack` 完成了 `(row r, EDP shard g)` 的 `G` 个 cell 配对之后，这 `G` 个 cell 无论分配给组内哪个 DP rank `d ∈ D_g`，**行内 Dense 峰值 $A_{r,g}$ 和行内物理 EP 峰值 $E_{r,g}$ 均 100% 严格不变**！
  - 然而在 Static EP 下，每个节点 $h \in \{0, \dots, N_{\text{nodes}}-1\}$ 静态持有固定区间的物理卡 $\mathcal{P}_h$。若 DP rank `d` 位于节点 $h(d)$，把 cell $B_k$ 放到 DP rank `d` 需穿越机间 IB 发送的 token 总量为：
    $$
    \text{CrossNode}(B_k,\ d) = \sum_{l \in \mathcal{L}_{\text{MoE}}} \sum_{p \notin \mathcal{P}_{h(d)}} q_{k, l, p}
    $$
- **零副作用精确求解**：
  - 对每个 `(row r, EDP shard g)`，构造 $G \times G$ 跨机通信代价矩阵 $C^{\text{comm}}_{k, d} = \text{CrossNode}(B_k, d)$，直接调用已内置的 `_linear_sum_assignment(C_comm)`（$O(G^3)$，对于 $G \le 64$ 耗时 `< 0.5 ms`）：
    $$
    \sigma^\star_{r, g} = \arg\min_{\sigma \in \mathfrak{S}_G} \sum_{k=0}^{G-1} \text{CrossNode}\!\big(B_k,\ d_{\sigma(k)}\big)
    $$
  - 若 `CP > 1` 且一个 DP rank 跨多个物理节点，则 $\mathcal{P}_{h(d)}$ 为该 DP rank 所覆盖节点的并集（按节点分片比例加权）。
  - **收益性质**：**零计算均衡损失、亚毫秒 CPU 开销、纯白嫖削减多机 IB All-to-All 流量**（在多 domain RLHF 场景下，单机内路由局部性可显著提升，跨机通信预计可降 **10%–30%**）。
  - **工程接入**：`DispatchInfo` 增加可选 `node_id: int | None`（或由 `ep_rank // local_world_size` 自动推导），Trainer 零额外通信即可获知每张卡的物理节点归属。

---

### P2：算法天花板深化（MoE-Aware 初始装包 + `PP > 1` Per-Stage 建模 + 跨 Mini-batch 分层）

#### P2.1 MoE-Aware Anti-Collision 初始装包（打破“先装包、后拆弹”）
- **现状痛点**：当前 Step 1 装包仅看序列长度与 Dense cost，两条同热点短轨迹极易落入同一 cell，之后完全依赖 Step 3 的局部单轨迹 Swap 去拆解。
- **方案**：在构造 `K = R* * D` 个 cell 的额外候选种子中，引入 **Anti-Collision Best-Fit**：对每个待装入样本 $i$，在所有满足容量 $\le C$ 的可行 cell 中，综合评分：
  $$
  \text{BinScore}(k, i) = \Delta F_{\text{dense}}(k, i) + \eta_{\text{col}} \cdot \frac{\langle \bar{q}_k,\ \bar{q}_i \rangle}{\|\bar{q}_k\|_2 \|\bar{q}_i\|_2}
  $$
  刻意把路由方向正交/互补的短轨迹打包到同一 cell 内，使每个 cell 自身的路由分布从出生起就更平缓，直接压低后续 `EDPAwarePair` 的尖峰与 `p95`。

#### P2.2 `PP > 1`（及 VPP）Per-Stage 瓶颈建模
- **现状痛点**：当前目标将全部 $L$ 层的 $\max_p W_{r,g,l,p}$ 直接相加（对 `PP=1` 完全精确）；但当超大 MoE 模型开启 `PP > 1`（如 64K/671B 模型 `PP=4/8`）时，每层归属不同 PP stage $s \in \{0, \dots, \text{PP}-1\}$，稳态 1F1B 的吞吐瓶颈由最慢的那个 PP stage 决定：
  $$
  E^{\text{PP}}_{r, g} = \max_{0 \le s < \text{PP}} \sum_{l \in \mathcal{L}_s} \max_{0 \le p < P} W_{r, g, l, p}
  $$
- **方案**：为 `plan_edp_aware_pack` 增加可选参数 `pp_layer_splits: Sequence[Sequence[int]] | None`（自动按 `pp_size` 与 `vpp_size` 切分各 stage 负责的层区间），直接以 Per-Stage 瓶颈替代全层求和，避免某一个 PP stage 热点扎堆造成全流水线气泡。

#### P2.3 跨 Mini-batch 长度/路由分层（Stratified Unit Construction）
- **现状痛点**：当一个 rollout train batch 被切分成 $K_{\text{mb}} > 1$ 个 PPO mini-batch（`ppo_mini_batch_size < train_batch_size`）时，纯随机 shuffle 可能导致部分 mini-batch 恰好分到偏多长序列（触发局部 `R+1`）或同类热点 domain 扎堆（抬高单个 mini-batch 的 Eq. 4 下界）。
- **方案**：在 `trainer_base.py:_balance_batch` 构建 `units`（严格保持 `fixed_sample` UID 完整与无偏统计语义）时，支持可选的 **长度分层轮转分桶**（先按组长度分层，再在层内随机打乱后均匀发牌到各 `unit`），让每个 mini-batch 拿到几乎一致的长度分布与更低的行数 $R^\star$，同时保留充分随机性不损害 RL 收敛。

---

### P3：多后端同步域统一建模（Megatron / FSDP2 / VeOmni / HSDP / ZeRO-2）与普适 Dense/MoE 支持

> 状态：**已完成全链路代码实现、8×A100 VeOmni 实测标定与二次调优**（2026-12-09；详见 [`progress.md`](./progress.md) Step 7）

#### 1. 问题背景：为什么 Megatron 的“EDP 组间异步”假设在 FSDP2 / VeOmni 下不再成立？

前序（Milestone 0 $\to$ P2）建模基于 Megatron-Core 的执行特性：**全量 bf16 权重在 mini-batch 开头一次性聚齐并常驻 GPU**，因此在 $R$ 个 micro-batch 期间仅存在单个 EP 组内的 `all_to_all`，不同 EDP shard 之间完全异步、直到 mini-batch 末尾才做 1 次全局梯度 `reduce_scatter / all_reduce`。

核对 `verl/workers/engine/` 下各非 Megatron 后端的真实实现后，发现参数分片（ZeRO-3 / FSDP2）会引入**跨所有 DP 与跨所有 EDP 的逐 micro-batch、逐层集合通信同步**：

| 后端引擎（`verl` 源码位置） | Dense 层权重分片与微批内通信 | MoE 层权重分片与微批内通信 | 微批间梯度同步（`no_sync`） | 不同 EDP Shard 在 $R$ 个微批内是否锁步？ |
| --- | --- | --- | --- | :---: |
| **Megatron**<br>(`megatron/transformer_impl.py`) | 参数 `all_gather` 仅在 optimizer step 开头执行 1 次，微批内权重常驻 | 仅 EP 组内 `all_to_all`（每微批每层 2 次） | 仅 mini-batch 末尾 `reduce_scatter` 1 次 | **否（完全异步）** |
| **FSDP2 / FSDPTurbo**<br>(`fsdp/transformer_impl.py:483,665`, `fsdp_turbo_impl.py`) | `reshard_after_forward=True`（ZeRO-3）时，**每个微批 $r$、每层 $l$** 前/反向均在 `fsdp_size` 域内做 `all_gather` | EP 组内 `all_to_all` + 跨 EDP 的 `ep_fsdp` 域每微批每层 `all_gather` | 默认 `use_no_sync_for_gradient_accumulation=True`（延迟 `reduce_scatter` 至最后微批），**但每微批每层 `all_gather` 仍存在** | **是（同 FSDP 域内逐层锁步）** |
| **VeOmni**<br>(`veomni/transformer_impl.py:210,454,554`) | `enable_full_shard=True` 时，**每个微批 $r$、每层 $l$** 在 `dp_shard_size` 域内做 `all_gather` | EP 组内 `all_to_all` + `ep_fsdp` 域每微批每层 `all_gather` | 当前 `forward_backward_batch` 未包 `no_sync`，反向阶段每个微批每层还附带 `reduce_scatter` | **是（强逐层锁步）** |
| **HSDP（Hybrid Shard）**<br>(`1 < fsdp_size < DP`) | `all_gather` 仅在各 `dp_shard` 副本组内执行；不同 `dp_replicate` 副本间无 `all_gather` | 同理仅在各 `dp_shard` 副本内锁步 | `no_sync=True` 时跨 `dp_replicate` 仅 mini-batch 末尾同步 | **域内锁步、域间异步** |
| **FSDP ZeRO-2**<br>(`reshard_after_forward=False` + `no_sync=True`) | 仅微批 `r=0` 做 1 次 `all_gather` 后权重常驻，后续 `r=1..R-1` 不再 `all_gather` | 同上 | 仅最后微批 `reduce_scatter` | **除首尾外基本异步（近似 Megatron）** |

**传递闭包屏障效应**：在 FSDP2 Full-Shard / VeOmni 下，于每个 micro-batch $r$ 的每一层 $l$：
- Dense 层的 `all_gather` 将同 FSDP 域内的全部 DP rank 绑定同步；
- MoE 层的 `all_to_all` 绑定单 EP 组内 $G$ 个 DP rank，而 `ep_fsdp` 权重的 `all_gather` 又把跨 EDP 组的对应物理卡绑定同步；
- 即使开启 1 层异步 prefetch，只要任意两个 EDP 组进度差超过 1 层，快组便会在下一层 `all_gather` 阻塞。因此**同 FSDP 域内的所有 EDP shard 退化为逐 micro-batch（乃至逐层）锁步屏障**。

#### 2. 当前 Megatron 导向设计在 FSDP2 / VeOmni 下的 4 个失效点
1. **P0.3 跨 Shard 独立同质层排布 & 整行交换反向失效**：Megatron 下允许 Shard 0 跑 `[16K,16K,16K,12K,8K]`、Shard 1 跑 `[16K,16K,12K,12K,8K]`（各自累和均衡）；但在 FSDP2/VeOmni 全域锁步下，Row 2（16K vs 12K）与 Row 3（8K vs 12K）会产生双向 `all_gather` 干等，总耗时反而恶化。
2. **MoE 峰值无法跨行互补抵消**：Megatron 下 Shard 0/1 在 Row 0/1 上呈 `(1.45, 1.25)` 与 `(1.25, 1.45)` 时无损；但在 FSDP2/VeOmni 下每行均被更慢的 shard 拖死，变成 `1.45 + 1.45 = 2.90`。更精细地，若层间无足够 prefetch 缓冲，甚至出现逐层锁步（$\max_g$ 落入 $\sum_l$ 内部）。
3. **P0.4 按 EP Shard 独立 `largest_first` 行序会破坏对齐**：同 FSDP 域内的不同 EP shard 若独立重排行号，会人为制造跨 shard Dense 错位。
4. **每微批固定底噪 $\tau_0$ 进一步放大（利好行压缩）**：FSDP2/VeOmni 每多 1 行 micro-batch 需额外多执行一整遍全模型参数 `all_gather`（VeOmni 还多 `reduce_scatter`），使 P0.1 BFD 压缩 $R^\star$ 与 P2.3 跨 Mini-batch 长度分层的边际收益比 Megatron 更加显著。

#### 3. 大一统架构设计：解耦 `ep_groups` 与微批同步域 `sync_groups`

无需为 Megatron 和 FSDP/VeOmni 维护两套代码，只需将原有隐式假设的 **“EP 组 == 微批同步域”** 拆解为两个正交拓扑概念：
1. **`ep_groups`（$M$ 个 EP 组 $\mathcal{D}_0, \dots, \mathcal{D}_{M-1}$）**：定义 MoE token 经 `all_to_all` 汇聚的计算域（保持不变）。
2. **`sync_groups`（$C_{\text{sync}}$ 个微批级同步域 $\mathcal{G}_0, \dots, \mathcal{G}_{C_{\text{sync}}-1}$，其中 $\mathcal{G}_c \subseteq \{0, \dots, M-1\}$ 是同属一个微批同步连通分量的 EP 组集合）**：
   - **零配置自动发现**：`DispatchInfo` 增加可选字段 `fsdp_sync_group_id: int | None`（Megatron 与 `reshard_after_forward=False & no_sync=True` 的 ZeRO-2 置 `None`；FSDP2 / VeOmni / TorchTitan / FSDPTurbo 在每微批存在 `all_gather` 或 `reduce_scatter` 时注册对应的 FSDP shard group ID）；
   - Trainer 侧对所有 worker 的 `(ep_group_id, fsdp_sync_group_id)` 做一次 **Union-Find 并查集求连通分量**，自动生成 `sync_groups`：
     - **Megatron / ZeRO-2**：`sync_groups = [[0], [1], ..., [M-1]]`（$C_{\text{sync}} = M$，完全退化为现有模型，100% 行为等价）；
     - **FSDP2 / VeOmni Full-Shard（`fsdp_size = DP`）**：`sync_groups = [[0, 1, ..., M-1]]`（$C_{\text{sync}} = 1$，全域锁步）；
     - **HSDP（如 `EP=4, fsdp_size=8, DP=16`）**：`sync_groups = [[0, 1], [2, 3]]`（$C_{\text{sync}} = 2$，副本内锁步、副本间异步）。

#### 4. 统一后的双粒度数学目标函数
对第 $c$ 个同步域 $\mathcal{G}_c$（覆盖 DP 集合 $\mathcal{S}_c = \bigcup_{g \in \mathcal{G}_c} \mathcal{D}_g$）的第 $r$ 个 micro-batch 行，结合 FSDP2 `forward_prefetch` 带来的 1–2 层弹性缓冲，统一采用**逐行锁步（`sync_row`）**建模：
$$
A_{r, c} = \max_{d \in \mathcal{S}_c} F_{\text{dense}}(B_{r, d}), \qquad E_{r, c} = \frac{1}{C}\max_{g \in \mathcal{G}_c} \sum_{l=0}^{L-1} \max_{0 \le p < P} W_{r, g, l, p}
$$
$$
J_{r, c} = A_{r, c} + \lambda E_{r, c}, \qquad U_c = \sum_{r=0}^{R^\star - 1} J_{r, c}, \qquad \operatorname{Score}(x) = \Big(\max_{0 \le c < C_{\text{sync}}} U_c,\;\; \sum_{c=0}^{C_{\text{sync}}-1} U_c,\;\; \max_{r, c} J_{r, c}\Big)
$$
当 `PP > 1` 时，上述 $\sum_l$ 自动复用 P2.2 的 `_reduce_layer_peaks(..., stage_slices)` 替换为按 PP stage 取 $\max_s$，两者完全正交。

#### 5. 求解器各算子的自适应行为设计

| 阶段 / 算子 | Megatron / ZeRO-2（$|\mathcal{G}_c| = 1$） | FSDP2 / VeOmni / HSDP（$|\mathcal{G}_c| > 1$） |
| --- | --- | --- |
| **Step 1：$R^\star$ 压缩** | `LPT -> BFD -> FFD` | 相同（因 $\tau_0$ 含全模型 `all_gather`，少 1 行收益更大） |
| **Step 2：Dense Tier 种子** | `_build_shard_tier_aligned_grid` 允许跨 EDP 错位 | 同一 Sync Domain $\mathcal{S}_c$ 内全部 DP 严格对齐同 Dense Tier（仅在不同 Sync Domain 如 HSDP 副本间允许错位） |
| **Step 2：`EDPAwarePair`** | 最小化 $(\max_g U_g,\ \Delta J_{r,g})$ | 最小化 $(\max_c U_c,\ \Delta J_{r,c})$，在同一行 $r$ 内跨所有 $g \in \mathcal{G}_c$ 协同拉平物理峰值与 Dense 峰值 |
| **Step 3：精化算子** | 跨 EDP 整行交换 + 跨 EDP Cell 交换 + 组内 Hungarian + 单轨迹精化 | - 整行交换仅在不同 Sync Domain $c_1 \ne c_2$ 间执行；<br>- **新增“同 Row 跨 EDP 组 Cell Swap”**：将行 $r$ 内最忙 EP 组 $g_1$ 的重 cell 与同一行较轻 EP 组 $g_2$ 的同 Dense 档 cell 互换，在不破坏行内 Dense 对齐的前提下直接削平 $\max_{g \in \mathcal{G}_c} \max_p W_{r,g,l,p}$ |
| **Step 3.5 (P1)：多机节点亲和** | 同 `(r, g)` 内 $G \times G$ 匈牙利匹配 | **完全不变**：同 `(r, g)` 内置换保持 $A_{r,c}$ 与 $E_{r,c}$ 严格不变，零副作用 |
| **Step 4：行序排布** | `PP==1` 按 EP shard 独立 `largest_first` | `PP==1` **按 Sync Domain $c$ 同步 `largest_first`**（域内所有 EP shard 共享同一 `row_order`，绝不制造错位 `all_gather` 等待）；`PP>1` 全局 `small_big_small` |

#### 6. 8×A100 VeOmni 实测标定与二次优化结论（已完成）
1. **14 点单微批 NNLS 硬件标定（`Qwen3-30B-A3B-Base`, Full-Shard `fsdp=8, EP=4`）**：
   - **Forward-Only**：$R^2 = \mathbf{0.99974},\ \text{MAPE} = \mathbf{0.80\%}$，$\tau_0^{\text{fsdp}} = \mathbf{226.6\text{ ms}}$（较 Megatron `130.0 ms` 高 **`+74%`**）；
   - **Full Train (Fwd+Bwd+GradCkpt)**：$R^2 = \mathbf{0.99993},\ \text{MAPE} = \mathbf{0.48\%}$，$\tau_0^{\text{fsdp}} = \mathbf{688.0\text{ ms}}$（较 Megatron `366.8 ms` 高 **`+88%`**），印证全模型参数 `all_gather + reduce_scatter` 使压缩 1 行微批的收益比 Megatron 更大。
2. **逐行锁步（`sync_row`）胜出并移除过设计的 `sync_layer` 分支**：
   - 在默认 `forward_prefetch=True` 下，6 组 Full-Shard 实测均值：`megatron_assumed` `+1.61%` | `sync_layer` `+2.16%` | **`sync_row` `+2.50%`（6/6 全正，Train `long_bimodal` 达 `+6.18%`，净胜 Megatron 假设 `+2.81 pp` / `-1,003 ms`）**。`sync_row` 已充分贴合 FSDP2 1–2 层 prefetch 弹性缓冲的真实硬件行为，故已彻底删除冗余的 `sync_layer` 实现及 `sync_lockstep_granularity` 参数，并完成 `_edp_aware_pair_cells` 任意 `sync_groups` 的 $O(1)$ 单调缓存向量化。
3. **普适 Dense / 混合 / MoE 架构支持实测**：
   - 新增 `ModelCostSpec.from_hf_config(hf_cfg)` 自动推导任意 Dense / MoE / 混合+共享专家模型的精确 Dense/MoE 代价比例；
   - 在 VeOmni **纯 Dense 模式（`EP=1, fsdp=8, expert_counts=None`）** Full Train 下，`long_bimodal_2k_16k` 直接取得 **`+6.67%`（`-2.08s`, `std` 从 `249ms` 降至 `43ms`）**，CPU 规划耗时仅 **`4.5 ms`**。

---

## 四、验证与迭代准则

每一阶段（Profile $\to$ P0 $\to$ P1 $\to$ P2 $\to$ P3）均遵循 **“假设 $\to$ 真机 Profile/实验验证 $\to$ 量化数据记入 `progress.md` $\to$ 单测与规范全绿”** 闭环：
1. **核心评估指标**：端到端中位/均值耗时（ms）与吞吐（tok/s）、微批行数 $R^\star$、耗时方差 `std_ms`、物理 EP straggler（weighted mean & p95）、跨机通信量（P1 模拟与多机实测）、峰值显存 & `alloc_retries`、CPU 规划耗时（ms）；
2. **红线原则**：
   - 数学严格等价（所有样本 100% 覆盖、mini-batch 成员不变、全局 loss 归一化严格不变）；
   - 单窗口 CPU 规划耗时控制在 **$< 80\text{ ms}$**（占单步 GPU 时间 `< 1%`）；
   - 任何优化必须有真机数据支撑，绝不引入负优化或额外显存 OOM 风险。
