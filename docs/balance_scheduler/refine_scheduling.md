# EP-aware micro-batch 调度：审查结论与精化顺序

**建议保留统一的行计划，先不要把完整路由搜索作为通用默认。** 当前最有实证的收益是：在不改变 optimizer mini-batch 成员的前提下，用较少的非空执行行容纳同一批轨迹。`ep_groups`（路由汇聚）与 `sync_groups`（近似锁步）值得分开建模；但 `Score` 不是实测墙钟。建议先保证调度不改变训练目标，再按预计净收益决定是否为 R3 路由付费。

12 月 9 日的结论来自审查和实验；**12 月 10 日已实现并验证第一步，第二至第五步仍是待办**。原设计见[优化方案](./eplb_aware_scheduling_optimization.md)，反例和本次验收见[逐步审查日志](./review_progress.md)。下面按落地顺序排列，而非沿用原方案的 P0/P1 编号。

## 第一步：让 controller 只生成目标 worker 真能执行的计划

**落地结果。** V1 无新增用户配置。old/ref/update 只使用目标 mesh 在 `TrainingWorker.reset` 后发布的阶段合同。有可执行合同、但个别窗口没有可信 R3 计数时，该窗口只按长度规划；无合同、静态切分、dynamic CP、不可拆组或候选违反硬约束时，整个阶段沿用原切分。更新前会核验本次派发的所有 optimizer 窗口；已写入的 optimizer 状态并不具备任意运行时失败回滚能力。

1. **在存储边界规范化路由数据。** `agent_loop_tq` 写每条 `[L,E]`，不能假定 TQ 读出的 `[N,L,E]` 是 strided tensor。`_fetch_eplb_expert_counts` 对 nested 先 `unbind`，逐条验证形状、层编号/专家空间、非负整数，再 `stack`；已有 dense 输入直接校验。按真实 key 顺序填入对应槽位，padding 行为零。缺字段、旧数据、计数不齐或角色不匹配，按整个窗口改用长度计划并记录原因；不要把通信错误一律吞成“没路由”。关闭功能、验证集或没有消费者时不生成 counts。需要时分 token 块累计一次；同一批的不同阶段可按 `(partition, keys, route_version)` 复用逻辑计数，不能按样本数猜缓存命中。
2. **由实际 engine 在注册 mesh 时发布每阶段的执行约束。** 一个小的 `PhasePackingSpec` 即可：role/mesh、动态或静态、实际可用 token cap（明确是否已含 CP/SP）、行数最小值和整除数、不可拆分组、DP/EP/同步组、实际 PP 层布局、路由来源/版本。不支持的字段允许缺省，区分“确定没有同步”和“未知”。不再从 actor 的配置树推断 ref、Turbo、VeOmni、AutoModel、Titan 的执行参数。独立 ref 查询 `"ref"`；`ref_in_actor` 查询 `"actor"` 并服从 actor **推理** cap。静态微批或 dynamic CP 有自己的切分器时先沿用它。模型结构、预测路由也应取执行角色，而不只是换一个 cap。
3. **分开 PP 层布局与可执行行数。** VPP 是模型块数，不是微批数的除数。对于原生 MCore 0.18，纯 PP 没有额外整除要求，非空 `R < PP` 也合法。交错 VPP 取实际 `G=microbatch_group_size_per_vp_stage`，规划、worker 和执行入口同用 `PP ≤ G ≤ R` 且 `R % G == 0` 或 `R % G ≥ PP`。默认 `G=PP` 自然退化为严格整除；例如 `PP=4,G=6` 可取 `R=10`，不能取 `R=9`。调用方额外声明的严格 divisor 仍取交集。未知替换调度器不假定支持原生尾组，也不发布相应预打包合同。非均匀 PP、交错 VPP、稀疏 MoE 的代价打分仍使用真实 transformer layer → 物理 stage 映射，允许空 stage，不从 `G` 猜层布局。
4. **把结构约束留在规划期，更新入口只核一次。** controller 检查 key 覆盖、窗口成员、各 DP 等行数、非空 cell、cap 和行数可行域，随 update 发送各窗口的 DP-major 长度、分片边界和校验值。worker 在首个 optimizer step 前从实际输入取一次长度，核对整份计划；所有 rank 用一次定长 `MAX(int64[3])` 同意或拒收。之后每个 epoch/window 只用进程内已核验的边界切片，不再为准入收集 Python 对象、扫描 token 预算或投票。推理仍按阶段单独验一次，未启用调度的调用保持原路径。输出仍按 key 回写；不改变损失/梯度所需的通信。

**验收**：TQ 0.1.12 真正 pack/get 过的 counts（含/不含 padding、缺字段、旧 dense 输入）；独立 ref/LoRA ref 不同 cap、静态 ref、嵌套 CP 配置；`PP=4,VPP=2,divisor=4` 的 infer/update；畸形 plan 不被静默执行。用控制器注册名和 worker 实际入口串起来测，不能只调 planner。

## 第二步：保证“换执行顺序”不变成“换训练目标”

- **先切 optimizer 窗口，再在窗口内规划。** 固定 `fixed_trajectory` 或 `fixed_sample` 的既有成员、UID 所属窗口、padding 和 epoch shuffle。`build_balancing_units` 的全局长度分层应是独立的采样策略，默认不随 EP-aware 开关开启；`shuffle=False` 不跨窗发牌。即便同一 UID 不被拆分、全 epoch 覆盖一致，Adam/PPO 的每次更新看到的样本也可能不同。若单独评估分层采样，需对尾批、长度/领域相关性和收敛另做对照。
- **用全局分母约束 ragged DP。** 对 token 加权目标用整窗口的有效 token 数，对等权轨迹目标用整窗口的有效轨迹数；DP 若平均梯度，局部贡献相应乘 DP 度，不能再平均各 rank 的局部均值。`geo_mean` 应在每条轨迹内算几何均值后按有效行求和归一；`seq-mean-token-sum-norm` 的 horizon 在切分前固定，不随局部 padding 宽度变。对依赖 batch 内排序、统计量或自定义 loss 而尚未证明切分不变的路径，保持原分区/切分。仅改 `global_batch_size` 元数据不够，loss 必须消费它。
- **单独检查模型是否对切分不变。** R3 固定 top-k，不固定启用 expert capacity 后哪些 token 被丢弃。微批级 token dropping 可以让同四个 token 的有效派发从 2 变 4；依赖微批统计的 router aux loss 也需要独立验证。不应仅因“R3 已开”就重打包这些训练配置。未记录的 top-k、合成 padding、CP 对齐填充要区分「不贡献 loss」和「硬件不执行」：可以对有效训练数据统计补零，但成本模型应另计执行/未知负载，不把补零称为物理真值。
- **回归测试比对参数，不只检查训练没有报错。** 同一初始状态、固定 replay，比较原计划与新计划的每 key log-prob、loss、全局归约后的梯度及一次 `optimizer.step` 后参数（浮点容差，控制 dropout/随机数）；覆盖 DP 不等样本数、全 mask/padding 行、部分尾批、多 epoch、不同 loss 聚合及 actor/critic 的单位边界。对不同随机数消耗顺序，不宣称逐 bit 一致。固定样本数与样本覆盖不能替代梯度验证。

## 第三步：以能力而非 backend 名称分层

**通用能力是长度装箱；EP 物理代价和 R3 是可选能力。** 保持一套 `Plan(cells[dp][row], role, window, layout_version)`；发现不到 EP、没有可靠 replay、后端不提供物理映射时，长度计划仍有用。原有合法 baseline 应始终可选；`DP=1`、非嵌套拓扑、需 worker 每 epoch shuffle、仅执行旧 trainer/critic 等情形不要标记成“已启用物理均衡”。`EP_SUPPORTED_STRATEGIES` 的名称白名单不证明训练使用了 EPLB 或 R3。

- **Megatron / MindSpeed**：普通 static EP、固定 CP 的 R3 是首要优化对象。聚合单位是实际 EP 成员投影到逻辑 DP，不是固定每组等于物理 EP 卡数。Megatron-FSDP、动态 CP 和 NPU 分开报告，不能套用普通 CUDA PP=1 的时间轴。
- **FSDP1、FSDP2、VeOmni**：分别按 forward-only 与 F/B 交替的实际 collective 确定域。FSDP1 的 no-sync 结论不能直接搬到 FSDP2；FSDP2 需考虑 backward 后 reshard。VeOmni full-shard 和 HSDP 应区分 shard/replicate，同进程多角色不能借用另一 engine 的全局 state。原生 FSDP 的长度能力与 VeOmni 的 R3 能力分别验收。
- **FSDPTurbo**：先修冷启动的设备兼容层导入顺序，再把 dense FSDP、专家 EFSDP 和训练时的梯度通信都纳入域；上游的 CUDA 冒烟不代表已测 Ascend 的真实 EP 训练。**AutoModel** 应从实际 `device_mesh`（包括已创建的 flattened alias）/策略取组，并对支持的 NeMo 版本做合同测试。**TorchTitan** 应复用执行时的 `ParallelDims`，含 `spmd_backend`；PP 推理的上游限制不能由 planner 绕过。
- **同步域描述**：按 phase 返回多条实际通信组成员集合或可区分的组 ID（dense 参数、expert 参数、梯度等），再投影到 DP 做并查集；单一 group ID 表达不了交叉的 FSDP 和 EFSDP。异步 prefetch、PP 气泡、collective overlap 会使 `sync_row` 只是一个代价近似。漏边通常导致选错计划，不意味着当前设计一定死锁；不同 rank 执行不同行数才是另一类执行合同错误。

**验收**：同一窗口每个后端先验证 legacy/预打包执行、映射和输出，再按支持情况验证 EP 组、R3 确实替换 router，以及一次实际训练更新。小模型多进程记录真实 collectives 与声明域对照，至少含 Full-Shard、HSDP 和交叉 EFSDP。后端本身不支持的功能写为“不适用”，不把缺 NPU、单机试验或仅 import 写成全平台验证。

## 第四步：static EP 默认先试便宜候选，再决定要不要路由精化

建议用户界面先保留一个开关（当前是 `trainer.v1.eplb_aware_balance`，默认关闭）；正确性验收后，开启时内部自动选择下述 A/C/B。不要让用户为了同一个负载手动猜 search passes、同步域或 MoE 权重。

1. **A：实际 legacy baseline。** 保留原窗口、当前模型 H 的长度代价、原 DP 及 worker 切分；`dense_base_score` 是 planner 自己的固定行网格，**不是**这个基线。比较计划前先估计/复用 A 的真实行数及耗时；不能为了决定“省规划”先运行一遍完整 B。
2. **C：快速长度装箱 + 同步域对齐。** 从 `R_lb = round_up(max(min_rows,ceil(sum(t)/(D·C_tok))), divisor)` 起找合法非空网格；单条超 cap、`R·D>N` 等要有明确结果。加入不强制前 `K` 项分居的标准 BFD/FFD；若用的箱子少于 `K` 且 `N≥K`，可拆多样本箱补足非空箱。保留 LPT 候选；小窗口或临界不可行处用有预算的对称剪枝回溯。大窗超时返回 incumbent，并区分“已证不可行”和“未找到”，不称启发式结果 `R*` 为全局最小。执行侧可直接复用现有无 counts 快路径；代价模型须区分“MoE 没有 counts”与“模型没有 MoE”，不要把 routed FFN 当全层 dense FFN。
3. **B：只在有可信、可利用的路由不均衡时精化。** R3 + static EP 下，以真实映射把每条逻辑需求 `q[i,l,e]` 投影到接收 rank。等量连续分块必须由引擎确认；`E=P` 的恒等映射也算物理映射。成本先看 `A/C` 可达到的行数、同步域 Dense 拖尾，再看可消除的路由峰值。举例：固定映射、同一组固定样本时，逐层 `sum_r max_p W[r,l,p] − max_p sum_r W[r,l,p]` 是当前计划距静态下界的**上限空间**，不是一定能省下的时间；允许换组时要对整个可换窗口重算下界。已接近下界、counts 获取贵、超长 attention 主导时可停在 C 或 A。已知热点互补且预计收益高时，锁住可行候选，按剩余时间预算做配对/交换。跨节点亲和仅在真实 mapping 和节点权重已知时启用，由**最终 cells**重算流量；零流量不能当“无拓扑”哨兵。
4. **用净毫秒选方案，不以行数或 `Score` 单独决策。** 以同设备/引擎/phase/重算/拓扑的 profile 为先验，估计 `T_engine ≈ R·τ + max_c Σ_r (A_ms[r,c]+E_ms[r,c])`；PP 必要时用实际 stage 的流水时间。只比较校准成毫秒的量。比较 `T_engine + 未被重叠的采集、TQ、规划、下发时间`，且不突破 token/显存约束。较少行通常有利但不绝对：重行、专家接收峰值、PP 填排空或 allocator retry 可抵消启动成本。保留 A、C，必要时比较相邻的合法行数，而不是为省一行硬选最挤的计划。冷启动优先便宜解；按历史误差留出收益余量、设 CPU 截止时间，样本外观测不到净收益就回退。`largest_first` 是候选行序，不是 OOM 防护；显存评估须含有效 token、接收峰值、重算和实测余量。

**为什么这个顺序有根据**：本轮 static EP4 的双峰输入，B 将 6 行压至 5 行，计入 CPU 后四对平均延迟下降 5.53%；短序列 A 已到 11 行下界，B 四对平均反而慢 1.04%。另一次同进程三臂消融，C 和 B 都压至 5 行，C 的规划中位 1.25 ms、B 为 140.48 ms，两者对 A 均有净收益。C 对 B 的差值跨零，不能据此删除 B，亦不能把压行收益单独归因给 MoE。A100 的固定系数、一次 NNLS 拟合和少量同窗重复不构成对其他设备/模型的普适保证。

### 简化前的参数盘点：换模型、设备或后端时到底调什么？

范围是 V1 old/ref log-prob 和 actor update；固定训练语义、并行配置和精度，不做整套训练系统的调参。以下是对**当前接口**的盘点和后续收敛建议，没有新增 YAML 项。

**用户可设置的量分三类：**

1. **容量（可行域，不是权重）**：`actor_rollout_ref.actor.ppo_max_token_len_per_gpu` 管 update，默认 `16384`；`actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` 管 old log-prob 和复用 actor 的 LoRA ref；`actor_rollout_ref.ref.log_prob_max_token_len_per_gpu` 管独立 ref。后两项默认引用 actor 的值，缺省回退 `16384`，不是必须独立填三次。给的是**每卡**值，worker 会乘实际 CP/SP。换显存、模型、精度、重算或分片策略时先复核这些值。用真实长短混合和高接收负载窗口，比较可运行候选的峰值显存、allocator retry 和净耗时；不要把默认值或最大不 OOM 的值当最优。
2. **目标权重（当前唯一公开项）**：`trainer.v1.eplb_pack_moe_weight=1.0`，有限且非负。它乘在估算的 MoE 系数上，**不是最终的 λ**，也不是 MoE 时间占比；infer/update 共享一个覆盖值。增大它表示更愿意为降低专家接收峰值而牺牲一些 Dense 对齐。没有可信 counts 时改正数没有作用；设为 `0` 会走无路由成本分支，连 Dense 系数选择也可能变化，所以 `0` 是长度路径对照，不是单独移除一项的严格消融。
3. **搜索预算（影响找解开销，不改变最终评分定义）**：`trainer.v1.eplb_pack_num_seeds=2`（整数 ≥1）和 `trainer.v1.eplb_pack_refine_passes=2`（整数 ≥0）。前者默认是在确定性候选外再试一个随机种子，后者是主精化轮数，设 0 仍有确定性整理。只在规划明显占关键路径或更多搜索显示净收益时比较 `(1,0)` 与 `(2,2)`；没有按 GPU 型号必调的 seed 数，也没有已实现的毫秒 deadline。

**当前模型内部还有哪些硬件假设？** 固定窗口、固定行数 \(R\) 和物理映射时，把代码中公共归一化因子 \(C^{-2}\) 去掉，单行同步域代价可写成
\[
  \max_d\bigl(Q_d+\alpha L_d\bigr)+\beta M,\quad
  L_d=\sum_{i\in B_d}t_i,\quad Q_d=\sum_{i\in B_d}t_i^2 .
\]
这里 \(M\) 是**未除以 \(C\)** 的路由峰聚合，含已有 EP/sync/stage 规则；\(\alpha=\texttt{dense_linear_coeff}\)，\(\beta=C\lambda\)。三个字典序目标（最慢域、所有域之和、最慢行）没有三套可调权重。若实测系数分别为 \(a_1,a_2,b_{\rm recv}\)，统一到逐 token 的单位且 \(a_2>0\)，影响此代理排序的独立比例只有 **\(\alpha=a_1/a_2\)、\(\beta=b_{\rm recv}/a_2\)**；无路由路径只有前者。绝对时间尺度不影响同窗排序。

- 当前 \(\alpha\) 不是 YAML 旋钮：结构项来自模型头数、head dim、Dense/shared FFN 等；`_MOE_PER_TOKEN_OVERHEAD_H=6.6` 或 `_DENSE_PER_TOKEN_OVERHEAD_H=2.0` 乘以 hidden size 进入线性项；训练再乘 `_TRAIN_LINEAR_SCALE_VS_QUAD=0.632`。此比例源于带重算的训练测量，但实现只区分 forward-only / update，不按每种重算策略重新选择。
- 当前 \(\beta\) 由模型结构、实际 SP/CP、投影方式和公开的 MoE 乘数决定；内部 `_FWD_MOE_HW_FACTOR=1.84`、`_TRAIN_MOE_HW_FACTOR=1.29` 是阶段硬件先验。缺显式 `ModelCostSpec` 时的 `0.5` 折算及缺维度的估算属于 fallback，不是另一套用户权重。以上五个具名经验常数都不是可直接覆盖的训练配置；历史方案中的 `c_lin=17.5/11.0`、`phase_moe_scale=0.92/0.65` 也不是当前 YAML 键。
- `eplb_aware_balance` 是开关（默认关），`eplb_trainer_mode` 是事实（默认 `static`）；模型维度、top-k、placement、EP/sync 域、PP/VPP 行数规则均应从真实执行配置读取。PPO mini-batch 大小、shuffle 等会改变训练窗口，不应拿来拟合代价。节点亲和、行序、启发式 tie-break 常数也不是用户的硬件标定项。

**建议的最小接口（尚未实现）**：普通用户保留现有阶段 token cap 即可；对追求最优的部署，按模型、设备/互联、后端/拓扑、精度/重算和阶段离线标定上述两个比例，保留 `moe_weight` 作为专家覆盖或消融项，不新增五个魔数开关。标定时需分别改变序列形状和专家热点，避免长度与路由共线；用独立窗口、同一组样本实测净耗时验收。固定 \(R\) 时每行固定成本 \(\tau\) 不改变排序；将来若跨 \(R\) 比计划或同 CPU 开销比较净毫秒，才需恢复 \(\tau\) 和绝对时间尺度。不要把它们作为今天的必填项。

### 标定体验：用户换环境，不应从修改系数开始

**专门针对 `edp_aware_packing.py` 的五个 score 常数。** 保留它们作为无实测时的默认先验，不把它们逐个做成用户配置。`6.6/2.0` 是两条互斥路径的线性残差（以 hidden size 为单位），不是两个可以从同一份 MoE 数据独立测出的阶段耗时；`0.632` 决定 update 相对于 forward 的线性/二次比例；`1.84/1.29` 分别影响 forward/update 的路由代价。建议把 score 的读取收敛到一处：按阶段取 profile 的有效 `(α,β)`，没有可信观测的项再取 `ModelCostSpec` 先验，最后沿用现有评分逻辑。外部保存的是未除 token cap 的比值，不是已含 `1/C` 的 λ；进入 planner 时只归一化一次。普通用户不填系数，高级用户可检查或替换生成的 profile，而不是修改模块全局常量影响其他作业。

**可复现的标定输入。** 在容量允许且接近实际长度区间时，对称地给每个 DP 同样的长度形状，先用总 token 相同的 `1×2048` 与 `2×1024` 拉开二次项，再取不同总 token 的形状（例如 `4×1024`），最后在相同形状下取实际路由较均匀/较集中的窗口以拉开 `M`。长度只是例子，不要求所有模型跑 2K。用相同拓扑、同一阶段、预热后的同步墙钟，按同一套原始单位拟合 `τ+a1·L+a2·Q+b·M`，输出 `α=a1/a2`、`β=b/a2`；`τ` 在此用于消除固定开销对拟合的干扰，不是固定行数计划的新旋钮。短任务、不能形成独立对照、或 `a2` 接近零时，不用噪声覆盖先验。

**今天能做的事。** 沿用已经跑稳的每阶段 token cap，不动 PPO 窗口、精度、重算和拓扑。用同一批已划好的代表性窗口比较 A（原分批）、C（`moe_weight=0, num_seeds=1, refine_passes=0`）、B（`1.0,2,2`，以上是 `trainer.v1.eplb_pack_*` 的简称）。C 是现有长度路径，不是只去掉 MoE 项的严格消融。如果 C 已压到相同行数且 B 没有净收益，就停在 C，不要求用户调系数。若有可信 R3、同样行数下确实还存在专家拖尾，才固定搜索预算，在 `1.0` 两侧做小范围配对比较；没有稳健差异就保留便宜方案，不把某个试验值推广给其他用户。当前没有加载自定义 α/β profile 的配置。

**建议最先交付的接口（尚未实现）：一个可选的短标定入口，一份机器生成的 profile。** 普通用户只选是否启用调度，继续使用原有 cap；未命中 profile 时不阻塞训练，按已验证的适用范围用 baseline 或快速长度计划。长跑或需要极致吞吐的用户才主动做短标定，不要求提交原始路由、安装 profiler 或编辑 Python 常数。第一版不必引入逐步在线学习、设备型号参数表或多个新 YAML 权重。

1. **自动取场景。** 从实际 engine 读取模型结构签名、设备型号、后端/版本、主要 kernel 和精度、重算、并行拓扑与互联范围、角色和 phase；另记已验证的长度/路由分布范围。无需按 checkpoint 路径生成不同副本。匹配时复用 profile；影响执行的条件不同则降级为先验，分布变了先复验净收益，而非自动认为旧值仍最优。
2. **自动取样。** 优先用代表性的真实窗口和已有阶段计时。若只能测整个窗口，就以整窗的实际计划和相应同步域聚合作为观测，不能把整窗毫秒平均分给每一行。需要辨识系数时，在原 cap 内选两类对照：总 token 近似、长短组合不同；长度形状近似、专家热点不同。分开拟合 forward/update，独立 ref 不使用 actor replay 的 β。R3 缺失、热点与长度共线或数据太少时，不更新不可辨识的项；不为标定伪造一次训练更新。
3. **以选计划的效果验收，而不是以拟合精度验收。** 训练样本外的相同窗口做 A/C/B 背靠背或交错顺序对照；更新阶段用相同初始模型与优化器状态的独立试跑，不在生产权重上重复 `optimizer.step`。计入未被重叠的采集、TQ、CPU 规划和下发时间，并观察 p95、峰值显存及 retry。只有相对当前便宜方案的净节省稳定超过噪声才采用新 profile；达到试验预算就停止，不强行生成“精确”系数。
4. **结果面向用户，不面向拟合器。** 输出按 phase 的推荐策略、对照窗口数、净延迟差、额外规划开销、适用范围、选择或回退原因；例如“同为 5 行，路由搜索省下的 GPU 时间不足以抵消规划，继续长度计划”。profile 自动保存版本、环境指纹、系数及验证摘要；高级用户可导出、指定或回滚整份 profile。若标定额外花费 \(T_{\rm cal}\)，每窗口保守净节省为 \(\Delta t>0\)，至少还需约 \(T_{\rm cal}/\Delta t\) 个同类窗口才能回本。这比让短任务默认跑固定次数的 warmup 更有指导价值。

## 第五步：为 step-level 和 micro-level EPLB 留出明确接口

- **Static**：使用整个窗口稳定的 `placement[layer,logical_expert]→physical_rank`；统计仅针对实际 routed layers、实际 replay token（不将留空的 dense 层计给 expert 0）。若独立 ref 不 replay 或角色已换模型，默认做长度计划。跨机 TP/CP 同一 DP 覆盖多个来源节点时，需按来源 token/分片比例计通信，简单节点并集只给乐观估计。
- **Step**：planner 已接收 placement，但生产调用未供给。由真正搬迁/复制专家的引擎提供不可变 snapshot，带角色、层 ID、拓扑、有效 step/version，规划和消费检验同一版本。二维映射必须是合法整数 rank；若有副本，用真实 dispatcher 的选副本规则或有限非负、沿物理 rank 和为 1 的分流份额。份额只预测期望负载，不承诺单个 token 被分成两半。没有/过期 snapshot 时优先 C，不把逻辑 expert 峰称物理峰；仅重命名 trace 中的 expert ID 的实验不能替代真实权重迁移验收。
- **Micro**：当前 `eplb_trainer_mode=micro_step` **关闭整个 pack**，不是已支持新的联合优化。首选兼容方式是只下发与 placement 无关的长度行、总行数、样本成员，保留引擎自己的 micro-EPLB；无需每行 round-trip controller。若以后引擎能在行执行前提供稳定 snapshot 和剩余窗口预算，再做短视窗精化；已执行行不可重排、所有相关 rank 切换同一版本，PP/VPP 固定流水约束和 backward 对应关系不变。将迁移开销计入后才宣称收益。

## 何时可以建议默认启用

先通过第一、二步的执行与梯度不变量。随后在**相同 optimizer 窗口**比较 A/C/B：多个独立 rollout/领域和长度分布、同 R 与不同 R、均匀及强热点、稀疏层与不同模型、PP/CP、FSDP/HSDP、不同设备和多机；单独报告 sampler 对照。每个 profile 类别分别报告阶段及全 PPO step 的配对延迟/有效 tok/s、p50/p95 和区间、每种方案胜率、R、收发峰、峰值 allocated/reserved、OOM/retry、CPU/TQ 开销及回退原因。固定输入多次重复用于看噪声，跨窗口配对才用于判断推广。发布可分级：**全后端有正确退路 → 指定后端的快速长度计划 → 经验证的 static EP 物理精化 → 带版本的 EPLB**；不必等待所有后端都有 R3 才交付前两级。
