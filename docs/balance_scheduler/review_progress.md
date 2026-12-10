# EP-aware 调度审查日志

审查对象：`feat/eplb-aware-balancing`，HEAD `3cb1bd1c` **加本地未提交改动**。下方第 1–7 节是 2026-12-09 的审查基线，当时未修改训练代码；第 8 节是 2026-12-10 的第一步实现和验收。修改顺序见[精化方案](./refine_scheduling.md)。历史 [`progress.md`](./progress.md) 的数据不计为本轮复测。

## 1. 建立基线：单测通过，但未覆盖生产数据边界

- 已从 V1 rollout 写 TQ、controller 构建 phase view，追到 `BatchData.chunk`、worker 的 mini-batch 迭代、引擎消费及按 key 回写。新预打包入口是 old/ref log-prob 和 actor update；critic 的 values/update 不是同一个新入口。固定轨迹且多 epoch 需要 worker shuffle 时，actor update 保留原路径。
- 在 `verl/` 运行 `python -m pytest -q tests/trainer/ppo/v1/test_eplb_balancing_on_cpu.py tests/utils/test_seqlen_balancing.py`：**28 passed**（其中新调度模块 19 项）。主解释器 Python 3.12、Torch `2.11.0+cu130`、Transformers `5.18.0`、MCore `0.18.0+ba7b5ebce`、VeOmni `0.1.14`。主环境 TransferQueue 实为 `0.1.9`；另隔离加载 `requirements.txt` 指定的 `0.1.12` 验证真实存储类型。NeMo、Titan 也不在默认解释器中，以下区分隔离验证和主环境训练。
- 历史 VeOmni benchmark 的输入直接 `torch.stack` counts；`run_one_strategy` 先求 plan，再开始计时 `forward_backward_batch`，使用 `simple_sft_loss`，没有 `optimizer.step`。`dense_only` 使用同一个 Qwen MoE checkpoint，仅关 planner counts、replay 等，并未换成 Dense 模型。历史脚本单窗路径还传了现版已删除的 `sync_lockstep_granularity`。不能从该实验推出 PPO + TQ 已跑通或原生 Dense 模型普遍有相同收益。

## 2. 验证执行合同：先查能否运行，再查是否还是同一训练

以下均在 CPU 用真实函数复现，未把 CPU 上的超预算误报成 GPU OOM。

1. **R3 + TQ 读入失败。** `AsyncSimpleStorageManager._pack_field_values([torch.ones(2,4,dtype=torch.int32)]*4)` 在 0.1.12 得 `[4,j1,4]` jagged tensor。另起隔离 Ray（0 GPU）和实际 SimpleStorage，用 rollout 同款 `list_of_dict_to_tensordict`、`kv_batch_put/get(select_fields=...)`、真实 `KVBatchMeta` 复查：四个 key 的值按序正确返回 `[1,2,3,4]`，但张量布局仍是 `torch.jagged`。`PPOTrainer._fetch_eplb_expert_counts` 的 `ndim==3` 检查放行；无 padding 时 `counts[[0,2]]` 报 `NotImplementedError: aten.index.Tensor`，另加一个 padding tag 时 `counts.new_zeros((5,*counts.shape[1:]))` 报 NJT `new_empty` 错误。前者在 planner 的 `try` 之外。测试直接注入 dense counts 看不见它。
2. **ref 的目标角色不一致。** `ActorRolloutRefWorker` 向外注册并 dispatch `"ref"`，`PPOTrainer._compute_ref_log_prob` 对 `ref_in_actor=False` 查询 `"train"`：`AssertionError: train is not registered`。LoRA 共用 actor 时 mesh 是对的，但 planner 取 ref token cap，worker 用 rollout cap。DP=2、六条长度 4、rollout cap=4、ref cap=16，得到 12-token 微批。独立 ref 的另一例：actor CP=2、ref CP=1、ref cap=4，四条长度 4，实际 `prepare_micro_batches` 放行 8 tokens。静态 ref 也可能被 actor 的 dynamic 标志带进快路径。独立 ref 的 replay 装饰器显式 `enabled=False`，即使修好 mesh，actor 的 counts 也不是该阶段的路由真值。
3. **Megatron VPP 行数不合法。** PP=4、VPP=2、实际 `microbatch_group_size_per_vp_stage=4`；DP=2、cap=8、八条长度 4。训练 planner 按 2 取整，推理不取整，均产生 2 行；worker 两阶段均拒收。以 4 为**行数约束**得到合法 4 行；VPP 层布局仍应使用 2。另测 VeOmni 引擎内 Ulysses=4 和 Turbo 引擎内 CP 配置，controller 的 `_get_actor_cp_sp_size()` 仍可读成 1。
4. **Ragged DP 的梯度反例。** `compute_policy_loss_geo_mean` 最终是本地 `mean`，不使用 `_make_mini_batches` 下发的全局分母。DP=2、cap=12、长度 `[8,2,2,2]`，计划分成 `[0]` 和 `[1,2,3]`。每条一个有效响应，优势 `[10,1,1,1]`，old/current log-prob=0，共用一个可求导标量。等权轨迹目标及梯度为 `−3.25`，两个 rank 的局部均值再平均为 `−5.5`。`seq-mean-token-sum-norm` 未设 `loss_scale_factor` 时也依赖本地 mask 宽度：相同有效长度 `1,3,1,3`、单位 token loss，按 `[1,3]|[1,3]` 和 `[1,1]|[3,3]` 切分得 `2/3` 和 `1`。后者是已有的切分敏感性，不是所有 PPO loss 都错误。
5. **窗口成员与输出还原是两件事。** `build_balancing_units` 在没有 shuffle seed 时仍排序发牌。8 个递增长度的单样本组 `a…h`、unit=4、DP=2，原 `{a,b,c,d}/{e,f,g,h}` 变成 `{c,d,g,h}/{a,b,e,f}`。10 个递增长度、unit=4，尾批固定为最短两个，seed 0…3 一致。即便 UID 完整也改变了 optimizer 更新序列。反过来，用 `BatchMeta.chunk` 和 worker 后处理把 `a,c,e,b,d,f` 的逐样本结果按 key 写回，再按 `a…f` 读取，六条均正确；无需另加全局逆置换。
6. **采集成本没有随功能关闭。** `agent_loop_tq._agent_loop_postprocess` 只看是否有 routes，未看调度是否有消费者。`compute_trajectory_expert_counts` 对 `[2048,48,8]` 的 uint8 输入有 6、6、3 MiB 三笔整块临时分配，输出仅 24 KiB；按规模折算 128K 时三笔合计约 960 MiB，**不是实测 RSS 峰值**。对 capture buffer 以 0 占位的非 MoE 层，还会把占位计入 expert 0。后续要按真实 routed layer ID 过滤，而不是删掉所有 ID 0。
7. **R3 的目标 expert ID 不总是实际派发量。** VeOmni `on_router_forward` 遇到 top-k 含重复 ID（例如未记录的全零行）会用 native top-k；counts 却照单累计。Megatron 在开启 `moe_expert_capacity_factor` 时还会按微批裁剪 replay 后的路由。用 MCore 的真实 `apply_router_token_dropping`：两个专家、top-1、capacity factor 1、每行两个 token；固定目标 `[0,0,1,1]`，分作 `[0,0]|[1,1]` 仅保留 2 次派发，分作 `[0,1]|[0,1]` 保留 4 次。这时即使 loss 用全局分母、窗口不变，换行也可能改变模型输出。该配置不能与 dropless R3 共用数学等价承诺。

## 3. 验证求解器：独立评价最终 cells

- 小规模回溯枚举 `D=2,C=6,N=2…9`、长度取 `1…6` 的 4,998 个多重集。4,724 个找到最小行数、244 个确实无解、**30 个多排行**。如 `[3,3,2,2,2]` 实际 2 行，合法 1 行是 `[3,3]|[2,2,2]`。再加两条 6、要求偶数行时，合法 2 行是 `[6]|[6]`、`[3,3]|[2,2,2]`，planner 却抛 `ValueError`。原因是 LPT/BFD/FFD 都先把最大的 `K=RD` 条分开放；controller 对此类 `ValueError` 回退，后果通常是错失计划，不等于作业必崩。
- 从返回的 `cells` 独立重算 Dense/MoE、PP、不同大小同步域的 100 个随机计划：样本全覆盖、非空、给定 cap 和 `Score=(max U,sum U,max J)` 三项一致，绝对误差 `<1e−8`。再穷举 44 个固定两行的小实例，35 个达到代理最优、9 个没有。例：`D=2,C=12,lengths=[4,3,3,6,5,5]`，首分量 `5.347222` 对最优 `4.937500`。**分数按定义算对，不代表求解最优，更不代表墙钟最优。**
- PP 空 stage：两层路由都在第二个物理 stage，峰值 `[7,3]`，`C=1,PP=2`。预期 `2×max(0,10)=20`；自动均切返回 14，显式 `[[],[0,1]]` 返回 10。分别是层归属猜错、显式空 stage 被丢。不规则 PP/VPP 不宜用均切结果宣称精确。
- Node locality：`C=10`，长度 `[10,9,8,7]` 各自只路由至 `p0,p1,p0,p1`，两个 DP 槽分别本地拥有一个物理 rank。显式恒等 placement 的通信原已为 0，却触发 `cross_before==0` 的累计负载再均衡；最终跨节点 token `7+8=15`，plan 字段仍为 `0→0`。`E=P` 时隐式恒等还会标为非物理。`summary_stragglers` 是宏平均：两行负载 `[100,0],[1,1]` 返回 `1.5`，token 加权是 `202/102≈1.98039`；只有同口径的量才能和静态下界相比。
- Placement：逻辑 `[10,2]` 配三维份额 `[[1,1],[0,1]]` 产出物理 `[10,12]`（总数 12→22）；负数、错误的物理宽度、二维浮点 rank 截断也能过。生产的三个 phase 调用点没有提供 `expert_placement`；`micro_step` 当前直接禁用 pack。

最小装箱复现（在 `verl/` 运行，不需 GPU）：

```python
from verl.utils.tensor.edp_aware_packing import plan_edp_aware_pack as pack
print(pack([3,3,2,2,2], dp_size=2, max_token_len=6).num_rows)  # 2，见上面的一行见证
pack([6,6,3,3,2,2,2], dp_size=2, max_token_len=6, num_batches_divided_by=2)  # ValueError
```

## 4. 逐后端检查：区分预打包、EP、R3 与训练实测

共同入口为 `verl/workers/engine/utils.py::prepare_micro_batches`；能消费行大小不等于能重放路由。下列进程组结果来自给定版本/配置，不是所有配置的性能承诺。

- **Megatron CUDA**：MCore 0.18 真实 `TopKRouter` 验证替换路由 `{0,1}→{2,3}`，反向作用于选中位置。4 进程 CP=2、EP=2 可让一整个物理 EP 组只覆盖一个逻辑 DP，不可设 `len(ep_groups[g])==EP`。普通静态 CP 使用预打包；dynamic CP 对外 DP=1 并使用自己的 scheduler；`use_megatron_fsdp=True` 不能直接继承“无微批参数通信”的假设。VPP 失败见步骤 2。MindSpeed/NPU 是派生执行路径，本机无 NPU/CANN，未跑 HCCL。
- **原生 FSDP1、FSDP2**：共用 worker 切分，无原生 verl EP/R3 接入，仍可做长度计划。4 进程、两层模型、3 个微批、延迟梯度同步：FSDP1 `SHARD_GRAD_OP` 的中间微批未见集合通信；FSDP2 `reshard_after_forward=False` 的交替 F/B 中，三个前向**各两次参数 all-gather**，当前域返回 `None`。延迟梯度同步不等于反向后参数不再分片。只做连续前向不能推出训练也一样。
- **VeOmni**：0.1.14 下 4 进程 EP=2/shard=2，前向域为两 rank，训练为四 rank；完整分片时均为四 rank。真实 Qwen3 MoE block 验证指定专家及反向。异构共置有额外风险：同进程依次初始化 shard=4/2，第二次返回的 state 是 2，但当前全局 state 仍是 4；应使用实际绑定到角色的 state。8 卡训练覆盖的是同一拓扑，见步骤 5。
- **NeMo AutoModel**：隔离 0.3.0、4 进程 Gloo，FSDP2 的 EP mesh 正确；DDP 反向正确返回 WORLD。FSDP2 实有 `dp_cp` 组，但该版无 `get_flat_mesh`，现 fallback 查根 mesh 名，dense 与 EP=2 训练均报同步域 `None`。0.7.0 又没有 verl 使用的 `create_device_mesh`。此处验证的是 mesh/API，不是整模型 CUDA 训练；没有 verl R3 接入。
- **TorchTitan**：隔离 0.3.0 / Torch 2.13 CPU、4 进程 Gloo。`DP-shard=2,CP=2,EP=2`，重建 `ParallelDims` 未传 `spmd_backend`；rank 0 上报 `[0,2]`，`partial_dtensor` 训练 mesh 是 `[0,1,2,3]`。该反例投影到逻辑 DP 后可有相同闭包，**没有据此测到减速**。有预打包/EP 入口，无 verl R3；PP 的 forward-only 路径有未实现分支。
- **FSDPTurbo**：已从[指定上游](https://atomgit.com/Ascend/FSDPTurbo.git)拉取 `a212e852`，在临时 venv 构建安装，复用主机 Torch，不改主环境。冷进程直接调 verl `_init_turbo_config()` 报 `torch.accelerator.get_device_name` 不存在；先执行上游 `set_accelerator_compatible()` 再导入相关模块，真实构建器在单张 A100、NCCL 上跑通两层模型 F/B。这是 CUDA 冒烟，不是 Ascend 或 EP/R3 训练认证。另用 4 进程 Gloo，`FSDP=EP=EFSDP=2`，rank 0 dense/EP `[0,1]`、专家参数组 `[0,2]`，连续前向确有专家 all-gather；只上报 dense FSDP 组漏边。没有 verl Turbo R3 接入。

## 5. 新的 8×A100 对照：静态 EP + R3 训练

**问题：**固定同一个 optimizer mini-batch，不靠跨窗口换样本，完整计划是否比当前基线快？单机 Qwen3-30B-A3B-Base、bf16、VeOmni FSDP2 full-shard DP8、static EP4（两组）、训练同步域跨两组、CP=PP=1、重算、prefetch、FA2、fused Triton MoE。来自八类模板文本的实际模型路由，不是线上 rollout 分布。A 用当前 `calculate_workload(...,hidden_size=2048)`、等数 DP 分区和 worker 动态切分；B 用真实 counts、HF 模型配置、实际同步域、2 seeds/2 passes。都保持 R3，做全局有效 token 归一的 next-token loss 和真实反向；未更新权重。

每臂预热 1 次，再 `AB / BA / AB / BA`。计时 `T=rank0 全局规划墙钟 + 最慢 rank 的 CUDA 同步引擎墙钟`；A 的 worker 切分已在引擎内。正值为每一对 `100×(1−T_B/T_A)` 再取均值，不是两个中位数之比或吞吐提升率。

- **双峰 2K–16K**：80 条、655,360 tokens、cap=16,384。A/B 为 **6/5 行**，引擎中位 **39.379/37.021 s**，规划中位 **0.475/137.515 ms**。只看引擎平均延迟下降 5.88%；加规划后四对下降 `5.64%、5.55%、4.49%、6.44%`，**平均下降 5.53%**。分配显存峰值均 37.67 GiB。
- **短序列 1K–4K**：128 条、352,256 tokens、cap=4,096。A/B 均 **11 行**，引擎中位 **22.500/22.491 s**，规划中位 **0.593/192.783 ms**。只看引擎配对平均延迟增加 0.18%；加规划后各对下降 `+1.44%、−2.09%、−1.63%、−1.87%`，**平均增加 1.04%**。分配显存峰值 32.36/32.27 GiB。
- 两例都核验无丢样、每行未超 cap、反向产生非零梯度、无 allocator retry。单线程规划约占一核；训练期八个进程合计约八核。**不含** counts 生成/读取、Ray/TQ、下发、rollout、PPO loss、`optimizer.step`。这证明引擎收益有条件，不是生产端到端加速或 PPO 梯度等价证明。

## 6. 三臂消融：同样压一行，是否非用路由不可？

同一双峰输入另起一组 8 卡进程，每臂预热后按 `ABC / BCA / CAB`。C 仅在**规划端**给 `expert_counts=None,num_seeds=1,max_refine_passes=0`，仍有确定性装箱、同步域排序和末段整理，且会走无 counts 的 dense 代价分支；worker 仍重放完全相同的路由。不是把 MoE 网络换成 Dense，也不是只改一个系数。

- A/B/C 行数 **6/5/5**，引擎耗时中位 **38.870/36.989/37.018 s**，CPU 规划中位 **0.433/140.481/1.251 ms**。B/C 都达到 token 容量下界 5 行，每卡每行装满 16,384。逐轨迹核对实际切分后的 token 和路由摘要一致。
- 三组内相对 A 的串行延迟：**B 下降 4.21%，C 下降 4.42%，均 3/3 胜**。C 相对 B 分别省 `91.4、482.1、−319.3 ms`；均值省 84.7 ms，只有 2/3 胜。平均而言，B 在引擎端省 54.8 ms，额外规划花 139.5 ms。这支持把 C 作为便宜的首选候选，**不支持**用三组固定输入证明 C 普遍优于 B。不要把此轮的 A 与上轮的 B 跨进程配对。

## 7. 复现材料与未结项

- [本机审查证据包（脚本、两轮原始 JSONL、汇总、说明）](/home/tiger/.local/state/cursor/agent-stores/cursor_agent_stores/384d262e-9603-4f57-9c7d-7339e6eb9aac/files/ep-schedule-review-evidence.tar.gz)，SHA-256 `2fc302c7721cbeb54f6c524f02fc5f589d871ce340fd2f53caf707c3546a71a2`。此链接是本地交付，非仓库公共制品；不含权重和 trace。解包后按 README 设置 `EP_VERL_ROOT`、`EP_MODEL_PATH`、`EP_TRACE_PATH`，用新 tag 运行 `bash ab/run.sh review1 --blocks 2` 或 `bash abc/run.sh review1`。规划模块 SHA-256 `82b3ab69a478a61c455d7045aba6ad85e8b4640e8112fa8b2bdd3fbafc12d92a`，双峰输入 token+路由 SHA-256 `766975bab10e2309f89691266af29a3039f574eb0019f609d63d8bb88626d47b`。
- 本轮已完成：执行合同反例、小窗穷举、各引擎能力核查、Turbo 独立安装/CUDA 冒烟、static EP 同窗配对实训及压行消融。原始汇总已从 JSONL 重算核对。
- **尚未完成、不可宣称已支持**：生产 V1/TQ 的完整 PPO step、各 loss 的参数更新等价、异构角色和 PP/VPP 端到端、NPU 与跨机真机吞吐、真实 step/micro EPLB 重排与 replica 选择、跨独立 rollout 窗口的长期收益/收敛。按[精化方案](./refine_scheduling.md)的顺序，先修会崩溃及改变训练语义的路径，再补这些验收；不以更多同一输入的重复计时代替。

## 8. 2026-12-10：第一步已实现——阶段计划的执行合同

1. **Rollout → TQ。** 由实际 actor 注册信息判断是否有 R3 计数消费者，再通知内置 rollout manager；关功能、验证集、没有可用 EP/R3 阶段时不采集。以 1024 token 为一块统计真实预测位置，记录 `rollout_r3_predictor_v2`、角色、逻辑专家空间和层轴（混合模型还包含 routed layer ID）。不把尾部占位或 native 路由猜成 expert 0。TQ 0.1.12 真 put/get 验证 jagged `unbind → 校验 → stack`、key 重排和 padding 补零；支持带可信来源的旧 dense 布局。缺字段、无来源或形状/层轴不匹配，按 optimizer 窗口回退到长度计划；传输错误继续抛出。未跨批缓存，避免旧 key 重用污染。
2. **Worker → controller。** engine 初始化后按角色发布 `fwd_packing_spec` / `bwd_packing_spec`；`max_token_len` 已含执行端 SP/CP，不再由 actor 配置推导 ref。独立 ref 查 `"ref"` 且不采信 rollout counts，LoRA ref 使用 `"actor"` 的推理合同。各物理 rank 上报不一致、无可用 cap 或要求原子分组时保留原切分。缺同步域且不能确认 EP 组间独立时，打分保守按全域估计，不将未知当作“无通信”。复杂后端的真实多组同步建模仍属第三步。
3. **执行行数与 PP 层轴。** infer/update 均使用 MCore 实际 `microbatch_group_size_per_vp_stage`。显式物理布局按绝对 decoder ID 投影到 counts 的 routed 层轴，允许空 stage，不丢 PP 倍率；拿不到可信布局则按全层打分，不从 VPP 或 divisor 猜层。controller 在序列化前对最终 `cells` 检查窗口成员、各 DP 等行数、非空、cap、最少行数及整除数。计划和回退使用独立 phase view，避免 `no_lora_adapter` 等标志泄漏到下一阶段。
4. **Worker 拒收与重试。** 新计划用公共 `prepacked_plan_required` 和 rank-local `prepacked_plan_version` 标识。worker 以实际 jagged 长度或 padded attention mask 校验；标记过的 update 在 `train_mode` **之前**核对全部窗口、epochs、局部与全局行数、预算及 MP 副本布局。四进程 Gloo 验证跨 DP 子组一致拒收；双进程 Gloo 验证仅第二窗口损坏时两侧均未进行首次 SGD 更新，修正后可重试。双卡 NCCL 验证 host 输入也能一致拒收并恢复。旧的无标记显式 sizes 调用仍可只在局部切片，不隐式进入 WORLD 集合通信。

**真机验收**

- **VeOmni，2×A100，static EP=DP=2、R3。** 两层 Qwen3-MoE、8 专家/top-2。12 条轨迹经实际 TQ 0.1.12、Ray、controller 和注册的 worker；推理 cap=40，训练 cap=24。推理执行 3 行，两个 PPO 更新窗口分别执行 3、2 行。三次 planner 确实读取对应 counts（总选择数 `688/376/312`）；逐 rank 实际样本顺序匹配计划。每阶段 344 个有效 token-layer 位置使用了与 native 不同的 replay 目标，48 个响应 log-prob 有限，两次更新梯度范数 `6.1299/5.8806`。输入用小模型生成，未启动 vLLM 服务。[本机逐卡记录](/tmp/ep-phase-r3.8VViUb/evidence.json)
- **Megatron，8×A100，PP=4 / VPP=2 / DP=2。** 8 层随机 dense Llama、20 条轨迹、210 输入 token；推理/训练 cap `21/20`，实际 divisor=4。两阶段均执行 **8 行**，所有物理 stage 及虚拟块逐行样本 ID 与计划一致。真实 PPO/Adam 更新梯度范数 `4.05709`，两个 DP 副本更新后参数最大差为 0。此项用内存样本和 torchrun，不替代上项的 TQ 验证；本机 Bridge 0.5.2 与 Transformers 5.18 有无关 ASR 重复注册，冒烟只在测试进程导入时放行该注册，未改生产导入或 Llama 执行。[复验说明](/tmp/ep-mcore-pp4.FFXpMa/README.md)

[两轮 GPU 实测脚本与逐卡结果归档](/home/tiger/.local/state/cursor/agent-stores/cursor_agent_stores/384d262e-9603-4f57-9c7d-7339e6eb9aac/files/ep-schedule-step1-smoke.tar.gz)，SHA-256 `e20338d2d099dafa2aa60b581339ebddceff7b45f6fad4603bebc1b156b29170`，不含权重和缓存。八卡数值取自 `dp2c` 成功轮；补齐旧调用兼容标记后，双卡 R3 和 PP4 分发回归均已复跑，八卡复跑因 GPU 0 有其他进程未启动。

**回归结果与复测入口。** 下列聚焦测试主环境 **164 passed、2 skipped**；跳过的是主环境缺依赖的 AutoModel 和 TorchTitan 发布接口，分别在隔离环境验证通过。另在独立 Ray 实例复跑原有 trainer、采样与 TQ 等回归 **136 passed**（与聚焦集部分重叠，不相加）。Ruff 检查及格式检查通过。在 `verl/` 运行，真实存储回归需 `TransferQueue==0.1.12`：

```bash
python -m pytest -q tests/trainer/ppo/v1/test_{eplb_tq_counts,phase_packing_dispatch,eplb_balancing}_on_cpu.py \
  tests/workers/test_{phase_packing_specs,prepacked_update_admission,engine_workers_mini_batch_trace}_on_cpu.py \
  tests/utils/test_{edp_packing_pp_on_cpu,prepacked_micro_batches,seqlen_balancing}.py \
  tests/trainer/ppo/v1/test_trainer_base_on_cpu.py
```

覆盖的是**可执行性**，不是速度或 PPO 梯度等价性。新增准入有协调与数据切片开销，本次没有用它重新测量净吞吐。未开启全局默认；`geo_mean`、跨窗口分层采样、router token dropping 的切分敏感性仍按第二步单独处理。NPU、多机吞吐及真实动态 EPLB 未纳入这次验收。

## 9. 2026-12-10：压缩 update 准入，按原生 Megatron 规则规划尾组

**实现。** 先前 `K` 个 optimizer 窗口、`E` 个 epoch 的预打包 update 有一次 WORLD 对象汇总、`K×E` 次逐窗表决、`1+K×E` 次真实长度核验。现在每次 update **只取一次实际输入长度、做一次 WORLD MAX `int64[3]`，准入不调用 `all_gather_object`**。controller 随计划给出每窗 DP-major 的真实规划长度、DP 分片边界和本地布局校验值；每个物理 worker 以收到的张量核对本分片及所有窗口，使用公共摘要的最大/最小值和错误 rank 一致接受或拒绝。MFU 仍收到完整逐样本长度，不把它改成 token 总数；模型所需梯度、loss 及原有指标通信不计入准入也不删除。

通过后用进程内凭据复用边界，不允许靠 wire 标记跳过验证。连续 jagged 通过 values 视图和重基准 offsets 切片；显式设置该片最长序列，否则两个长度 4 的响应经 `to_padded_tensor` 会被填成宽 8，导致 PPO loss 形状错误。有存储空洞等不适用视图的布局仍回退通用切片。推理仍用原单阶段表决，无标记旧接口不新增 collective。update wire v2 是本次派发的临时布局，不是持久 trajectory 格式：controller 遇到未声明 v2 的 worker 保留原分批；直接重放已生成的 v0/v1 **marked update** 需重新规划，不伪造其缺失的全局长度。

**流水线设置。** controller、legacy 动/静态分批与 Megatron 执行入口共用同一行数可行域。原生非交错 PP 从一行起即可运行；原生交错 MCore 0.18 要求 `PP ≤ G ≤ R`，尾组为空或至少有 `PP` 行，不要求 `R` 是 VPP 的倍数。合并引擎与 override 后将单虚拟块归一为无 VPP，复用不匹配的已初始化 mesh 会明确报错。自定义严格 divisor 不被放宽；未知或随阶段替换的调度器不发布原生预打包能力，不将此验收外推到任意第三方 schedule。

**针对性验证**

- **真实 Megatron PP4/VPP2/DP2，8×A100。** 40 条样本、520 input tokens，原生 interleaved schedule 的推理和两个 PPO/Adam 更新窗口均实收 `G=6,R=10`，按 `6+4` 执行，并非向上补到 12 行。8 个 rank 的两个模型块逐行 ID 与 controller 一致；两次梯度范数 `3.98383/3.65363`，更新后 DP 对应参数最大差为 0。记录到各 rank 整个双窗 update 一次准入归约、零对象汇总、零逐窗表决；输出 rank 仍按原逻辑汇总指标。此项是内存样本的真实引擎执行，不是 rollout 或 TQ 吞吐试验；沿用第 8 节所述 Bridge 导入兼容处理。
- **真实 TQ 0.1.12 / Ray / VeOmni，2×A100、static EP2 + R3。** 复测第 8 节 12 条轨迹：推理 3 行，更新窗口各 3、2 行，采信路由且未回退。48 个响应 log-prob 有限，两步梯度范数 `6.12991/5.88057`。已将上述实际发现的 response padding 问题固化成回归，不只比对 unbind 后的样本。
- **2-rank CPU/Gloo 旧/新 A/B。** 相同 ragged 输入、布局、线程配置，4 次预热、16 对交错，取较慢 rank；测的是 worker 的**整个准入和切出所有微批**，不是 GPU 训练。最终实现跨 epoch 复用连续行的 offsets 和 padding 宽度。8 窗×3 epoch 中位 `383.85 → 225.23 ms`（配对中位 **1.71×**，最慢一对未获益）；其中仅准入 `36.22 → 16.45 ms`。从 25 次长度核验降到 1 次，117 个微批及其 MFU 长度、样本索引未变。2 窗×2 epoch 为 `60.54 → 36.49 ms`。单独固定规划结果测 controller 构造、分片和本地序列化，主场景 `2.38 → 2.94 ms`，每 rank 的分片序列化大小增加 928 字节；未计入 Ray/TQ 网络，不能换算为端到端加速比。
- **回归。** 第 8 节同一组测试在最终代码上 **250 passed、2 skipped**（主环境缺两个可选引擎库）；另跑动态 CP、路由重放和原 PPO 分批用例 **95 passed**。涵盖多 rank 在后窗超限、协议/副本不一致时首次更新前一致拒绝，修正后重试；`PP=4,G=6` 的 9/10 行分界、纯 PP 少于 4 行、动态/静态以及无标记旧切分。Ruff lint/format 与 `git diff --check` 通过。

[本机证据包：逐对 CPU 耗时、最终八卡逐 rank 执行记录、双卡 R3 结果](/home/tiger/.local/state/cursor/agent-stores/cursor_agent_stores/384d262e-9603-4f57-9c7d-7339e6eb9aac/files/ep-schedule-update-v2-evidence.tar.gz)，SHA-256 `a2cb7edb5120603f9fd6819597f6a404ead494cff4be315cd85f4107d116fbf7`。

## 10. 简化设计：分离用户配置、硬件标定与搜索预算

对照 V1 配置、`_build_edp_aware_phase_batch`、`ModelCostSpec.dense_linear_coeff` / `moe_lambda`，确认当前生产接口只有一个目标权重 `eplb_pack_moe_weight`，另有三个按角色取用的 token cap 配置和两个搜索预算。内部五个具名经验常数不是五个用户开关。完整配置名、默认值与建议见[参数盘点](./refine_scheduling.md#简化前的参数盘点换模型设备或后端时到底调什么)。

复核[历史标定](./progress.md)的 M2 系数：先把 `a1`、`a2`、`b_recv` 从每 `10K` token、`100M` token²、`1M` 次接收分别还原到单量单位，再取 `(a1/a2, b_recv/a2)`。同一 Qwen3-30B-A3B、8×A100，Megatron 的 forward/update 分别约为 `(17954, 44.23)` / `(11336, 31.06)`，VeOmni Full-Shard 对照为 `(14276, 50.00)` / `(15408, 34.39)`。这是已有特定运行配置的换算，不是 GPU 型号查表值，也不能直接填入 `eplb_pack_moe_weight`。它说明仅调整一个 MoE 乘数无法纠正 Dense 的线性/二次比例。此次只整理设计与复核数值，未更改运行时或新增性能实验。

另用实际代价函数复算：`H=2048, heads=32, KV heads=4, head_dim=128, L=48, routed FFN=768`、全 MoE、无共享专家、`CP=1`、物理投影、`moe_weight=1`，默认 forward/update 的 `(α,β)` 分别为 `(17868.80,44.16)` / `(11293.08,30.96)`；同一格在 cap 4096/8192 下去掉 `C⁻²` 后与未归一化公式一致。按同特征口径，仅匹配上述 VeOmni update 的 MoE 比例会得到 `moe_weight≈34.39/30.96≈1.11`，但此时 `α` 仍为 `11293`，不是实测折算的 `15408`。`1.11` 是说明接口表达能力的算例，不是验证过的最优设置。

针对五个 score 常数补充迁移核算：相对于上述代码默认值，历史 VeOmni profile 所需的 `(α,β)` 倍率约为 forward `(0.80,1.13)`、update `(1.36,1.11)`；同 GPU、同模型也不是给五项统一乘一个系数即可迁移。已记录[默认先验、按阶段短标定与留出窗口验收](./refine_scheduling.md#标定体验用户换环境不应从修改系数开始)的设计。此次为历史数据换算，不是新测速；未实现 profile 加载、自动标定或自动选策略。
