#!/usr/bin/env bash
# Qwen3.5-4B dense Claude Code GRPO on SWE-reBench (Mido sandbox), VeOmni colocate_async on 64 A100 GPUs (8 nodes x 8).
# Run from the repository root. Extra Hydra overrides can be appended as arguments.
set -xeuo pipefail

# ============================================================================
# User Configuration Block
# ============================================================================

PROJECT_NAME=${PROJECT_NAME:-"Uni-Agent-Qwen3.5-4B-veomni"}
EXP_NAME=${EXP_NAME:-"claude_code_mido_200t_128k_pr8201_fs_all_from464525190_20261218_saveoff"}
MODEL_PATH=${MODEL_PATH:-"/mnt/hdfs/yyding/models/Qwen3.5-4B"}
TRAIN_FILE=${TRAIN_FILE:-"/mnt/hdfs/yyding/data/uni_agent/swe_rebench_filtered_1150.parquet"}
TEST_FILE=${TEST_FILE:-"/mnt/hdfs/yyding/data/uni_agent/swe_bench_verified.parquet"}
RUNTIME_DIR=${RUNTIME_DIR:-"/mnt/hdfs/__MERLIN_USER_DIR__"}
TASK_CONFIG=${TASK_CONFIG:-"/mnt/hdfs/yyding/data/uni_agent/task_config/task_config_claude_code_mido.yaml"}
CONCURRENCY=${CONCURRENCY:-1024}

# Loss & Rollout Correction: Bypass REINFORCE + Token-TIS + Score Centering (no IS masking)
BYPASS_MODE=${BYPASS_MODE:-True}
LOSS_MODE=${LOSS_MODE:-bypass_mode}
BYPASS_LOSS_TYPE=${BYPASS_LOSS_TYPE:-reinforce}
SCORE_CENTERING=${SCORE_CENTERING:-True}
TOPK_LOG_PROBS=${TOPK_LOG_PROBS:-128}
ROLLOUT_IS=${ROLLOUT_IS:-token}
ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0}
ROLLOUT_RS=${ROLLOUT_RS:-null}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-"seq-mean-token-mean"}

# Dynamic Sampling (DAPO zero-variance group filtering + 1-for-1 async refill)
FILTER_ZERO_ADV_GROUPS=${FILTER_ZERO_ADV_GROUPS:-True}
FILTER_GROUPS_METRIC=${FILTER_GROUPS_METRIC:-reward}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-1}
NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-1}
MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-8}
MAX_OFF_POLICY_STRATEGY=${MAX_OFF_POLICY_STRATEGY:-drop}

# VeOmni Parallelism & Kernels (equivalent to Megatron TP1 / PP1 / CP4 + full recompute + offload + fused ops)
ULYSSES_SP=${ULYSSES_SP:-4}
FSDP_SIZE=${FSDP_SIZE:--1}
OFFLOAD=${OFFLOAD:-True}
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}
QWEN35_LINEAR_IMPL=${QWEN35_LINEAR_IMPL:-fla}
LIGER_IMPL=${LIGER_IMPL:-liger_kernel}
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-True}
FUSED_KERNEL_BACKEND=${FUSED_KERNEL_BACKEND:-auto}
PAD_TO_LENGTH=${PAD_TO_LENGTH:-True}

# ============================================================================

project_name=${PROJECT_NAME:-"Uni-Agent-Qwen3.5-4B-veomni"}
exp_name=${EXP_NAME:-"$(date +%Y%m%d%H)_exp"}

MODEL_PATH=${MODEL_PATH:-"${DATA_DIR}/models/Qwen3.5-4B"}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/data/uni_agent/swe_rebench_filtered_1150.parquet"}
TEST_FILE=${TEST_FILE:-"${DATA_DIR}/data/uni_agent/swe_bench_verified.parquet"}

RUNTIME_ENV=${RUNTIME_ENV:-"examples/quickstart/training/runtime_env_uv.yaml"}
CKPTS_DIR=${CKPTS_DIR:-"${RUNTIME_DIR}/ckpts/${project_name}/${exp_name}"}
AGENT_LOG_DIR=${AGENT_LOG_DIR:-"${RUNTIME_DIR}/logs/${project_name}/${exp_name}"}
export WANDB_DIR=${WANDB_DIR:-"${AGENT_LOG_DIR}/wandb"}
# Must be launched from the repository root so Ray packages both `verl/` and `uni_agent/`.
TASK_CONFIG=${TASK_CONFIG:-"/mnt/hdfs/yyding/data/uni_agent/task_config/task_config_claude_code_mido.yaml"}
TOOL_PARSER=${TOOL_PARSER:-"qwen3_coder"}    # gateway tool-call parser; MUST match the model chat template
GATEWAY_COUNT=${GATEWAY_COUNT:-32}           # gateway actors fronting the engines
CONCURRENCY=${CONCURRENCY:-1024}             # max in-flight rollout sessions (runner cap)
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"$(basename "${MODEL_PATH}")"}
MASK_UNFINISHED_EPISODE=${MASK_UNFINISHED_EPISODE:-False}  # opt-in: zero the loss mask for unfinished episodes

rollout_mode=${ROLLOUT_MODE:-"async"}
rollout_name=${ROLLOUT_NAME:-"vllm"}

UV_PROJECT_DIR=${UV_PROJECT_DIR:-"${VERL_UV_PROJECT:-/home/tiger/uv_project}"}
if [ "${VERL_USE_UV:-1}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ]; then
    UV_RUN=(
        uv run
        --frozen
        --offline
        --project "${UV_PROJECT_DIR}"
        --python 3.12
        --extra "${rollout_name}"
        --extra veomni
        --extra mido
        --extra swebench
    )
else
    UV_RUN=(env)
fi

# Algorithm parameters
adv_estimator=${ADV_ESTIMATOR:-grpo}

use_kl_in_reward=${USE_KL_IN_REWARD:-False}
kl_coef=${KL_COEF:-0.0}
use_kl_loss=${USE_KL_LOSS:-False}
kl_loss_coef=${KL_LOSS_COEF:-1e-3}

clip_ratio_low=${CLIP_RATIO_LOW:-0.2}
clip_ratio_high=${CLIP_RATIO_HIGH:-0.28}
clip_ratio_c=${CLIP_RATIO_C:-10}

# Response length parameters
max_prompt_length=${MAX_PROMPT_LENGTH:-$((1024 * 8))}
max_response_length=${MAX_RESPONSE_LENGTH:-$((1024 * 128))}
enable_overlong_buffer=${ENABLE_OVERLONG_BUFFER:-False}
overlong_buffer_len=${OVERLONG_BUFFER_LEN:-$((1024 * 4))}  # unused
overlong_penalty_factor=${OVERLONG_PENALTY_FACTOR:-1.0}

loss_agg_mode=${LOSS_AGG_MODE:-"seq-mean-token-mean"}
loss_mode=${LOSS_MODE:-bypass_mode}
# Dynamic Sampling: evict groups whose rewards are all equal (zero GRPO advantage) and refill per prompt.
filter_zero_adv_groups=${FILTER_ZERO_ADV_GROUPS:-True}
filter_groups_metric=${FILTER_GROUPS_METRIC:-reward}
gen_batch_size=${GEN_BATCH_SIZE:-1}
max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD:-8}
max_off_policy_strategy=${MAX_OFF_POLICY_STRATEGY:-drop}

# Sampling (score centering requires top_p=1.0 and top_k=-1 during training rollout)
temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
top_k=${TOP_K:--1}
topk_log_probs=${TOPK_LOG_PROBS:-128}
val_temperature=${VAL_TEMPERATURE:-1.0}
val_top_p=${VAL_TOP_P:-0.95}
val_top_k=${VAL_TOP_K:--1}

# Optimizer (VeOmni)
lr=${LR:-1e-6}
lr_warmup_steps_ratio=${LR_WARMUP_STEPS_RATIO:-0.0}
weight_decay=${WEIGHT_DECAY:-0.01}
clip_grad=${CLIP_GRAD:-1.0}

# VeOmni & Performance Parameters
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-True}
offload=${OFFLOAD:-True}
gen_tp=${GEN_TP:-1}
ulysses_sp=${ULYSSES_SP:-${CP:-4}}
fsdp_size=${FSDP_SIZE:--1}
attn_impl=${ATTN_IMPL:-flash_attention_2}
# Qwen3.5 GatedDeltaNet varlen kernels in VeOmni ("fla" required when use_remove_padding=True)
qwen35_linear_impl=${QWEN35_LINEAR_IMPL:-fla}
liger_impl=${LIGER_IMPL:-liger_kernel}
use_fused_kernels=${USE_FUSED_KERNELS:-True}
fused_kernel_backend=${FUSED_KERNEL_BACKEND:-auto}
pad_to_length=${PAD_TO_LENGTH:-True}
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) / ulysses_sp))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) / ulysses_sp))
gpu_memory_utilization=${GPU_MEM_UTIL:-0.8}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-32768}
CE_BACKEND=${CE_BACKEND:-nccl}  # weight-sync checkpoint engine

# Rollout-only speculative decoding with the checkpoint's MTP layer. Weight sync does not
# carry the MTP layer, so the rollout engine loads the real checkpoint (load_format=auto).
ENABLE_MTP=${ENABLE_MTP:-False}
MTP_NUM_SPECULATIVE_TOKENS=${MTP_NUM_SPECULATIVE_TOKENS:-2}

# V1 colocate_async topology: actor + rollout share every GPU (rollout replicas sleep during
# the train step), so NNODES is the total node count.
NNODES=${NNODES:-8}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

train_prompt_bsz=${TRAIN_PROMPT_BSZ:-64}
n_resp_per_prompt=${N_RESP_PER_PROMPT:-8}
train_prompt_mini_bsz=${PPO_MINI_BATCH_SIZE:-64}
# Prefetch window: num_warmup_batches extra batches on top of the one consumed each step,
# i.e. (1 + NUM_WARMUP_BATCHES) * TRAIN_PROMPT_BSZ * N_RESP_PER_PROMPT sessions in flight.
num_warmup_batches=${NUM_WARMUP_BATCHES:-1}
total_training_steps=${TOTAL_TRAINING_STEPS:-null}
test_freq=${TEST_FREQ:-10}
save_freq=${SAVE_FREQ:--1}

# ============================================================================
# Rollout Correction: Bypass REINFORCE + Token-TIS + Score Centering (no IS masking)
# - single float rollout_is_threshold => TIS upper clamp only (no OOB zero-masking)
# - rollout_rs=null => no rejection-sampling masking
# - score_centering=True => requires bypass_mode=True, loss_type=reinforce, topk_log_probs>0
# ============================================================================
bypass_mode=${BYPASS_MODE:-True}
bypass_loss_type=${BYPASS_LOSS_TYPE:-reinforce}
score_centering=${SCORE_CENTERING:-True}
rollout_is=${ROLLOUT_IS:-token}
rollout_is_threshold=${ROLLOUT_IS_THRESHOLD:-2.0}
rollout_is_batch_normalize=${ROLLOUT_IS_BATCH_NORMALIZE:-False}
rollout_rs=${ROLLOUT_RS:-null}
rollout_rs_threshold=${ROLLOUT_RS_THRESHOLD:-null}

if [[ "${ENABLE_MTP}" == "True" ]]; then
    mtp_overrides=(
        ++actor_rollout_ref.rollout.mtp._target_=verl.workers.config.MtpConfig
        ++actor_rollout_ref.rollout.mtp.enable=True
        ++actor_rollout_ref.rollout.mtp.enable_rollout=True
        ++actor_rollout_ref.rollout.mtp.method=mtp
        ++actor_rollout_ref.rollout.mtp.num_speculative_tokens="${MTP_NUM_SPECULATIVE_TOKENS}"
        actor_rollout_ref.rollout.load_format=auto
    )
else
    mtp_overrides=()
fi

mkdir -p "${WANDB_DIR}"

"${UV_RUN[@]}" python3 -m verl.trainer.main_ppo \
    --config-name=ppo_trainer \
    model_engine=veomni \
    "ray_kwargs.ray_init.runtime_env.py_executable='${UV_RUN[*]} python3'" \
    trainer.use_v1=True \
    trainer.v1.mini_batch_mode=fixed_sample \
    trainer.v1.trainer_mode=colocate_async \
    trainer.v1.colocate_async.watermark_batches=$((1 + num_warmup_batches)) \
    trainer.v1.sampler.max_off_policy_threshold=${max_off_policy_threshold} \
    trainer.v1.sampler.max_off_policy_strategy=${max_off_policy_strategy} \
    transfer_queue.enable=True \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.gen_batch_size=${gen_batch_size} \
    data.return_raw_chat=True \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.filter_groups.enable=${filter_zero_adv_groups} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=${use_fused_kernels} \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=${fused_kernel_backend} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=${clip_ratio_c} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.pad_to_length=${pad_to_length} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.optim.optimizer=adamw \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${lr_warmup_steps_ratio} \
    actor_rollout_ref.actor.optim.lr_scheduler_type='constant' \
    actor_rollout_ref.actor.optim.weight_decay=${weight_decay} \
    actor_rollout_ref.actor.optim.clip_grad=${clip_grad} \
    actor_rollout_ref.actor.veomni.fsdp_size=${fsdp_size} \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=${ulysses_sp} \
    actor_rollout_ref.actor.veomni.expert_parallel_size=1 \
    actor_rollout_ref.actor.veomni.param_offload=${offload} \
    actor_rollout_ref.actor.veomni.optimizer_offload=${offload} \
    actor_rollout_ref.actor.veomni.attn_implementation=${attn_impl} \
    actor_rollout_ref.actor.veomni.rms_norm_implementation=${liger_impl} \
    actor_rollout_ref.actor.veomni.gated_mlp_implementation=${liger_impl} \
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=${liger_impl} \
    actor_rollout_ref.actor.veomni.rotary_pos_emb_vision_implementation=${liger_impl} \
    actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=${qwen35_linear_impl} \
    actor_rollout_ref.actor.veomni.causal_conv1d_implementation=${qwen35_linear_impl} \
    actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=${qwen35_linear_impl} \
    algorithm.rollout_correction.bypass_mode=${bypass_mode} \
    algorithm.rollout_correction.loss_type=${bypass_loss_type} \
    algorithm.rollout_correction.rollout_is=${rollout_is} \
    algorithm.rollout_correction.rollout_is_threshold=${rollout_is_threshold} \
    algorithm.rollout_correction.rollout_is_batch_normalize=${rollout_is_batch_normalize} \
    algorithm.rollout_correction.rollout_rs=${rollout_rs} \
    algorithm.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    algorithm.rollout_correction.score_centering=${score_centering} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=${bypass_mode} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=${bypass_loss_type} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=${rollout_is} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=${rollout_is_threshold} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=${rollout_is_batch_normalize} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=${rollout_rs} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=${score_centering} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra'] \
    actor_rollout_ref.actor.checkpoint.load_contents=['model','optimizer','extra'] \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    ++actor_rollout_ref.rollout.multi_turn.format=${TOOL_PARSER} \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter \
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT} \
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${AGENT_LOG_DIR} \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${CONCURRENCY} \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=all \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=${TASK_CONFIG} \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=${SERVED_MODEL_NAME} \
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=${MASK_UNFINISHED_EPISODE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND} \
    actor_rollout_ref.rollout.prompt_length=${max_prompt_length} \
    actor_rollout_ref.rollout.response_length=${max_response_length} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens} \
    actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.topk_log_probs=${topk_log_probs} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${val_top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.nccl_timeout=9600 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    "${mtp_overrides[@]}" \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.ref.veomni.fsdp_size=${fsdp_size} \
    actor_rollout_ref.ref.veomni.ulysses_parallel_size=${ulysses_sp} \
    actor_rollout_ref.ref.veomni.param_offload=${offload} \
    actor_rollout_ref.ref.veomni.attn_implementation=${attn_impl} \
    actor_rollout_ref.ref.veomni.rms_norm_gated_implementation=${qwen35_linear_impl} \
    actor_rollout_ref.ref.veomni.causal_conv1d_implementation=${qwen35_linear_impl} \
    actor_rollout_ref.ref.veomni.chunk_gated_delta_rule_implementation=${qwen35_linear_impl} \
    reward.reward_manager.name=dapo \
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner \
    reward.custom_reward_function.name=score_from_runner_result \
    +reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward.reward_kwargs.max_resp_len=${max_response_length} \
    trainer.logger=['console','wandb'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.val_before_train=True \
    trainer.save_freq=${save_freq} \
    trainer.total_epochs=10 \
    trainer.total_training_steps="${total_training_steps}" \
    trainer.resume_mode=auto \
    trainer.log_val_generations=10 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.test_freq="${test_freq}" \
    "$@"
