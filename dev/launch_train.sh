#!/usr/bin/env bash
# dev/launch_train.sh —— 通用训练启动模板（取代此前各实验绑定的 launch_*.sh，那些脚本已随 dev 重构删除）。
#
# 设计原则（见 AGENTS.md「dev/ 目录通用化约束」）：
#   不把任何特定 run 名 / 特定权重配方焊死在脚本里。所有配置通过环境变量传入；
#   未设置的可选项不会拼到命令里，因此同一脚本可启动任意配方的训练。
#
# 必需：
#   RUN_NAME      用于推导 LOGDIR / SAVE（也可直接覆盖 LOGDIR / SAVE）
#   DATA_CONFIG   数据 manifest 路径
#
# 常用可覆盖项（均有通用默认值，非 run 绑定）：
#   PRESET (默认 3b) / IMAGE_SIZE (默认 256)
#   BATCH / GRAD_ACCUM / STEPS / SAVE_EVERY / SAVE_DTYPE / OPTIM / SEED
#   RESUME_CKPT        非空 → 加 --resume（从塌缩 / 旧 ckpt 续训）
#   READOUT_POOL       非空 → 加 --readout-pool
#   READOUT_LR_SCALE   非空 → 加 --pac-readout-lr-scale
#   RU / PAIR / PP_VAR / PP_COV   非空 → 加对应 loss 权重 flag（TKR token-rank 已移除，见 §2.2.10.7）
#   RUNS_DIR (默认 /root/autodl-tmp/jepa_autodl/runs)
#   TB_LOGS_DIR (默认 /root/tf-logs) → LOGDIR=$TB_LOGS_DIR/$RUN_NAME, SAVE=$RUNS_DIR/$RUN_NAME.pt
#   EXTRA_ARGS         额外透传给 training.train 的参数字符串
#   SUMMARIZE=1        训练结束后自动跑 dev/summarize_health.py $LOGDIR/run.log
#
# 用法示例：
#   RUN_NAME=scratch_baseline DATA_CONFIG=/path/manifest.json bash dev/launch_train.sh
#   RUN_NAME=fix2b RESUME_CKPT=/path/collapsed.pt PP_VAR=0.5 PP_COV=0.1 bash dev/launch_train.sh
#   RUN_NAME=attn_b READOUT_POOL=attn READOUT_LR_SCALE=3.0 bash dev/launch_train.sh
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
jepa_resolve_python "train"

RUN_NAME="${RUN_NAME:-}"
if [[ -z "$RUN_NAME" ]]; then
  echo "[launch_train] 必须设置 RUN_NAME（用于推导 LOGDIR/SAVE），例如 RUN_NAME=myexp" >&2
  exit 2
fi

RUNS_DIR="${RUNS_DIR:-/root/autodl-tmp/jepa_autodl/runs}"
TB_LOGS_DIR="${TB_LOGS_DIR:-/root/tf-logs}"
DATA_CONFIG="${DATA_CONFIG:-}"
LOGDIR="${LOGDIR:-$TB_LOGS_DIR/$RUN_NAME}"
SAVE="${SAVE:-$RUNS_DIR/$RUN_NAME.pt}"

PRESET="${PRESET:-3b}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"
STEPS="${STEPS:-1000}"
SAVE_EVERY="${SAVE_EVERY:-250}"
SAVE_DTYPE="${SAVE_DTYPE:-bf16}"
OPTIM="${OPTIM:-adafactor}"
SEED="${SEED:-42}"

if [[ -z "$DATA_CONFIG" ]]; then
  echo "[launch_train] 必须设置 DATA_CONFIG（数据 manifest 路径）" >&2
  exit 2
fi
if [[ ! -f "$DATA_CONFIG" ]]; then
  echo "[launch_train] 数据 manifest 不存在：$DATA_CONFIG" >&2
  exit 2
fi
if [[ -n "${RESUME_CKPT:-}" && ! -f "$RESUME_CKPT" ]]; then
  echo "[launch_train] RESUME_CKPT 不存在：$RESUME_CKPT" >&2
  exit 2
fi

mkdir -p "$LOGDIR" "$(dirname "$SAVE")"
jepa_export_env
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 只拼入已设置（非空）的可选项，不强制任何特定配方。
args=(
  --preset "$PRESET" --image-size "$IMAGE_SIZE"
  --data real --data-config "$DATA_CONFIG"
  --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --optim "$OPTIM"
  --steps "$STEPS" --save "$SAVE" --save-every "$SAVE_EVERY" --save-dtype "$SAVE_DTYPE"
  --logdir "$LOGDIR" --seed "$SEED"
)
[[ -n "${RESUME_CKPT:-}" ]]      && args+=(--resume "$RESUME_CKPT")
[[ -n "${READOUT_POOL:-}" ]]     && args+=(--readout-pool "$READOUT_POOL")
[[ -n "${READOUT_LR_SCALE:-}" ]] && args+=(--pac-readout-lr-scale "$READOUT_LR_SCALE")
[[ -n "${RU:-}" ]]               && args+=(--readout-unif-weight "$RU")
[[ -n "${PAIR:-}" ]]             && args+=(--pair-readout-align-weight "$PAIR")
# TKR (token-rank) 已移除（§2.2.10.7，由 token_spectral 统一承担）；PP_VAR / PP_COV 保留
[[ -n "${PP_VAR:-}" ]]           && args+=(--psi-pooled-var-weight "$PP_VAR")
[[ -n "${PP_COV:-}" ]]           && args+=(--psi-pooled-cov-weight "$PP_COV")
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($EXTRA_ARGS)
  args+=("${extra_arr[@]}")
fi

echo "[launch_train] repo=$REPO  run=$RUN_NAME"
echo "[launch_train] preset=$PRESET image=$IMAGE_SIZE  data=$DATA_CONFIG"
echo "[launch_train] B=$BATCH grad_accum=$GRAD_ACCUM (B_eff=$((BATCH*GRAD_ACCUM))) steps=$STEPS optim=$OPTIM"
echo "[launch_train] save=$SAVE  logdir=$LOGDIR"
[[ -n "${RESUME_CKPT:-}" ]] && echo "[launch_train] resume=$RESUME_CKPT"
echo "[launch_train] cmd: $PY -m training.train ${args[*]}"

cd "$REPO"
"$PY" -m training.train "${args[@]}" > "$LOGDIR/run.log" 2>&1

echo "[launch_train] 完成。日志：$LOGDIR/run.log  TensorBoard：tensorboard --logdir $LOGDIR"
if [[ "${SUMMARIZE:-0}" == "1" ]]; then
  echo "[launch_train] 健康断言汇总："
  "$PY" "$REPO/dev/summarize_health.py" "$LOGDIR/run.log" || true
fi
