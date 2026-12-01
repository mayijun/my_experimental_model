#!/usr/bin/env bash
# 从零训练：3b 预设 + image=256，复现 jepa_attn_ab 架构，随机初始化，不 --resume。
# 修复已在代码中：token_rank AC buffer（losses.py / jepa.py）。
# 用法与 launch_fix2b.sh 同构，全部参数可被环境变量覆盖：
#   DATA_CONFIG / SAVE / LOGDIR / BATCH / GRAD_ACCUM / STEPS / SAVE_EVERY / OPTIM
#   PP_VAR / PP_COV / TKR  命题 D 修复权重，默认 0.5 / 0.1 / 0.05
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_PY="$REPO/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3 || command -v python || true)"
  [[ -z "$PY" ]] && { echo "[scratch] 找不到 python（.venv 不存在且系统无 python3）"; exit 2; }
  echo "[scratch] 警告：仓库 .venv 不存在，回退到系统 $PY"
fi

RUNS_DIR="${RUNS_DIR:-/root/autodl-tmp/jepa_autodl/runs}"
DATA_CONFIG="${DATA_CONFIG:-/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json}"
LOGDIR="${LOGDIR:-/root/tf-logs/jepa_scratch_fix2b}"
SAVE="${SAVE:-$RUNS_DIR/jepa_scratch_fix2b.pt}"

BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"   # B_eff = B * grad_accum = 6：token_rank IPR 可测的最小稳定 batch
STEPS="${STEPS:-500}"
SAVE_EVERY="${SAVE_EVERY:-250}"
OPTIM="${OPTIM:-adafactor}"
PP_VAR="${PP_VAR:-0.5}"
PP_COV="${PP_COV:-0.1}"
TKR="${TKR:-0.05}"

if [[ ! -f "$DATA_CONFIG" ]]; then
  echo "[scratch] 数据 manifest 不存在：$DATA_CONFIG"
  exit 2
fi

mkdir -p "$LOGDIR" "$(dirname "$SAVE")"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# 10B 模型 backward 峰值接近 80GB 上限，Adafactor 状态 + EMA 在 step1 后才分配，
# 配合 PyTorch 默认分配器的碎片化会导致 step2 需要连续大块时 OOM。expandable_segments
# 让分配器按需扩段而非预占大块，直接回收 9GB+ 预留未分配内存（错误信息官方推荐）。
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[scratch] repo=$REPO  (从 scratch 随机初始化，不 resume)"
echo "[scratch] preset=3b image=256  data=$DATA_CONFIG"
echo "[scratch] B=$BATCH grad_accum=$GRAD_ACCUM (B_eff=$((BATCH*GRAD_ACCUM))) steps=$STEPS optim=$OPTIM"
echo "[scratch] 命题D修复：psi_pooled_var=$PP_VAR psi_pooled_cov=$PP_COV token_rank=$TKR"
echo "[scratch] save=$SAVE  logdir=$LOGDIR"
echo "[scratch] 期望：token_ipr 不再钉死 1.0（B_eff=6 可测），早期即预防 token 秩塌缩"

cd "$REPO"
"$PY" -m training.train \
  --preset 3b --image-size 256 \
  --data real --data-config "$DATA_CONFIG" \
  --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --optim "$OPTIM" \
  --token-rank-weight "$TKR" \
  --psi-pooled-var-weight "$PP_VAR" --psi-pooled-cov-weight "$PP_COV" \
  --steps "$STEPS" --save "$SAVE" --save-every "$SAVE_EVERY" --save-dtype bf16 \
  --logdir "$LOGDIR" --seed 42 > "$LOGDIR/run.log" 2>&1

echo "[scratch] 完成。日志：$LOGDIR/run.log  TensorBoard：tensorboard --logdir $LOGDIR"
