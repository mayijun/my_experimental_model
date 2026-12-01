#!/usr/bin/env bash
# 命题 A 验证：3b + image=256 + 命题D 全开（与 jepa_scratch_pairalign 完全同配置），
# 唯一 cfg 差异 = --readout-pool attn（mean → attn-pool 读出）。
# 假设（math.md §2.2.8.1.2 命题 A，Lean 已验证）：attn-pool 在激活膨胀处把读出方差放大 ≥1.3×，
# 让被 mean-pool 稀释到 σ≈0.005 的读出信号恢复，逃逸损失（含命题D token_rank）有信号可作用。
# 判据：align_std 突破 0.10、align_gauss 跌破 0.97、step>500（warmup 后）维持。
# 用法同 launch_scratch.sh，全部参数可被环境变量覆盖：
#   LOGDIR / SAVE / BATCH / GRAD_ACCUM / STEPS / SAVE_EVERY / OPTIM
#   RU=0.2 / PAIR=0.1 / PP_VAR=0.5 / PP_COV=0.1 / TKR=0.05  (固定匹配 pairalign)
#   READOUT_POOL=attn
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_PY="$REPO/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3 || command -v python || true)"
  [[ -z "$PY" ]] && { echo "[attn-pool] 找不到 python"; exit 2; }
fi

RUNS_DIR="${RUNS_DIR:-/root/autodl-tmp/jepa_autodl/runs}"
DATA_CONFIG="${DATA_CONFIG:-/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json}"
LOGDIR="${LOGDIR:-/root/tf-logs/jepa_scratch_attn_pool}"
SAVE="${SAVE:-$RUNS_DIR/jepa_scratch_attn_pool.pt}"

BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"   # B_eff = 6：与 pairalign 一致
STEPS="${STEPS:-1000}"           # 跑过 warmup(500) 看维持
SAVE_EVERY="${SAVE_EVERY:-250}"
OPTIM="${OPTIM:-adafactor}"
READOUT_POOL="${READOUT_POOL:-attn}"
# 固定匹配 jepa_scratch_pairalign：
RU="${RU:-0.2}"
PAIR="${PAIR:-0.1}"
PP_VAR="${PP_VAR:-0.5}"
PP_COV="${PP_COV:-0.1}"
TKR="${TKR:-0.05}"

if [[ ! -f "$DATA_CONFIG" ]]; then
  echo "[attn-pool] 数据 manifest 不存在：$DATA_CONFIG"
  exit 2
fi

mkdir -p "$LOGDIR" "$(dirname "$SAVE")"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[attn-pool] repo=$REPO  从 scratch 随机初始化，不 resume"
echo "[attn-pool] preset=3b image=256 readout_pool=$READOUT_POOL  data=$DATA_CONFIG"
echo "[attn-pool] B=$BATCH grad_accum=$GRAD_ACCUM (B_eff=$((BATCH*GRAD_ACCUM))) steps=$STEPS optim=$OPTIM"
echo "[attn-pool] 同 pairalign 配置：RU=$RU PAIR=$PAIR PP_VAR=$PP_VAR PP_COV=$PP_COV TKR=$TKR"
echo "[attn-pool] 与 pairalign 唯一差异：readout_pool=$READOUT_POOL (pairalign=mean)"
echo "[attn-pool] save=$SAVE  logdir=$LOGDIR"
echo "[attn-pool] 判据：align_std>0.10 且 align_gauss<0.97，step>500 维持"

cd "$REPO"
"$PY" -m training.train \
  --preset 3b --image-size 256 --readout-pool "$READOUT_POOL" \
  --data real --data-config "$DATA_CONFIG" \
  --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --optim "$OPTIM" \
  --readout-unif-weight "$RU" --pair-readout-align-weight "$PAIR" \
  --token-rank-weight "$TKR" \
  --psi-pooled-var-weight "$PP_VAR" --psi-pooled-cov-weight "$PP_COV" \
  --steps "$STEPS" --save "$SAVE" --save-every "$SAVE_EVERY" --save-dtype bf16 \
  --logdir "$LOGDIR" --seed 42 > "$LOGDIR/run.log" 2>&1

echo "[attn-pool] 完成。日志：$LOGDIR/run.log  TensorBoard：tensorboard --logdir $LOGDIR"
