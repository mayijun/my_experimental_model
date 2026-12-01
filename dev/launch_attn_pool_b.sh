#!/usr/bin/env bash
# 方案 B 验证：与 jepa_scratch_attn_pool（baseline，scale=1.0）完全同配置，
# 唯一差异 = --pac-readout-lr-scale 3.0（attn_pool.query 独立高 lr 组）。
# 目的：验证 B 加速 image/psi query 学习（math.md 项目 12），tiny 冒烟已证 img rel 3.1×。
# 判据（与 baseline 同 step=100 对比）：
#   - image_online.attn_pool.query 相对初始化 cos↓ / rel↑（应明显大于 baseline 的 cos=0.9999/rel=0.016）
#   - 无 NaN，loss 与 baseline 同量级；align_std / align_gauss 不退化
# 用法同 launch_attn_pool.sh，可被环境变量覆盖：
#   LOGDIR / SAVE / BATCH / GRAD_ACCUM / STEPS / SAVE_EVERY / OPTIM / READOUT_LR_SCALE
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
jepa_resolve_python "attn-pool-b"

RUNS_DIR="${RUNS_DIR:-/root/autodl-tmp/jepa_autodl/runs}"
DATA_CONFIG="${DATA_CONFIG:-/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json}"
LOGDIR="${LOGDIR:-/root/tf-logs/jepa_scratch_attn_pool_b}"
SAVE="${SAVE:-$RUNS_DIR/jepa_scratch_attn_pool_b.pt}"

BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"   # B_eff = 6：与 baseline/pairalign 一致
STEPS="${STEPS:-100}"           # 只跑 100 步存盘退出（与 baseline 同步数对比）
SAVE_EVERY="${SAVE_EVERY:-100}"
OPTIM="${OPTIM:-adafactor}"
READOUT_POOL="${READOUT_POOL:-attn}"
READOUT_LR_SCALE="${READOUT_LR_SCALE:-3.0}"   # 方案 B
# 固定匹配 jepa_scratch_pairalign / baseline：
RU="${RU:-0.2}"
PAIR="${PAIR:-0.1}"
PP_VAR="${PP_VAR:-0.5}"
PP_COV="${PP_COV:-0.1}"
TKR="${TKR:-0.05}"

if [[ ! -f "$DATA_CONFIG" ]]; then
  echo "[attn-pool-b] 数据 manifest 不存在：$DATA_CONFIG"
  exit 2
fi

mkdir -p "$LOGDIR" "$(dirname "$SAVE")"
jepa_export_env
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[attn-pool-b] repo=$REPO  从 scratch 随机初始化，不 resume"
echo "[attn-pool-b] preset=3b image=256 readout_pool=$READOUT_POOL readout_lr_scale=$READOUT_LR_SCALE"
echo "[attn-pool-b] 与 baseline jepa_scratch_attn_pool 唯一差异：--pac-readout-lr-scale $READOUT_LR_SCALE"
echo "[attn-pool-b] B=$BATCH grad_accum=$GRAD_ACCUM steps=$STEPS optim=$OPTIM  save=$SAVE  logdir=$LOGDIR"

cd "$REPO"
"$PY" -m training.train \
  --preset 3b --image-size 256 --readout-pool "$READOUT_POOL" \
  --pac-readout-lr-scale "$READOUT_LR_SCALE" \
  --data real --data-config "$DATA_CONFIG" \
  --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --optim "$OPTIM" \
  --readout-unif-weight "$RU" --pair-readout-align-weight "$PAIR" \
  --token-rank-weight "$TKR" \
  --psi-pooled-var-weight "$PP_VAR" --psi-pooled-cov-weight "$PP_COV" \
  --steps "$STEPS" --save "$SAVE" --save-every "$SAVE_EVERY" --save-dtype bf16 \
  --logdir "$LOGDIR" --seed 42 > "$LOGDIR/run.log" 2>&1

echo "[attn-pool-b] 完成。日志：$LOGDIR/run.log  TensorBoard：tensorboard --logdir $LOGDIR"
