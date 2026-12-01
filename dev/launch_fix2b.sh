#!/usr/bin/env bash
# Fix 2b 验证：给 token_rank 加 AC buffer（B_eff = grad_accum * B），从塌缩 checkpoint 续训。
# 预期：token_rank 从修复前钉死的 ~2.0 降至 <1.5（B_eff=6 上 IPR 可测、逃逸梯度存活）。
# 对齐 Fix1 基线（--psi-pooled-var/cov-weight），仅单点改动 token_rank 的有效 batch。
#
# 本脚本是 dev/ 反塌缩枢纽里「中大规模真实数据」的修复验证入口，与同目录脚本分工：
#   * dev/smoke_L1.sh        —— small 合成数据，健康门控基线（快、CPU 可跑）；
#   * dev/smoke_param_sweep.sh —— 参数矩阵扫描，定位哪个开关避免哪类塌缩；
#   * dev/launch_fix2b.sh （本文件）—— 在真实数据 / 3b 规模上续训验证某个修复是否真的生效；
#   * dev/diag_*.py          —— 在训练出的（塌缩 / 修复后）checkpoint 上做根因诊断。
#
# 默认值沿用远程已验证生效的配方（AutoDL 路径），全部可被环境变量覆盖，因此同一脚本也能
# 在本地 / 其它机器上复现：
#   RESUME_CKPT   续训起点（塌缩权重），默认 /root/autodl-tmp/jepa_autodl/runs/jepa_attn_ab.pt
#   DATA_CONFIG   中档 manifest（真实图文对），默认 /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json
#   SAVE          落盘路径，默认 $RUNS_DIR/jepa_fix2b_acbuf.pt
#   LOGDIR        TensorBoard / 日志目录，默认 /root/tf-logs/jepa_fix2b_acbuf
#   BATCH / GRAD_ACCUM / STEPS / SAVE_EVERY / OPTIM
#   PP_VAR / PP_COV / TKR   命题 D 修复权重，默认 0.5 / 0.1 / 0.05（已验证）
#
# 用法：
#   bash dev/launch_fix2b.sh                                   # 用默认 AutoDL 配方
#   STEPS=800 SAVE_EVERY=200 bash dev/launch_fix2b.sh          # 加长验证
#   RESUME_CKPT=/path/to/collapsed.pt DATA_CONFIG=/path/m.json bash dev/launch_fix2b.sh
#
# 跑完用 dev/summarize_health.py $LOGDIR/run.log 查看健康断言是否通过（修复后应 readout_cos↓、
# token_ipr↓，对应 evaluation/health.py 的门控阈值）。
set -euo pipefail

# ---- 路径解析 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_PY="$REPO/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3 || command -v python || true)"
  [[ -z "$PY" ]] && { echo "[fix2b] 找不到 python（.venv 不存在且系统无 python3）"; exit 2; }
  echo "[fix2b] 警告：仓库 .venv 不存在，回退到系统 $PY"
fi

# ---- 可覆盖参数（默认 = 远程已验证生效的 AutoDL 配方）----
RUNS_DIR="${RUNS_DIR:-/root/autodl-tmp/jepa_autodl/runs}"
RESUME_CKPT="${RESUME_CKPT:-/root/autodl-tmp/jepa_autodl/runs/jepa_attn_ab.pt}"
DATA_CONFIG="${DATA_CONFIG:-/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json}"
LOGDIR="${LOGDIR:-/root/tf-logs/jepa_fix2b_acbuf}"
SAVE="${SAVE:-$RUNS_DIR/jepa_fix2b_acbuf.pt}"

BATCH="${BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"          # B_eff = B * grad_accum = 6：token_rank IPR 可测的最小稳定 batch
STEPS="${STEPS:-450}"
SAVE_EVERY="${SAVE_EVERY:-150}"
OPTIM="${OPTIM:-adafactor}"
# 命题 D 修复权重（Fix1 基线 + Fix2 token_rank），远程已验证生效（见 dev/smoke_L1.sh 注释）。
PP_VAR="${PP_VAR:-0.5}"
PP_COV="${PP_COV:-0.1}"
TKR="${TKR:-0.05}"

# ---- 校验关键输入 ----
if [[ ! -f "$RESUME_CKPT" ]]; then
  echo "[fix2b] 续训起点不存在：$RESUME_CKPT"
  echo "        请用 RESUME_CKPT=/path/to/collapsed.pt 指定塌缩 checkpoint，或先在该路径产出它。"
  exit 2
fi
if [[ ! -f "$DATA_CONFIG" ]]; then
  echo "[fix2b] 数据 manifest 不存在：$DATA_CONFIG"
  echo "        可用 scripts/train_on_AutoDL.py 先生成，或用 DATA_CONFIG= 指定。"
  exit 2
fi

mkdir -p "$LOGDIR" "$(dirname "$SAVE")"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "[fix2b] repo=$REPO"
echo "[fix2b] resume=$RESUME_CKPT  data=$DATA_CONFIG"
echo "[fix2b] B=$BATCH grad_accum=$GRAD_ACCUM (B_eff=$((BATCH*GRAD_ACCUM))) steps=$STEPS optim=$OPTIM"
echo "[fix2b] 命题D修复：psi_pooled_var=$PP_VAR psi_pooled_cov=$PP_COV token_rank=$TKR"
echo "[fix2b] save=$SAVE  logdir=$LOGDIR"
echo "[fix2b] 期望：token_ipr 从 ~2.0 钉死降至 <1.5，readout_cos < 0.95（见 evaluation/health.py）"

cd "$REPO"
"$PY" -m training.train \
  --resume "$RESUME_CKPT" \
  --data real --data-config "$DATA_CONFIG" \
  --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --optim "$OPTIM" \
  --token-rank-weight "$TKR" \
  --psi-pooled-var-weight "$PP_VAR" --psi-pooled-cov-weight "$PP_COV" \
  --steps "$STEPS" --save "$SAVE" --save-every "$SAVE_EVERY" \
  --logdir "$LOGDIR" > "$LOGDIR/run.log" 2>&1

echo "[fix2b] 完成。日志：$LOGDIR/run.log  TensorBoard：tensorboard --logdir $LOGDIR"
echo "[fix2b] 健康断言汇总："
"$PY" "$REPO/dev/summarize_health.py" "$LOGDIR/run.log" || true
