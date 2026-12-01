#!/usr/bin/env bash
# L1 健康冒烟：在「能触发塌缩的 regime」下训练，并用 --assert-health 门控拦截。
#
# 与 L0（tiny + 150 步 + 只看 loss）的区别：
#   * 步数足够长（GPU 默认 2500 / CPU 默认 800），让模型到达优化均衡，暴露长训练才显现的塌缩；
#   * batch 较小（默认 8），复现远程小 batch 下反塌缩统计噪声的 regime（B>1 才计算 readout_cos）；
#   * 数据集较小（默认 512），反复迭代进入过拟合 / 塌缩盆地；
#   * 结束时跑 --assert-health，任一塌缩指标越界则 exit 1（不只是「loss 下降就算过」）。
#
# 本脚本是 dev/ 反塌缩冒烟枢纽的「单点健康基线」。与同目录其它脚本的关系：
#   * dev/smoke_param_sweep.sh —— 在本脚本的健康基线上展开参数矩阵（命题 A/D 各开关 +
#     batch/grad_accum scale），回答「哪个参数在什么规模下能避免哪类塌缩」；
#   * dev/launch_fix2b.sh     —— 中大规模真实数据（AutoDL / 3b）上的修复续训验证；
#   * dev/summarize_health.py  —— 把多个 run 的健康断言块汇总成对比表。
#
# 用法：
#   bash dev/smoke_L1.sh                       # 正向：反塌缩全开 + 命题D修复，期望 exit 0（健康基线）
#   FIXES=0 bash dev/smoke_L1.sh               # 关闭命题D修复（默认配置），readout 会塌缩 → 门控 FAIL
#   NEGATIVE=1 bash dev/smoke_L1.sh            # 负向：关闭全部反塌缩，期望 exit 1（门控应抓到塌缩）
#   PRESET=base STEPS=1500 bash dev/smoke_L1.sh   # 覆盖档位 / 步数
#   OUT_DIR=/tmp/mysmoke bash dev/smoke_L1.sh     # 覆盖产物目录
#
# 命题D修复权重（--psi-pooled-var/cov-weight、--token-rank-weight）取自远程已验证生效的
# dev/launch_fix2b.sh（0.5 / 0.1 / 0.05）。默认配置（FIXES=0）的 readout 会向 1 塌缩，
# 正是这些修复要解决的问题——因此正向冒烟强制开启它们，FIXES=0 可用来复现并确认门控抓到它。
#
# 产物（checkpoint / TensorBoard / 日志）默认写入仓库 .trae/smoke_L1/run_<ts>/，已被 .gitignore，
# 不会污染 git。所有传给 training.train 的参数都与 training/train.py 的 argparse 严格对齐。
set -u

# ---- 路径解析（候选回退：优先仓库内 .venv，否则系统 python）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$REPO/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3 || command -v python || true)"
  [[ -z "$PY" ]] && { echo "[smoke_L1] 找不到 python（.venv 不存在且系统无 python3）"; exit 2; }
  echo "[smoke_L1] 警告：仓库 .venv 不存在，回退到系统 $PY"
fi

# ---- 可覆盖参数 ----
PRESET="${PRESET:-small}"
BATCH="${BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
SEED="${SEED:-42}"
HEALTH_SAMPLES="${HEALTH_SAMPLES:-8}"
BACKBONE="${BACKBONE:-hybrid}"
OPTIM="${OPTIM:-adamw}"          # CPU 友好；有 GPU 可设 OPTIM=adamw8bit 或 adafactor
NEGATIVE="${NEGATIVE:-0}"
DS_SIZE="${DS_SIZE:-512}"
# 命题 D 修复（远程已验证生效，dev/launch_fix2b.sh）：防止读出 / 共模塌缩。
# 正向冒烟默认开启；FIXES=0 复现默认配置（readout 会塌缩，门控应 FAIL）。
FIXES="${FIXES:-1}"
PP_VAR="${PP_VAR:-0.5}"
PP_COV="${PP_COV:-0.1}"
TKR="${TKR:-0.05}"

# 步数：有 GPU 跑足 2500 步到达均衡；CPU 上 small 档 ~2s/步，800 步约 25 分钟。
if "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  DEFAULT_STEPS=2500
  DEVICE_TAG="cuda"
else
  DEFAULT_STEPS=800
  DEVICE_TAG="cpu"
fi
STEPS="${STEPS:-$DEFAULT_STEPS}"

# ---- 产物目录 ----
TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO/.trae/smoke_L1/run_${TS}}"
mkdir -p "$OUT_DIR"
CKPT="$OUT_DIR/ckpt.pt"
LOG="$OUT_DIR/smoke.log"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "[smoke_L1] repo=$REPO"
echo "[smoke_L1] python=$PY  device=$DEVICE_TAG  preset=$PRESET  steps=$STEPS  batch=$BATCH"
echo "[smoke_L1] mode=$([[ "$NEGATIVE" == "1" ]] && echo NEGATIVE || echo POSITIVE)"
echo "[smoke_L1] out=$OUT_DIR"
echo "[smoke_L1] log=$LOG"

# ---- 基础参数（全部存在于 training/train.py argparse）----
ARGS=(
  --preset "$PRESET"
  --steps "$STEPS"
  --batch-size "$BATCH"
  --grad-accum "$GRAD_ACCUM"
  --backbone "$BACKBONE"
  --optim "$OPTIM"
  --tokenizer char
  --data synthetic
  --dataset-size "$DS_SIZE"
  --seed "$SEED"
  --eval-samples 8
  --assert-health
  --health-samples "$HEALTH_SAMPLES"
  --save "$CKPT"
  --logdir "$OUT_DIR/tb"
)

# ---- 正向：开启命题 D 修复（已知健康基线）；NEGATIVE 会在后面覆盖为 0 ----
if [[ "$NEGATIVE" != "1" && "$FIXES" == "1" ]]; then
  ARGS+=(
    --psi-pooled-var-weight "$PP_VAR"
    --psi-pooled-cov-weight "$PP_COV"
    --token-rank-weight "$TKR"
  )
  echo "[smoke_L1] 命题D修复开启：psi_pooled_var=$PP_VAR psi_pooled_cov=$PP_COV token_rank=$TKR"
fi

# ---- 负向：关闭主要反塌缩项，应触发塌缩 → 门控 exit 1 ----
if [[ "$NEGATIVE" == "1" ]]; then
  ARGS+=(
    --align-var-weight 0
    --align-gauss-weight 0
    --uniformity-weight 0
    --psi-h-var-weight 0
    --psi 0
    --anchor-frozen 0
    --gram-anchor-weight 0
    --token-rank-weight 0
    --psi-pooled-var-weight 0
    --psi-pooled-cov-weight 0
  )
  echo "[smoke_L1] 负向模式：已关闭反塌缩，期望健康门控 FAIL（exit 1）"
fi

# ---- 运行 ----
echo "[smoke_L1] 启动训练（stdout/stderr 见 $LOG）..."
"$PY" -m training.train "${ARGS[@]}" > "$LOG" 2>&1
RC=$?

echo "------------------------------------------------------------"
if [[ "$NEGATIVE" == "1" ]]; then
  if [[ "$RC" -ne 0 ]]; then
    echo "[smoke_L1] L1 NEGATIVE PASS：门控成功抓到塌缩（exit $RC）"
  else
    echo "[smoke_L1] L1 NEGATIVE FAIL：关闭反塌缩后门控仍通过（exit 0），未观察到塌缩"
    echo "            可能原因：步数不足 / 合成数据太干净未触发塌缩 regime（见方案项 B：压力数据）"
    RC=1
  fi
else
  if [[ "$RC" -eq 0 ]]; then
    echo "[smoke_L1] L1 POSITIVE PASS：健康门控全部通过（exit 0）"
  else
    echo "[smoke_L1] L1 POSITIVE FAIL：检测到塌缩 / 退化（exit $RC）"
  fi
fi
echo "------------------------------------------------------------"
echo "[smoke_L1] 健康断言摘要："
grep -A12 "训练健康断言" "$LOG" | tail -13 || echo "  （日志中未找到断言块，请检查 $LOG）"
echo "[smoke_L1] 完整日志：$LOG"
echo "[smoke_L1] TensorBoard：tensorboard --logdir $OUT_DIR/tb"
exit "$RC"
