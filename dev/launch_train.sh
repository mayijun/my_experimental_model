#!/usr/bin/env bash
# CPU 冒烟启动器，不是生产入口；生产/真实数据走 scripts/train_on_AutoDL.py。
# 训练默认值集中在 model/config.py，这里只覆盖 tiny/synthetic/char/transformer/compile=0。
# 可覆盖：RUN_NAME、PRESET、STEPS、BATCH、GRAD_ACCUM、LR、OPTIM、SEED、SAVE、EXTRA_ARGS。
# 用法：bash dev/launch_train.sh
#       PRESET=small STEPS=300 bash dev/launch_train.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
jepa_resolve_python "launch_train"
jepa_export_env

RUN_NAME="${RUN_NAME:-cpu_smoke}"
LOGDIR="${LOGDIR:-runs/smoke/$RUN_NAME}"
mkdir -p "$LOGDIR"
export PYTHONUNBUFFERED=1
# CPU 冒烟必需项；其余编排参数走 model/config.py 集中默认
args=(
  --preset "${PRESET:-tiny}"
  --data synthetic
  --tokenizer char
  --backbone transformer
  --compile 0          # CPU 冒烟显式关 compile（config 默认已翻 True；train.py CPU 守卫也会关）
)
# 仅在用户显式设置时覆盖集中默认（不设 = model/config.py 默认，避免两源漂移）
[[ -n "${STEPS:-}" ]]      && args+=(--steps "$STEPS")
[[ -n "${BATCH:-}" ]]      && args+=(--batch-size "$BATCH")
[[ -n "${GRAD_ACCUM:-}" ]] && args+=(--grad-accum "$GRAD_ACCUM")
[[ -n "${LR:-}" ]]         && args+=(--lr "$LR")
[[ -n "${OPTIM:-}" ]]      && args+=(--optim "$OPTIM")
[[ -n "${SEED:-}" ]]       && args+=(--seed "$SEED")
[[ -n "${SAVE:-}" ]]       && args+=(--save "$SAVE")
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($EXTRA_ARGS)
  args+=("${extra_arr[@]}")
fi
cd "$REPO"
echo "[launch_train] CPU 冒烟 preset=${PRESET:-tiny}  日志=$LOGDIR/run.log"
echo "[launch_train] cmd: $PY -m training.train ${args[*]}"
"$PY" -m training.train "${args[@]}" 2>&1 | tee "$LOGDIR/run.log"
echo "[launch_train] 完成。日志：$LOGDIR/run.log"
