#!/usr/bin/env bash
# dev/launch_train.sh —— CPU 冒烟启动器（dev/ 通用化，见 AGENTS.md「dev/ 目录通用化约束」）。
#
# 用途：本地 / CPU 冒烟验证——loss 下降、无 NaN、反塌缩统计（M̄ / spectral / escape 等）正常回传。
# 不是生产训练入口；真实数据 / 多卡 / 大规模走 scripts/train_on_AutoDL.py。
#
# 参数集中原则：
#   lr / batch_size / steps / optim / grad_accum / seed / save_dtype 等「训练编排默认值」
#   全部由 model/config.py 集中定义（单一事实源；training/train_config.py 为兼容 re-export），本脚本默认不重复传，
#   只覆盖 CPU 冒烟必需项（tiny / synthetic / char / transformer / compile 关）。
#   要覆盖集中默认，用下面的环境变量（非空才拼入命令）。
#
# 可覆盖（环境变量，不设 = 集中默认）：
#   RUN_NAME     日志子目录名（默认 cpu_smoke）
#   PRESET       tiny|small|base|0.3b|1b|3b|7b（默认 tiny，CPU 冒烟只用 tiny/small）
#   STEPS / BATCH / GRAD_ACCUM / LR / OPTIM / SEED
#   SAVE         非空 → 落盘 checkpoint（冒烟默认不落盘）
#   RU / PAIR / PP_VAR / PP_COV   非空 → 加对应 loss 权重 flag（A/B 对照用）
#   EXTRA_ARGS   额外透传给 training.train 的参数字符串
#
# 用法：
#   bash dev/launch_train.sh
#   PRESET=small STEPS=300 bash dev/launch_train.sh
#   PP_VAR=0.5 bash dev/launch_train.sh          # 命题 D 逃逸前移 A/B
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
# 可选反塌缩对照（非空才传，不传 = config 默认）
[[ -n "${RU:-}" ]]         && args+=(--readout-unif-weight "$RU")
[[ -n "${PAIR:-}" ]]       && args+=(--pair-readout-align-weight "$PAIR")
[[ -n "${PP_VAR:-}" ]]     && args+=(--psi-pooled-var-weight "$PP_VAR")
[[ -n "${PP_COV:-}" ]]     && args+=(--psi-pooled-cov-weight "$PP_COV")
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
