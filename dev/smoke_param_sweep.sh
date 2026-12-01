#!/usr/bin/env bash
# L1 参数矩阵扫描：在「健康基线」之上单点切换反塌缩开关，用 --assert-health 门控对比，
# 回答「哪个训练参数 / 哪种规模（B_eff）能避免哪类塌缩」。
#
# 背景（见 evaluation/health.py 的 5 类塌缩指标 + math.md 命题）：
#   * readout_cos_img → 1   读出全塌缩（mean-pool 1/L 稀释，命题 A；归一化前 pooled 方差逃逸，命题 D）
#   * align_std → 0        CLS / 对齐投影塌缩（align_gauss / uniformity / anchor 防线）
#   * token_ipr → 1        共模秩-1 吸引子（命题 C；token_rank 正则 + 足够 B_eff，命题 D/Fix2b）
#   * pooled_std / z_std → 0  读出 / 维度塌缩
#
# 矩阵（每个 config 都在 base 上叠加 EXTRA；base = small 合成数据 + 健康门控）：
#   baseline        命题 A+D 全开（attn-pool + pooled-var/cov + token_rank）  → 期望 PASS（健康基线）
#   fixD_off        关命题 D（pooled-var/cov=0, token_rank=0）                → 期望 readout / token_ipr FAIL
#   mean_pool       关命题 A（readout-pool=mean）                             → 期望 readout FAIL
#   no_align_gauss  关 align_gauss                                            → 期望 align_std 退化
#   no_uniformity   关 uniformity                                              → 期望 align_std 退化
#   beff2           B_eff=2（batch 2, ga 1）                                   → IPR 噪声 regime（B=2 IPR 钉死 ~1）
#   beff32          B_eff=32（batch 8, ga 4）                                  → 稳定统计 regime
#   negative        全关反塌缩                                                  → 期望多项 FAIL（门控自校验）
#
# 用法：
#   bash dev/smoke_param_sweep.sh                          # 全矩阵（GPU ~快；CPU 约需 1h+）
#   CONFIGS=baseline,fixD_off STEPS=200 bash dev/smoke_param_sweep.sh   # 只跑子集 / 缩短
#   PRESET=base STEPS=800 DS_SIZE=1024 bash dev/smoke_param_sweep.sh    # 升档验证规模外推
#   OUT_DIR=/tmp/sweep bash dev/smoke_param_sweep.sh
#
# 产物：$OUT_DIR/logs/<name>.log（每配置完整日志）、$OUT_DIR/summary.md + summary.csv（对比表）。
# 最终 exit：baseline 通过则 0（健康基线守住）；baseline 塌缩则 1（回归信号）。
set -u

# ---- 路径解析 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$REPO/.venv/bin/python"
if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3 || command -v python || true)"
  [[ -z "$PY" ]] && { echo "[sweep] 找不到 python（.venv 不存在且系统无 python3）"; exit 2; }
  echo "[sweep] 警告：仓库 .venv 不存在，回退到系统 $PY"
fi

# ---- 可覆盖参数 ----
PRESET="${PRESET:-small}"
SEED="${SEED:-42}"
BACKBONE="${BACKBONE:-hybrid}"
OPTIM="${OPTIM:-adamw}"            # CPU 友好；GPU 可设 adamw8bit / adafactor
DS_SIZE="${DS_SIZE:-256}"
HEALTH_SAMPLES="${HEALTH_SAMPLES:-8}"
if "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  DEFAULT_STEPS=600; DEVICE_TAG="cuda"
else
  DEFAULT_STEPS=250; DEVICE_TAG="cpu"   # small 档 CPU ~2s/步 → 单配置 ~8 分钟
fi
STEPS="${STEPS:-$DEFAULT_STEPS}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO/.trae/smoke_sweep/run_${TS}}"
mkdir -p "$OUT_DIR"/{logs,ckpt,tb}
SUMMARY_MD="$OUT_DIR/summary.md"
SUMMARY_CSV="$OUT_DIR/summary.csv"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# ---- 矩阵定义：ALL_CONFIGS 顺序即汇总表顺序；config_extra 给出每个配置叠加的参数 ----
ALL_CONFIGS=(baseline fixD_off mean_pool no_align_gauss no_uniformity beff2 beff32 negative)
BASELINE_EXTRA=(--readout-pool attn --psi-pooled-var-weight 0.5 --psi-pooled-cov-weight 0.1 --token-rank-weight 0.05)

config_extra() {
  case "$1" in
    baseline)        EXTRA=("${BASELINE_EXTRA[@]}") ;;
    fixD_off)        EXTRA=(--readout-pool attn --psi-pooled-var-weight 0 --psi-pooled-cov-weight 0 --token-rank-weight 0) ;;
    mean_pool)       EXTRA=(--readout-pool mean --psi-pooled-var-weight 0.5 --psi-pooled-cov-weight 0.1 --token-rank-weight 0.05) ;;
    no_align_gauss)  EXTRA=("${BASELINE_EXTRA[@]}" --align-gauss-weight 0) ;;
    no_uniformity)   EXTRA=("${BASELINE_EXTRA[@]}" --uniformity-weight 0) ;;
    beff2)           EXTRA=("${BASELINE_EXTRA[@]}" --batch-size 2 --grad-accum 1) ;;
    beff32)          EXTRA=("${BASELINE_EXTRA[@]}" --batch-size 8 --grad-accum 4) ;;
    negative)        EXTRA=(--readout-pool mean --align-var-weight 0 --align-gauss-weight 0
                            --uniformity-weight 0 --psi-h-var-weight 0 --psi 0
                            --anchor-frozen 0 --gram-anchor-weight 0 --token-rank-weight 0
                            --psi-pooled-var-weight 0 --psi-pooled-cov-weight 0) ;;
    *) echo "[sweep] 未知配置：$1" >&2; return 1 ;;
  esac
}

# ---- 选要跑的配置 ----
if [[ -n "${CONFIGS:-}" ]]; then
  IFS=',' read -r -a RUN_CONFIGS <<< "$CONFIGS"
  for c in "${RUN_CONFIGS[@]}"; do
    ok=0
    for a in "${ALL_CONFIGS[@]}"; do [[ "$c" == "$a" ]] && ok=1; done
    [[ "$ok" == 1 ]] || { echo "[sweep] CONFIGS 含未知项：$c（可选：${ALL_CONFIGS[*]}）"; exit 2; }
  done
else
  RUN_CONFIGS=("${ALL_CONFIGS[@]}")
fi

echo "[sweep] repo=$REPO"
echo "[sweep] python=$PY device=$DEVICE_TAG preset=$PRESET steps=$STEPS ds_size=$DS_SIZE"
echo "[sweep] 配置（${#RUN_CONFIGS[@]}）：${RUN_CONFIGS[*]}"
echo "[sweep] out=$OUT_DIR"

# ---- 逐个配置跑（不 set -e：单个 FAIL 不能中断整个矩阵）----
declare -A RC_MAP
for name in "${RUN_CONFIGS[@]}"; do
  config_extra "$name" || { RC_MAP[$name]=2; continue; }
  LOG="$OUT_DIR/logs/${name}.log"
  CKPT="$OUT_DIR/ckpt/${name}.pt"
  ARGS=(
    --preset "$PRESET" --steps "$STEPS" --batch-size 8 --grad-accum 1
    --backbone "$BACKBONE" --optim "$OPTIM" --tokenizer char --data synthetic
    --dataset-size "$DS_SIZE" --seed "$SEED" --eval-samples 8
    --assert-health --health-samples "$HEALTH_SAMPLES"
    --save "$CKPT" --logdir "$OUT_DIR/tb/${name}"
    "${EXTRA[@]}"
  )
  echo "------------------------------------------------------------"
  echo "[sweep] ▶ $name  extra=${EXTRA[*]}"
  echo "[sweep]   log=$LOG"
  "$PY" -m training.train "${ARGS[@]}" > "$LOG" 2>&1
  rc=$?
  RC_MAP[$name]=$rc
  if [[ "$rc" -eq 0 ]]; then
    echo "[sweep]   ✓ $name PASS（健康门控通过）"
  else
    echo "[sweep]   ✗ $name FAIL/exit=$rc（见 $LOG；断言块：）"
    grep -A14 "断言" "$LOG" 2>/dev/null | tail -15 || true
  fi
done

# ---- 汇总对比表 ----
echo "============================================================"
echo "[sweep] 生成对比表 → $SUMMARY_MD / $SUMMARY_CSV"
LOG_ARGS=()
for name in "${RUN_CONFIGS[@]}"; do LOG_ARGS+=("$OUT_DIR/logs/${name}.log"); done
LABELS="$(IFS=,; echo "${RUN_CONFIGS[*]}")"
"$PY" "$REPO/dev/summarize_health.py" --format markdown --labels "$LABELS" \
  --output "$SUMMARY_MD" "${LOG_ARGS[@]}" || true
"$PY" "$REPO/dev/summarize_health.py" --format csv --labels "$LABELS" \
  --output "$SUMMARY_CSV" "${LOG_ARGS[@]}" || true
cat "$SUMMARY_MD"

# ---- 门控自校验 + 最终 exit ----
base_rc="${RC_MAP[baseline]:-}"
neg_rc="${RC_MAP[negative]:-}"
echo "============================================================"
echo "[sweep] 自校验：baseline exit=${base_rc:-缺失}（期望 0），negative exit=${neg_rc:-缺失}（期望 ≠0）"
if [[ "$base_rc" == "0" ]]; then
  echo "[sweep] 健康基线守住，矩阵结果可信。"
  [[ "$neg_rc" == "0" && -n "$neg_rc" ]] && \
    echo "[sweep] 警告：negative 未触发塌缩（exit 0）——步数可能不足或数据未进入塌缩 regime。"
  exit 0
else
  echo "[sweep] 健康基线塌缩（baseline exit=${base_rc}）！这是回归信号：检查命题 D 修复是否被破坏、或步数/规模是否变了。"
  exit 1
fi
