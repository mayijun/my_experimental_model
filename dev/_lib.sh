#!/usr/bin/env bash
# dev/_lib.sh — 被 dev/*.sh 启动脚本 source 复用的公共序言（不要直接执行）。
#
# 提供：
#   REPO                 仓库根目录（允许用环境变量 REPO 覆盖，默认 = 本文件所在目录的上一级）
#   jepa_resolve_python  解析 $PY：优先 $REPO/.venv/bin/python，否则回退系统 python3/python
#   jepa_export_env      导出所有启动脚本共用的环境变量（PYTHONPATH 前置 $REPO、TOKENIZERS_PARALLELISM）
#   jepa_require_file    通用文件存在性校验（需要自定义提示时仍可在脚本内联检查）
#
# 用法（在每个 dev/*.sh 顶部）：
#   source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
#   jepa_resolve_python "scratch"
#   ... 脚本自有参数 ...
#   jepa_export_env

_JEPA_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$_JEPA_LIB_DIR/.." && pwd)}"
export REPO

jepa_resolve_python() {
  # Usage: jepa_resolve_python <log_tag>   例如 jepa_resolve_python "scratch"
  local tag="$1"
  local venv_py="$REPO/.venv/bin/python"
  if [[ -x "$venv_py" ]]; then
    PY="$venv_py"
  else
    PY="$(command -v python3 || command -v python || true)"
    if [[ -z "$PY" ]]; then
      echo "[$tag] 找不到 python（.venv 不存在且系统无 python3）" >&2
      exit 2
    fi
    echo "[$tag] 警告：仓库 .venv 不存在，回退到系统 $PY" >&2
  fi
  export PY
}

jepa_export_env() {
  export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
  export TOKENIZERS_PARALLELISM=false
}

jepa_require_file() {
  # Usage: jepa_require_file <path> <label>
  local p="$1" label="${2:-$1}"
  if [[ ! -f "$p" ]]; then
    echo "[lib] $label 不存在：$p" >&2
    exit 2
  fi
}
