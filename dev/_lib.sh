#!/usr/bin/env bash
# 公共 shell 序言：REPO、jepa_resolve_python、jepa_export_env、jepa_require_file。
# 用法：source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
# REPO 可覆盖；Python 优先 $REPO/.venv/bin/python，否则回退 python3/python。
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
