#!/usr/bin/env bash
# 執行測試：有 .venv 就用 .venv，沒有就自動改用 Docker。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

image=mirage215
usage() {
  echo '用法：./run.sh            跑全部案例' >&2
  echo '      ./run.sh 197448     跑一個案例' >&2
  echo '      ./run.sh verify     檢查 metadata 格式' >&2
  exit 2
}

[[ "${1:-}" == one ]] && shift    # 相容舊寫法：./run.sh one 197448
(( $# <= 1 )) || usage
target="${1:-all}"
[[ "$target" =~ ^(all|verify|[1-9][0-9]*(_[0-9]+)?)$ ]] || usage

# 沒有 .venv：在 Docker 裡重新執行這支腳本
if [[ -z "${MIRAGE_PYTHON:-}" && ! -x .venv/bin/python ]]; then
  docker info >/dev/null 2>&1 || { echo '找不到 .venv，也連不上 Docker。請先啟動 Docker。' >&2; exit 2; }
  docker image inspect "$image" >/dev/null 2>&1 ||
    docker build --platform linux/amd64 -t "$image" - < Dockerfile
  exec docker run --rm --init --platform linux/amd64 -e MIRAGE_PYTHON=python \
    -v "$PWD":/workspace:ro -w /workspace "$image" ./run.sh "$target"
fi

python="${MIRAGE_PYTHON:-.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
pytest=("$python" -m pytest -q -p no:cacheprovider --import-mode=importlib)

case "$target" in
  all) exec timeout --kill-after=10s 1200s "${pytest[@]}" bugs/ ;;
  verify) exec "$python" tools/validate_metadata.py ;;
esac

# 拆分過的 issue：205682 會跑全部，205682_1 只跑一個
cases=()
while IFS= read -r file; do cases+=("$file"); done < <(
  find bugs -type f \( -path "*/torch_${target}/test_bug.py" -o -path "*/torch_${target}_*/test_bug.py" \) | sort
)
(( ${#cases[@]} > 0 )) || { echo "找不到案例 $target" >&2; exit 2; }
exec timeout --kill-after=10s 240s "${pytest[@]}" "${cases[@]}"
