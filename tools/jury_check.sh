#!/usr/bin/env bash
# Проверка решения так, как его будет проверять жюри (ТЗ, «Технические требования»):
#   чистый клон последнего коммита + model.gguf → docker build → запуск в изолированной сети
#   с --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:size=512m
#   → загрузка ≤ 60 с, размер образа ≤ 10 ГБ → полный бенч на data/check.csv из соседнего контейнера.
#
#   bash tools/jury_check.sh <путь к model.gguf> [ветка или коммит, по умолчанию HEAD]
#
# Результат: BENCH_REPORT.md и bench_results.json в корне репозитория (от финальной модели), сводка в консоли.
set -euo pipefail

MODEL="${1:?укажите путь к model.gguf}"
REF="${2:-HEAD}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
IMAGE="ai-tutor:jury"
NET="evalnet-local"
trap 'docker rm -f tutor-jury >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

echo "== чистый клон ${REF}"
git clone -q "$ROOT" "$WORK/repo"
git -C "$WORK/repo" checkout -q "$REF"
COMMIT="$(git -C "$WORK/repo" rev-parse --short HEAD)"
cp "$MODEL" "$WORK/repo/models/model.gguf"
echo "   коммит ${COMMIT}, модель $(du -m "$MODEL" | cut -f1) МБ, sha256 $(sha256sum "$MODEL" | cut -c1-16)…"

echo "== docker build"
docker build -q -t "$IMAGE" "$WORK/repo" >/dev/null
SIZE_MB=$(( $(docker image inspect "$IMAGE" --format '{{.Size}}') / 1024 / 1024 ))
echo "   образ ${SIZE_MB} МБ (лимит 10240)"

echo "== запуск в изолированной сети с лимитами ТЗ"
docker network inspect "$NET" >/dev/null 2>&1 || docker network create --internal "$NET" >/dev/null
docker rm -f tutor-jury >/dev/null 2>&1 || true
START=$(date +%s.%N)
docker run -d --name tutor-jury --network "$NET" \
  --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g \
  --read-only --tmpfs /tmp:size=512m "$IMAGE" >/dev/null
for _ in $(seq 1 120); do
  if docker run --rm --network "$NET" --entrypoint curl "$IMAGE" -sf -m 2 http://tutor-jury:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
LOAD=$(awk -v a="$START" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
echo "   сервис ответил на /health через ${LOAD} с (лимит 60; с учётом запуска проверочного контейнера)"

echo "== полный бенч на data/check.csv (из соседнего контейнера, без интернета)"
# Под Git Bash (Windows) путь из mktemp вида /tmp/... Docker не видит: переводим в путь Windows.
host_path() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }
MSYS_NO_PATHCONV=1 docker run --rm --network "$NET" --cpuset-cpus=4-7 \
  -v "$(host_path "$ROOT"):/work" -v "$(host_path "$WORK/repo/models/model.gguf"):/checked/model.gguf:ro" \
  -e REPORT_MODEL=/checked/model.gguf \
  -w /work -e PYTHONUTF8=1 --entrypoint python3 "$IMAGE" \
  -m bench.run_bench --url http://tutor-jury:8000 --csv data/check.csv --examples 2
echo "== журнал сервиса: повторные генерации и шаблоны"
docker logs tutor-jury 2>&1 | grep -c '"novel": true' | sed 's/^/   ответов шаблоном (новая тема): /' || true
docker logs tutor-jury 2>&1 | grep -c '"fallback": true' | sed 's/^/   запасных ответов всего: /' || true
echo "Готово. BENCH_REPORT.md записан в ${ROOT}; коммит ${COMMIT}."
