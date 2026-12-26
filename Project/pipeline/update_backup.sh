#!/usr/bin/env bash
# The offline copy on a second computer: build the new version, let it play the whole demo WITHOUT network,
# and only then replace the running copy. If anything fails, the old copy keeps running.
#   bash pipeline/update_backup.sh            page: http://localhost:8501
set -euo pipefail
cd "$(dirname "$0")/.."
LIMITS="--memory 2g --memory-swap 2g --oom-score-adj 1000"      # other programs on this computer come first
PORT="${BACKUP_PORT:-8501}"; NAME="${BACKUP_NAME:-mountaincar}"; TEST="$NAME-test"
healthy() { for _ in $(seq 60); do docker exec "$1" python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')" 2>/dev/null && return; sleep 1; done; return 1; }

echo "1. build"
docker build -f pipeline/Dockerfile -t mountaincar-pipeline:next .
docker build -f pipeline/Dockerfile.backup --build-arg BASE=mountaincar-pipeline:next -t mountaincar-backup:next pipeline

echo "2. the whole demo, without network"
trap 'docker rm -f "$TEST" >/dev/null 2>&1 || true' EXIT
docker rm -f "$TEST" >/dev/null 2>&1 || true
docker run -d --name "$TEST" --network none $LIMITS mountaincar-backup:next >/dev/null
healthy "$TEST"
docker exec "$TEST" python rl_pipeline.py reset
docker exec "$TEST" python rl_pipeline.py monitor --world original
story=$(docker exec "$TEST" python rl_pipeline.py loop --world varied); echo "$story"
grep -q "ALARM" <<<"$story" && grep -q "NEW CHAMPION" <<<"$story"

echo "3. replace the running copy"
docker rm -f "$NAME-previous" >/dev/null 2>&1 || true
if docker container inspect "$NAME" >/dev/null 2>&1; then docker stop "$NAME" >/dev/null; docker rename "$NAME" "$NAME-previous"; fi
if docker run -d --name "$NAME" -p "127.0.0.1:$PORT:8501" $LIMITS mountaincar-backup:next >/dev/null && healthy "$NAME"; then
  echo "the new version runs on http://localhost:$PORT (if there was an old one, it is kept, stopped: $NAME-previous)"
else
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  if docker container inspect "$NAME-previous" >/dev/null 2>&1; then docker rename "$NAME-previous" "$NAME"; docker start "$NAME" >/dev/null; fi
  echo "the new version does not start: the old copy runs again"; exit 1
fi
