#!/usr/bin/env bash
# Step load: 5 -> 10 -> 25 -> 50 -> 100 simultaneous chats, a few minutes each, with CPU/RAM of the test bot.
# Results: loadtest/results/<time>/step_<N>_stats.csv (Locust) + docker_stats.txt + summary.txt
#
#   bash loadtest/run_steps.sh                       # defaults
#   STEPS="5 10 25" STEP_SECONDS=120 bash loadtest/run_steps.sh
#
# Stops by itself when a step has > MAX_FAIL_PCT % errors or p95 above MAX_P95_MS: no point loading further.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=${HOST:-http://127.0.0.1:8100}
STEPS=${STEPS:-"5 10 25 50 100"}
STEP_SECONDS=${STEP_SECONDS:-180}
MAX_FAIL_PCT=${MAX_FAIL_PCT:-5}
MAX_P95_MS=${MAX_P95_MS:-60000}
SPAWN_RATE=${SPAWN_RATE:-10}               # new chats per second while a step ramps up; = users -> all at once
CONTAINER=${CONTAINER:-botload-bot-1}       # "" = do not collect docker stats
COMPOSE="docker compose -p botload -f loadtest/docker-compose.loadtest.yml"
OUT_REL=results/$(date +%Y%m%d_%H%M)
OUT=loadtest/$OUT_REL
mkdir -p "$OUT" && chmod a+rwx "$OUT"   # Locust in Docker runs as another user

curl -sf "$HOST/health" >/dev/null || { echo "bot is not answering on $HOST/health"; exit 1; }
curl -sf -X POST 127.0.0.1:9100/stats/reset >/dev/null 2>&1 || true

run_locust() {  # users seconds csv_prefix
  if command -v locust >/dev/null 2>&1 && [ -z "${USE_DOCKER_LOCUST:-}" ]; then
    locust -f loadtest/locustfile.py --host "$HOST" --headless -u "$1" -r "$SPAWN_RATE" -t "${2}s" \
      --csv "$OUT/$3" --only-summary --stop-timeout 120 >"$OUT/$3.log" 2>&1 || true
  else  # locust from its Docker image, nothing to install on the server
    $COMPOSE run --rm -e LT_THINK_MIN -e LT_THINK_MAX locust -f /mnt/loadtest/locustfile.py --host "$HOST" \
      --headless -u "$1" -r "$SPAWN_RATE" -t "${2}s" --csv "/results/${OUT_REL#results/}/$3" --only-summary \
      --stop-timeout 120 >"$OUT/$3.log" 2>&1 || true
  fi
}

stats_pid=""
if [ -n "$CONTAINER" ] && docker inspect "$CONTAINER" >/dev/null 2>&1; then
  ( while true; do
      echo "$(date +%T) $(docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' "$CONTAINER")"
      sleep 5
    done ) >"$OUT/docker_stats.txt" &
  stats_pid=$!
fi
trap '[ -n "$stats_pid" ] && kill $stats_pid 2>/dev/null || true' EXIT

printf "%-6s %-11s %8s %6s %8s %8s %8s\n" users request count fail% p50_ms p95_ms max_ms | tee "$OUT/summary.txt"
for u in $STEPS; do
  echo "$(date +%T) step $u" >>"$OUT/docker_stats.txt" 2>/dev/null || true
  run_locust "$u" "$STEP_SECONDS" "step_$u"
  csv="$OUT/step_${u}_stats.csv"
  [ -s "$csv" ] || { echo "step $u: no results, see $OUT/step_$u.log"; break; }
  # Locust columns: 2 name, 3 requests, 4 failures, 8 max, 12 = 50%, 17 = 95%
  awk -F, -v u="$u" 'NR>1 && $2 !~ /new chat|close chat|Aggregated/ {
      n=$2; gsub(/"/,"",n); sub(/^[0-9] /,"",n); if (n=="Aggregated") n="ALL";
      printf "%-6s %-11s %8d %6.1f %8s %8s %8d\n", u, n, $3, ($3 ? 100*$4/$3 : 0), $12, $17, $8 }' "$csv" \
    | tee -a "$OUT/summary.txt"
  read -r pct p95 < <(awk -F, '$2=="Aggregated"{printf "%.1f %s\n", ($3 ? 100*$4/$3 : 0), $17}' "$csv")
  if awk -v p="$pct" -v m="$MAX_FAIL_PCT" -v q="$p95" -v mq="$MAX_P95_MS" 'BEGIN{exit !(p>m || q>mq)}'; then
    echo "stop: errors ${pct}% or p95 ${p95} ms above the limit at $u users" | tee -a "$OUT/summary.txt"
    break
  fi
  sleep 20  # let the bot finish the previous step
done
curl -s 127.0.0.1:9100/stats >"$OUT/mock_llm_stats.json" 2>/dev/null || true
echo "results: $OUT"
