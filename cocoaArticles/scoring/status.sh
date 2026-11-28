#!/bin/bash
# Progress + ETA dashboard for cocoa-only re-run on llama3.3:70b (1 worker over 4344 articles).
# Usage:  bash cocoaArticles/scoring/status.sh
set -euo pipefail
ROOT="/home/cernej/git/jirka/ArticleAnalyzer/cocoaArticles/scoring"
WORKER_DIR="$ROOT/w0"
LOG_FILE="$ROOT/logs/worker_70b.out"
INPUT_FILE="/home/cernej/git/jirka/ArticleAnalyzer/cocoaArticles/articles.jsonl"
STATE_FILE="$ROOT/.start_epoch"
SCORES="$WORKER_DIR/article_cocoa_direction_value_horizon_scores.jsonl"

if [[ ! -f "$STATE_FILE" ]]; then
  echo "$(stat -c %Y "$LOG_FILE" 2>/dev/null || date +%s)" > "$STATE_FILE"
fi
START_EPOCH=$(<"$STATE_FILE")
NOW=$(date +%s)
ELAPSED=$((NOW - START_EPOCH))

input=$(wc -l < "$INPUT_FILE" 2>/dev/null || echo 0)
scored=$(wc -l < "$SCORES" 2>/dev/null || echo 0)
pct=0
[[ "$input" -gt 0 ]] && pct=$(( scored * 100 / input ))

printf "=== Cocoa-only re-run on llama3.3:70b (1 worker, %d articles) at %s ===\n" \
  "$input" "$(date '+%Y-%m-%d %H:%M:%S')"
printf "Elapsed wall: %dh %02dm\n\n" $((ELAPSED/3600)) $(((ELAPSED%3600)/60))

if curl -s -m 3 http://127.0.0.1:11435/api/version >/dev/null; then
  ver=$(curl -s -m 3 http://127.0.0.1:11435/api/version | python3 -c "import json,sys;print(json.load(sys.stdin)['version'])")
  ps_info=$(curl -s -m 3 http://127.0.0.1:11435/api/ps | python3 -c "
import json,sys
d=json.load(sys.stdin)
if not d['models']:
    print('  no model loaded')
else:
    for m in d['models']:
        print(f\"  {m['name']}  vram={m['size_vram']//1024//1024}MB  ctx={m.get('context_length',0)}\")")
  printf "Ollama serve (11435, v%s): OK\n%s\n\n" "$ver" "$ps_info"
else
  printf "!! Ollama serve (11435) DOWN\n\n"
fi

# worker PID z pid souboru
pidf="$ROOT/w0.pid"
pid=$(cat "$pidf" 2>/dev/null || echo "?")
state="unknown"
# ten pid je bash wrapper. zajimava je ale python proces
pypid=$(pgrep -af "run_all_articles_cocoa_direction_value_horizon.py" | awk '$2 ~ /python/ {print $1; exit}' || true)
if [[ -n "$pypid" ]] && kill -0 "$pypid" 2>/dev/null; then
  state="alive(py=$pypid)"
else
  state="dead"
fi

printf "%-8s %-10s %10s / %-10s  %5s%%\n" "PID" "state" "scored" "input" "pct"
printf "%-8s %-10s %10s / %-10s  %4d%%\n" "$pid" "$state" "$scored" "$input" "$pct"

printf "\nTOTAL: %d / %d articles (%d%%)\n" "$scored" "$input" "$pct"

if [[ "$ELAPSED" -gt 60 && "$scored" -gt 0 ]]; then
  rate=$(python3 -c "print(f'{$scored / $ELAPSED:.3f}')")
  remaining=$(( input - scored ))
  eta_sec=$(python3 -c "r=$rate; print(int($remaining / r) if r>0 else 0)")
  printf "Throughput: %s articles/sec (%s /min)\n" "$rate" "$(python3 -c "print(f'{$rate*60:.1f}')")"
  printf "ETA remaining: %dh %02dm  (finish around %s)\n" \
    $((eta_sec/3600)) $(((eta_sec%3600)/60)) \
    "$(date -d @$((NOW + eta_sec)) '+%Y-%m-%d %H:%M')"
else
  printf "Throughput / ETA: warming up, run again in a few minutes.\n"
fi

printf "\n--- last progress lines ---\n"
grep -E 'processed_new=|progress |parse_failures=' "$LOG_FILE" 2>/dev/null | tail -5 || echo "no progress yet"
