#!/usr/bin/env bash
# Demo 3 live demo: start the risk API, send one synthetic patient and one invalid request, then stop.
# Usage: scripts/demo.sh [port]   (default 8000)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8000}"
PY="${PYTHON:-.venv/bin/python}"
THYROID_MODEL_DIR=data/processed/results/model "$PY" -m uvicorn service.app:app --host 127.0.0.1 --port "$PORT" \
  --log-level warning &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for _ in $(seq 1 40); do curl -sf "127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.5; done

echo "== Synthetic patient: TSH 6.8 on 75 mcg, previous TSH 3.1 ninety days ago, age 64, female"
curl -s -X POST "127.0.0.1:$PORT/predict" -H 'content-type: application/json' \
  -d '{"tsh": 6.8, "prev_tsh": 3.1, "days_since_prev_tsh": 90, "current_dose_mcg": 75, "age": 64, "female": true}' |
  "$PY" -c '
import json, sys
r = json.load(sys.stdin)
print("Risk next TSH out of range: %.0f%%   guideline flag: %s" % (100 * r["risk"], "yes" if r["guideline_flag"] else "no"))
for c in r["top_contributions"]:
    print("  %s %-40s %+.2f" % ("↑" if c["shap_log_odds"] > 0 else "↓", c["label"], c["shap_log_odds"]))'

echo; echo "== Invalid input (negative TSH)"
curl -s -o /dev/null -w "HTTP %{http_code}\n" -X POST "127.0.0.1:$PORT/predict" -H 'content-type: application/json' \
  -d '{"tsh": -1, "current_dose_mcg": 75, "age": 64, "female": true}'
