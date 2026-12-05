#!/usr/bin/env bash
# Export run evidence from the running stack into ./evidence (committed), as the brief allows.
# Usage: scripts/export_evidence.sh   (stack must be up: docker compose up -d)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=evidence; mkdir -p "$OUT/models"
for f in model_manifest.json agent_events.jsonl predictions.jsonl agent_receipts.jsonl; do
  docker compose cp "app:/evidence/$f" "$OUT/$f" 2>/dev/null && echo "exported $f" || echo "skip $f (not created yet)"
done
docker compose cp app:/evidence/models/. "$OUT/models/" && echo "exported models/ (registry + artifacts)"
curl -fsS -X POST localhost:5000/api/2.0/mlflow/runs/search -H 'Content-Type: application/json' \
  -d '{"experiment_ids":["1"],"order_by":["attributes.start_time ASC"]}' | python3 -m json.tool > "$OUT/mlflow_runs.json"
echo "exported mlflow_runs.json"
if grep -rlE 'hooks\.slack\.com/services/T|Bearer [A-Za-z0-9]' "$OUT"; then echo "SECRET FOUND - not safe to commit" >&2; exit 1; fi
