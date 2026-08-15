#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RAW_SESSION="${RAW_SESSION:-motionmillion272_to_kimodo273_full_v2_20260815}"
RAW_ROOT="${RAW_ROOT:-/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22}"
RAW_SUMMARY="$RAW_ROOT/conversion_summary.json"
POLICY_AUDIT="${POLICY_AUDIT:-/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_ground_policy_audit_stratified16/ground_policy_audit.json}"
NUM_SHARDS="${NUM_SHARDS:-128}"
MAX_PARALLEL="${MAX_PARALLEL:-32}"

while [[ ! -f "$RAW_SUMMARY" ]]; do
  if ! tmux has-session -t "$RAW_SESSION" 2>/dev/null; then
    echo "Raw session exited without aggregate summary: $RAW_SESSION" >&2
    exit 1
  fi
  sleep 60
done

export RAW_SUMMARY POLICY_AUDIT
/root/miniconda3/envs/mogo/bin/python - <<'PY'
import json
import os
from pathlib import Path

raw = json.loads(Path(os.environ["RAW_SUMMARY"]).read_text(encoding="utf-8"))
if int(raw["files_failed"]) != 0:
    raise SystemExit(f"Raw aggregate has unresolved failures: {raw['files_failed']}")
if int(raw["files_requested"]) != (
    int(raw["files_successful"])
    + int(raw["files_source_rejected"])
    + int(raw["files_failed"])
):
    raise SystemExit("Raw requested/success/rejection/failure counts do not reconcile")

audit = json.loads(Path(os.environ["POLICY_AUDIT"]).read_text(encoding="utf-8"))
if int(audit["files_requested"]) != 1066 or int(audit["files_successful"]) != 1066:
    raise SystemExit("Expanded grounding-policy audit does not have 1066 successes")
if int(audit["files_failed_source"]) != 0:
    raise SystemExit("Expanded grounding-policy audit contains source failures")
target = audit["policy_aggregate"]["target_global_min_zero"]
if float(target["target_joint_values_lt_minus_1cm_sum"]) != 0.0:
    raise SystemExit("Expanded audit found target joints below -1 cm")
print("Raw aggregate and expanded grounding-policy audit gates passed")
PY

PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python -m pytest -q
NUM_SHARDS="$NUM_SHARDS" MAX_PARALLEL="$MAX_PARALLEL" \
  RAW_ROOT="$RAW_ROOT" bash scripts/run_ground_full_parallel.sh
