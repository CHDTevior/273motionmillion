#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MAX_PARALLEL="${MAX_PARALLEL:-8}"
FILES_PER_SHARD="${FILES_PER_SHARD:-100}"
NUM_SHARDS="${NUM_SHARDS:-128}"
SOURCE_ROOT="${SOURCE_ROOT:-/mnt/afs/MotionMillion/motion_272rpr}"
INVENTORY_ROOT="${INVENTORY_ROOT:-/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22/_inventory/shards}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_benchmark_p${MAX_PARALLEL}_${STAMP}}"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Benchmark output already exists: $OUTPUT_ROOT" >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT/logs"
export OUTPUT_ROOT NUM_SHARDS SOURCE_ROOT INVENTORY_ROOT KIMODO_ROOT FILES_PER_SHARD
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

start_seconds="$(date +%s)"
seq 0 $((MAX_PARALLEL - 1)) | xargs -P "$MAX_PARALLEL" -I '{}' bash -c '
  shard=$(printf "%05d" "$1")
  total=$(printf "%05d" "$NUM_SHARDS")
  inventory="$INVENTORY_ROOT/shard_${shard}-of-${total}.tsv"
  /root/miniconda3/envs/mogo/bin/python -m motionmillion272_to_kimodo273.convert_shard \
    --source-root "$SOURCE_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --inventory "$inventory" \
    --shard-id "$1" \
    --num-shards "$NUM_SHARDS" \
    --kimodo-root "$KIMODO_ROOT" \
    --fps 30 \
    --device cpu \
    --max-files "$FILES_PER_SHARD" \
    --heartbeat-every 25 \
    >"$OUTPUT_ROOT/logs/shard_${shard}.log" 2>&1
' _ '{}'
elapsed_seconds=$(( $(date +%s) - start_seconds ))

/root/miniconda3/envs/mogo/bin/python - "$OUTPUT_ROOT" "$elapsed_seconds" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
elapsed = int(sys.argv[2])
summaries = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((root / "_conversion" / "shards").glob("*/summary.json"))
]
files = sum(int(row["files_successful"]) for row in summaries)
frames = sum(int(row["frames"]) for row in summaries)
failed = sum(int(row["files_failed"]) for row in summaries)
result = {
    "output_root": str(root),
    "workers": len(summaries),
    "files_successful": files,
    "files_failed": failed,
    "frames": frames,
    "wall_seconds": elapsed,
    "files_per_second": files / max(elapsed, 1),
    "frames_per_second": frames / max(elapsed, 1),
}
(root / "benchmark_summary.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(result, indent=2, sort_keys=True))
if failed:
    raise SystemExit(1)
PY
