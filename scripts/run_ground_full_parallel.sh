#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

NUM_SHARDS="${NUM_SHARDS:-128}"
MAX_PARALLEL="${MAX_PARALLEL:-32}"
RAW_ROOT="${RAW_ROOT:-/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22_target_grounded_v2}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
LOG_ROOT="$OUTPUT_ROOT/_conversion/logs"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$LOG_ROOT"
/root/miniconda3/envs/mogo/bin/python -m motionmillion272_to_kimodo273.ground_prepare \
  --raw-root "$RAW_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --num-shards "$NUM_SHARDS"

export NUM_SHARDS RAW_ROOT OUTPUT_ROOT KIMODO_ROOT LOG_ROOT
seq 0 $((NUM_SHARDS - 1)) | xargs -P "$MAX_PARALLEL" -I '{}' bash -c '
  shard=$(printf "%05d" "$1")
  total=$(printf "%05d" "$NUM_SHARDS")
  raw_manifest="$RAW_ROOT/_conversion/shards/shard_${shard}-of-${total}/manifest.jsonl"
  log="$LOG_ROOT/shard_${shard}-of-${total}.log"
  /root/miniconda3/envs/mogo/bin/python -m motionmillion272_to_kimodo273.ground_shard \
    --raw-root "$RAW_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --raw-manifest "$raw_manifest" \
    --shard-id "$1" \
    --num-shards "$NUM_SHARDS" \
    --kimodo-root "$KIMODO_ROOT" \
    --fps 30 \
    --device cpu \
    --resume >"$log" 2>&1
' _ '{}'

/root/miniconda3/envs/mogo/bin/python -m motionmillion272_to_kimodo273.ground_aggregate \
  --raw-root "$RAW_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --num-shards "$NUM_SHARDS"
