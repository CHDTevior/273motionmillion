"""Summarize heartbeat progress for a running full conversion."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from .inventory import DEFAULT_OUTPUT_ROOT


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def monitor(output_root: Path, started_at: datetime | None) -> dict[str, object]:
    output_root = output_root.expanduser().resolve()
    inventory = _read_json(output_root / "_inventory" / "inventory_summary.json")
    total_files = int(inventory["files"])
    started_timestamp = started_at.timestamp() if started_at is not None else None
    shard_root = output_root / "_conversion" / "shards"
    processed = 0
    failed = 0
    completed_shards = 0
    active_shards = 0
    shard_progress: list[int] = []
    update_times: list[float] = []

    for path in sorted(shard_root.glob("shard_*-of-*")):
        summary_path = path / "summary.json"
        heartbeat_path = path / "heartbeat.json"
        summary_is_current = summary_path.is_file() and (
            started_timestamp is None or summary_path.stat().st_mtime >= started_timestamp
        )
        heartbeat_is_current = heartbeat_path.is_file() and (
            started_timestamp is None or heartbeat_path.stat().st_mtime >= started_timestamp
        )
        if summary_is_current:
            payload_path = summary_path
            is_complete = True
        elif heartbeat_is_current:
            payload_path = heartbeat_path
            is_complete = False
        else:
            continue
        modified = payload_path.stat().st_mtime
        try:
            payload = _read_json(payload_path)
        except (json.JSONDecodeError, OSError):
            continue
        current = int(
            payload.get(
                "files_requested" if is_complete else "processed",
                0,
            )
        )
        current_failed = int(
            payload.get("files_failed" if is_complete else "failed", 0)
        )
        processed += current
        failed += current_failed
        shard_progress.append(current)
        update_times.append(modified)
        if is_complete:
            completed_shards += 1
        else:
            active_shards += 1

    now = time.time()
    if started_timestamp is None:
        started_timestamp = min(update_times, default=now)
    wall_seconds = max(now - started_timestamp, 1.0)
    rate = processed / wall_seconds
    remaining = max(total_files - processed, 0)
    eta_seconds = remaining / rate if rate > 0 else None
    return {
        "schema": "motionmillion272_to_kimodo273_monitor_v1",
        "output_root": str(output_root),
        "total_files": total_files,
        "processed_files": processed,
        "successful_files_so_far": processed - failed,
        "failed_files_so_far": failed,
        "progress_fraction": processed / max(total_files, 1),
        "completed_shards": completed_shards,
        "active_shards_with_heartbeat": active_shards,
        "shard_progress_min": min(shard_progress, default=0),
        "shard_progress_max": max(shard_progress, default=0),
        "wall_seconds": wall_seconds,
        "files_per_second": rate,
        "eta_seconds": eta_seconds,
        "last_update_age_seconds": now - max(update_times, default=now),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--started-at",
        type=datetime.fromisoformat,
        help="ISO-8601 run start time; filters stale heartbeat files after a restart",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(monitor(args.output_root, args.started_at), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
