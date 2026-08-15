"""Aggregate corrected target-grounded Kimodo273 shards."""

from __future__ import annotations

import argparse
import heapq
import json
import shutil
from array import array
from pathlib import Path

import numpy as np

from .aggregate import _write_stats
from .convert_core import DIM_KIMODO273
from .grounding import DEFAULT_GROUNDED_OUTPUT_ROOT, GROUND_POLICY
from .inventory import DEFAULT_OUTPUT_ROOT
from .splits import copy_filtered_splits


def _distribution(values: array) -> dict[str, float | int]:
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("Cannot summarize an empty metric")
    percentiles = np.percentile(data, [0.0, 50.0, 90.0, 95.0, 99.0, 99.9, 100.0])
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std()),
        "sum": float(data.sum()),
        "min": float(percentiles[0]),
        "p50": float(percentiles[1]),
        "p90": float(percentiles[2]),
        "p95": float(percentiles[3]),
        "p99": float(percentiles[4]),
        "p99_9": float(percentiles[5]),
        "max": float(percentiles[6]),
    }


def _record_top(
    heap: list[tuple[float, str]], value: float, relative_path: str, limit: int = 20
) -> None:
    item = (value, relative_path)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def aggregate_ground_pass(
    *,
    raw_root: Path,
    output_root: Path,
    num_shards: int,
) -> dict[str, object]:
    raw_root = raw_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    raw_summary = json.loads(
        (raw_root / "conversion_summary.json").read_text(encoding="utf-8")
    )
    shard_parent = output_root / "_conversion" / "shards"
    sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    channel_min = np.full(DIM_KIMODO273, np.inf, dtype=np.float64)
    channel_max = np.full(DIM_KIMODO273, -np.inf, dtype=np.float64)
    frames = 0
    train_frames = 0
    summaries: list[dict[str, object]] = []
    manifest_paths: list[Path] = []

    for shard_id in range(num_shards):
        shard_root = shard_parent / f"shard_{shard_id:05d}-of-{num_shards:05d}"
        summary_path = shard_root / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing grounded shard summary: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete" or int(summary["files_failed"]) != 0:
            raise RuntimeError(f"Grounded shard {shard_id} did not pass: {summary}")
        stats = np.load(shard_root / "stats_sums.npz")
        sums += stats["sums"]
        sums_sq += stats["sums_sq"]
        train_sums += stats["train_sums"]
        train_sums_sq += stats["train_sums_sq"]
        channel_min = np.minimum(channel_min, stats["channel_min"])
        channel_max = np.maximum(channel_max, stats["channel_max"])
        frames += int(stats["frames"])
        train_frames += int(stats["train_frames"])
        summaries.append(summary)
        manifest_paths.append(shard_root / "manifest.jsonl")

    files_requested = sum(int(row["files_requested"]) for row in summaries)
    files_successful = sum(int(row["files_successful"]) for row in summaries)
    if files_requested != files_successful:
        raise RuntimeError("Grounded requested/successful counts do not match")
    if files_successful != int(raw_summary["files_successful"]):
        raise RuntimeError(
            f"Grounded files {files_successful} != raw successful "
            f"{raw_summary['files_successful']}"
        )
    if frames != int(raw_summary["frames"]):
        raise RuntimeError(f"Grounded frames {frames} != raw frames {raw_summary['frames']}")

    manifest_path = output_root / "manifest.jsonl"
    all_physical_staging = output_root / "_conversion" / "all_physical.txt"
    manifest_rows = 0
    successful_ids: set[str] = set()
    successful_train_ids = 0
    manifest_frames = 0
    manifest_train_frames = 0
    manifest_short_clip_extensions = 0
    metric_names = [
        "delta_y_m",
        "output_abs_max",
        "smooth_root_abs_max",
        "local_position_abs_max",
        "velocity_abs_max_mps",
        "frames",
        "contact_values_changed",
    ]
    metric_values = {name: array("d") for name in metric_names}
    top_candidates = {
        name: []
        for name in [
            "abs_delta_y_m",
            "output_abs_max",
            "smooth_root_abs_max",
            "local_position_abs_max",
            "velocity_abs_max_mps",
        ]
    }
    with manifest_path.open("w", encoding="utf-8") as destination, all_physical_staging.open(
        "w", encoding="utf-8"
    ) as all_physical:
        for path in manifest_paths:
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    relative_path = str(row["relative_path"])
                    if not relative_path.endswith(".npy"):
                        raise RuntimeError(f"Ground manifest path is not .npy: {relative_path}")
                    motion_id = relative_path[:-4]
                    if motion_id in successful_ids:
                        raise RuntimeError(f"Duplicate grounded manifest ID: {motion_id}")
                    successful_ids.add(motion_id)
                    row_frames = int(row["frames"])
                    in_train = bool(row["in_t2m_60_300_train"])
                    successful_train_ids += int(in_train)
                    manifest_frames += row_frames
                    manifest_train_frames += row_frames * int(in_train)
                    manifest_short_clip_extensions += int(
                        bool(row.get("smooth_root_short_clip_extension"))
                    )
                    for name in metric_names:
                        metric_values[name].append(float(row[name]))
                    _record_top(
                        top_candidates["abs_delta_y_m"],
                        abs(float(row["delta_y_m"])),
                        relative_path,
                    )
                    for name in top_candidates:
                        if name == "abs_delta_y_m":
                            continue
                        _record_top(
                            top_candidates[name], float(row[name]), relative_path
                        )
                    destination.write(line)
                    all_physical.write(motion_id + "\n")
                    manifest_rows += 1
    if manifest_rows != files_successful:
        raise RuntimeError(
            f"Ground manifest rows {manifest_rows} != successful files {files_successful}"
        )
    if manifest_frames != frames or manifest_train_frames != train_frames:
        raise RuntimeError(
            "Ground manifest/shard frame counts do not reconcile: "
            f"all {manifest_frames} != {frames}, train "
            f"{manifest_train_frames} != {train_frames}"
        )

    stats_root = output_root / "stats"
    _write_stats(stats_root / "all_physical", sums, sums_sq, frames)
    _write_stats(
        stats_root / "t2m_60_300_train", train_sums, train_sums_sq, train_frames
    )
    shutil.copyfile(
        stats_root / "t2m_60_300_train" / "Mean.npy", stats_root / "Mean.npy"
    )
    shutil.copyfile(
        stats_root / "t2m_60_300_train" / "Std.npy", stats_root / "Std.npy"
    )

    target_splits = output_root / "splits"
    split_filter_report = copy_filtered_splits(
        raw_root / "splits",
        target_splits,
        successful_ids,
    )
    shutil.copyfile(all_physical_staging, target_splits / "all_physical.txt")
    train_split_key = "version1/t2m_60_300/train.txt"
    if train_split_key not in split_filter_report:
        raise RuntimeError(f"Required split was not rebuilt: {train_split_key}")
    if split_filter_report[train_split_key]["kept_entries"] != successful_train_ids:
        raise RuntimeError(
            "Filtered grounded train split count disagrees with manifest flags: "
            f"{split_filter_report[train_split_key]['kept_entries']} != "
            f"{successful_train_ids}"
        )
    for name in [
        "source_rejections.jsonl",
        "unresolved_failures.jsonl",
        "conversion_summary.json",
    ]:
        source = raw_root / name
        if source.is_file():
            target_name = "raw_conversion_summary.json" if name == "conversion_summary.json" else name
            shutil.copyfile(source, output_root / target_name)

    delta_sum = sum(float(row["delta_y_m_sum"]) for row in summaries)
    delta_sum_sq = sum(float(row["delta_y_m_sum_sq"]) for row in summaries)
    delta_mean = delta_sum / max(files_successful, 1)
    delta_variance = max(delta_sum_sq / max(files_successful, 1) - delta_mean**2, 0.0)
    metric_distributions = {
        name: _distribution(values) for name, values in metric_values.items()
    }
    summary_short_clip_extensions = sum(
        int(row.get("smooth_root_short_clip_extension_files", 0))
        for row in summaries
    )
    if manifest_short_clip_extensions != summary_short_clip_extensions:
        raise RuntimeError(
            "Ground manifest/shard short-clip counts do not reconcile: "
            f"{manifest_short_clip_extensions} != {summary_short_clip_extensions}"
        )
    if not np.isclose(
        metric_distributions["delta_y_m"]["sum"], delta_sum, rtol=1e-10, atol=1e-10
    ):
        raise RuntimeError("Ground manifest/shard delta-Y sums do not reconcile")
    manifest_contact_changes = int(
        round(float(metric_distributions["contact_values_changed"]["sum"]))
    )
    summary_contact_changes = sum(
        int(row["contact_values_changed"]) for row in summaries
    )
    if manifest_contact_changes != summary_contact_changes:
        raise RuntimeError("Ground manifest/shard contact-change counts do not reconcile")
    top_clip_metrics = {
        name: [
            {"relative_path": relative_path, "value": value}
            for value, relative_path in sorted(rows, reverse=True)
        ]
        for name, rows in top_candidates.items()
    }
    summary: dict[str, object] = {
        "schema": "motionmillion272_to_kimodo273_target_grounded_v2",
        "status": "complete_with_source_rejections"
        if int(raw_summary["files_source_rejected"])
        else "complete",
        "source_272_root": str(raw_summary["source_root"]),
        "raw_273_root": str(raw_root),
        "output_root": str(output_root),
        "representation": {
            "input": "raw KimodoMotionRep SMPLXSkeleton22 273D intermediate",
            "output": "target-grounded KimodoMotionRep SMPLXSkeleton22 273D",
            "fps": 30,
            "coordinate_system": "right-handed, Y-up, XZ ground, meters",
            "canonicalization": (
                "preserve source frame-0 XZ origin/heading; runtime canonicalization "
                "or heading augmentation remains a training policy"
            ),
            "rest_pose": "official Kimodo SMPLXSkeleton22 neutral template",
            "ground_policy": GROUND_POLICY,
            "ground_policy_detail": (
                "translate each target fixed-rig clip by one constant delta_y so "
                "official Kimodo FK has clip-global min joint Y=0; recompute official "
                "foot contacts; preserve XZ, heading, rotations, velocities, and timing"
            ),
        },
        "raw_intermediate_training_status": (
            "not recommended: source pelvis height is incompatible with target fixed-rig floor"
        ),
        "num_shards": num_shards,
        "files_requested": files_requested,
        "files_successful": files_successful,
        "files_source_rejected": int(raw_summary["files_source_rejected"]),
        "files_failed": 0,
        "frames": frames,
        "train_frames": train_frames,
        "delta_y_m_mean": delta_mean,
        "delta_y_m_std": float(np.sqrt(delta_variance)),
        "delta_y_m_min": min(float(row["delta_y_m_min"]) for row in summaries if row["delta_y_m_min"] is not None),
        "delta_y_m_max": max(float(row["delta_y_m_max"]) for row in summaries if row["delta_y_m_max"] is not None),
        "contact_values_changed": summary_contact_changes,
        "foot_contact_non_binary_values": sum(
            int(row["foot_contact_non_binary_values"]) for row in summaries
        ),
        "smooth_root_short_clip_extension_files": summary_short_clip_extensions,
        "heading_norm_abs_err_max": max(
            float(row["heading_norm_abs_err_max"]) for row in summaries
        ),
        "global_rot6d_column_norm_abs_err_max": max(
            float(row["global_rot6d_column_norm_abs_err_max"])
            for row in summaries
        ),
        "global_rot6d_column_dot_abs_max": max(
            float(row["global_rot6d_column_dot_abs_max"]) for row in summaries
        ),
        "channel_min": channel_min.tolist(),
        "channel_max": channel_max.tolist(),
        "channel_abs_max": np.maximum(np.abs(channel_min), np.abs(channel_max)).tolist(),
        "clip_metric_distributions": metric_distributions,
        "top_clip_metrics": top_clip_metrics,
        "floor_abs_err_max_m": max(
            float(row["floor_abs_err_max_m"]) for row in summaries
        ),
        "protected_channel_abs_err_max": max(
            float(row["protected_channel_abs_err_max"]) for row in summaries
        ),
        "vertical_shift_abs_err_max_m": max(
            float(row["vertical_shift_abs_err_max_m"]) for row in summaries
        ),
        "root_channel_vs_inverse_abs_err_max_m": max(
            float(row["root_channel_vs_inverse_abs_err_max_m"]) for row in summaries
        ),
        "fk_verified_clips": sum(int(row["fk_verified_clips"]) for row in summaries),
        "fk_constant_shift_abs_err_max_m": max(
            float(row["fk_constant_shift_abs_err_max_m"]) for row in summaries
        ),
        "root_constant_shift_abs_err_max_m": max(
            float(row["root_constant_shift_abs_err_max_m"]) for row in summaries
        ),
        "manifest": str(manifest_path),
        "motions": str(output_root / "motions"),
        "splits": str(target_splits),
        "all_physical_split": str(target_splits / "all_physical.txt"),
        "split_filtering": split_filter_report,
        "source_rejections": str(output_root / "source_rejections.jsonl"),
        "unresolved_failures": str(output_root / "unresolved_failures.jsonl"),
        "stats_default_scope": "t2m_60_300 train split",
        "stats_mean": str(stats_root / "Mean.npy"),
        "stats_std": str(stats_root / "Std.npy"),
        "stats_all_physical": str(stats_root / "all_physical"),
        "stats_t2m_60_300_train": str(stats_root / "t2m_60_300_train"),
    }
    (output_root / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_GROUNDED_OUTPUT_ROOT)
    parser.add_argument("--num-shards", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            aggregate_ground_pass(
                raw_root=args.raw_root,
                output_root=args.output_root,
                num_shards=args.num_shards,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
