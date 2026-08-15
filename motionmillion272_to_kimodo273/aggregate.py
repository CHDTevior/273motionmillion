"""Merge completed conversion shards, compute statistics, and copy split metadata."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .convert_core import (
    DIM_KIMODO273,
    OFFICIAL_SMOOTH_ROOT_POLICY,
    SHORT_CLIP_SMOOTH_ROOT_POLICY,
)
from .geometry272 import DIM_272
from .inventory import DEFAULT_MOTIONMILLION_ROOT, DEFAULT_OUTPUT_ROOT
from .splits import copy_filtered_splits


def _stats_from_sums(
    sums: np.ndarray, sums_sq: np.ndarray, frames: int
) -> tuple[np.ndarray, np.ndarray]:
    if frames < 1:
        raise ValueError("Cannot compute statistics with zero frames")
    mean = sums / frames
    variance = np.maximum(sums_sq / frames - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[std <= 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _write_stats(root: Path, sums: np.ndarray, sums_sq: np.ndarray, frames: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    mean, std = _stats_from_sums(sums, sums_sq, frames)
    np.save(root / "Mean.npy", mean)
    np.save(root / "Std.npy", std)


def _source_rejection_reason(path: Path) -> str | None:
    """Return a deterministic source-data reason, or None for a valid 272 array."""
    if not path.is_file():
        return None
    try:
        source = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        return f"unreadable_npy: {type(exc).__name__}: {exc}"
    if source.ndim != 2 or source.shape[1] != DIM_272:
        return f"invalid_shape: expected [T,{DIM_272}], got {source.shape}"
    if source.shape[0] < 1:
        return "empty_clip: shape [0,272]"
    nonfinite = int(np.size(source) - np.count_nonzero(np.isfinite(source)))
    if nonfinite:
        return f"nonfinite_values: count={nonfinite}"
    return None


def _adjudicate_shard_failures(
    shard_root: Path, summary: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate reproducibly invalid sources from actual conversion failures."""
    expected = int(summary.get("files_failed", 0))
    if expected == 0:
        return [], []
    failures_path = shard_root / "failures.jsonl"
    records: list[dict[str, Any]] = []
    with failures_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if len(records) != expected:
        raise RuntimeError(
            f"Shard {summary.get('shard_id')} reports {expected} failures but "
            f"{failures_path} contains {len(records)} records"
        )

    source_root = Path(str(summary["source_root"]))
    rejected: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for record in records:
        relative_path = str(record["relative_path"])
        source_path = source_root / relative_path
        reason = _source_rejection_reason(source_path)
        adjudicated = {
            **record,
            "shard_id": int(summary["shard_id"]),
            "source_path": str(source_path),
        }
        if reason is None:
            unresolved.append(adjudicated)
        else:
            rejected.append({**adjudicated, "rejection_reason": reason})
    return rejected, unresolved


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def aggregate(
    *,
    output_root: Path,
    motionmillion_root: Path,
    num_shards: int,
    allow_failures: bool,
) -> dict[str, object]:
    output_root = output_root.expanduser().resolve()
    motionmillion_root = motionmillion_root.expanduser().resolve()
    shard_parent = output_root / "_conversion" / "shards"
    summaries: list[dict[str, object]] = []
    sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    frames = 0
    train_frames = 0
    manifest_paths: list[Path] = []
    source_rejections: list[dict[str, Any]] = []
    unresolved_failures: list[dict[str, Any]] = []

    for shard_id in range(num_shards):
        shard_root = shard_parent / f"shard_{shard_id:05d}-of-{num_shards:05d}"
        summary_path = shard_root / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing completed shard summary: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") not in {"complete", "complete_with_failures"}:
            raise RuntimeError(f"Shard {shard_id} is not complete: {summary.get('status')}")
        rejected, unresolved = _adjudicate_shard_failures(shard_root, summary)
        source_rejections.extend(rejected)
        unresolved_failures.extend(unresolved)
        stats = np.load(shard_root / "stats_sums.npz")
        sums += stats["sums"]
        sums_sq += stats["sums_sq"]
        train_sums += stats["train_sums"]
        train_sums_sq += stats["train_sums_sq"]
        frames += int(stats["frames"])
        train_frames += int(stats["train_frames"])
        manifest_paths.append(shard_root / "manifest.jsonl")
        summaries.append(summary)

    rejection_path = output_root / "source_rejections.jsonl"
    unresolved_path = output_root / "unresolved_failures.jsonl"
    _write_jsonl(rejection_path, source_rejections)
    _write_jsonl(unresolved_path, unresolved_failures)
    if unresolved_failures and not allow_failures:
        preview = ", ".join(row["relative_path"] for row in unresolved_failures[:5])
        raise RuntimeError(
            f"Found {len(unresolved_failures)} failures on structurally valid 272 inputs; "
            f"examples: {preview}. Inspect unresolved_failures.jsonl or rerun with "
            "--allow-failures only after explicit adjudication."
        )

    manifest_path = output_root / "manifest.jsonl"
    all_physical_staging = output_root / "_conversion" / "all_physical.txt"
    manifest_rows = 0
    successful_ids: set[str] = set()
    successful_train_ids = 0
    manifest_frames = 0
    manifest_train_frames = 0
    smooth_root_policy_counts: Counter[str] = Counter()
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
                        raise RuntimeError(f"Manifest path is not .npy: {relative_path}")
                    motion_id = relative_path[:-4]
                    if motion_id in successful_ids:
                        raise RuntimeError(f"Duplicate successful manifest ID: {motion_id}")
                    successful_ids.add(motion_id)
                    row_frames = int(row["frames"])
                    in_train = bool(row["in_t2m_60_300_train"])
                    successful_train_ids += int(in_train)
                    manifest_frames += row_frames
                    manifest_train_frames += row_frames * int(in_train)
                    is_short_extension = bool(row.get("smooth_root_fallback"))
                    if is_short_extension and int(row["frames"]) >= 5:
                        raise RuntimeError(
                            "Smooth-root fallback occurred outside the declared T<5 "
                            f"extension: {relative_path}, T={row['frames']}"
                        )
                    if is_short_extension and bool(row["in_t2m_60_300_train"]):
                        raise RuntimeError(
                            f"T<5 smoothing extension leaked into 60--300 train: {relative_path}"
                        )
                    expected_policy = (
                        SHORT_CLIP_SMOOTH_ROOT_POLICY
                        if is_short_extension
                        else OFFICIAL_SMOOTH_ROOT_POLICY
                    )
                    policy = str(row.get("smooth_root_policy") or expected_policy)
                    if policy != expected_policy:
                        raise RuntimeError(
                            f"Unexpected smooth-root policy for {relative_path}: {policy}"
                        )
                    row["smooth_root_policy"] = policy
                    smooth_root_policy_counts[policy] += 1
                    destination.write(json.dumps(row, sort_keys=True) + "\n")
                    all_physical.write(motion_id + "\n")
                    manifest_rows += 1

    stats_root = output_root / "stats"
    _write_stats(stats_root / "all_physical", sums, sums_sq, frames)
    _write_stats(
        stats_root / "t2m_60_300_train", train_sums, train_sums_sq, train_frames
    )
    train_mean = np.load(stats_root / "t2m_60_300_train" / "Mean.npy")
    train_std = np.load(stats_root / "t2m_60_300_train" / "Std.npy")
    np.save(stats_root / "Mean.npy", train_mean)
    np.save(stats_root / "Std.npy", train_std)

    source_split_root = motionmillion_root / "split"
    target_split_root = output_root / "splits"
    split_filter_report = copy_filtered_splits(
        source_split_root,
        target_split_root,
        successful_ids,
    )
    all_physical_split = target_split_root / "all_physical.txt"
    all_physical_split.write_text(
        all_physical_staging.read_text(encoding="utf-8"), encoding="utf-8"
    )
    train_split_key = "version1/t2m_60_300/train.txt"
    if train_split_key not in split_filter_report:
        raise RuntimeError(f"Required split was not rebuilt: {train_split_key}")
    if split_filter_report[train_split_key]["kept_entries"] != successful_train_ids:
        raise RuntimeError(
            "Filtered train split count disagrees with successful manifest flags: "
            f"{split_filter_report[train_split_key]['kept_entries']} != "
            f"{successful_train_ids}"
        )

    files_requested = sum(int(row["files_requested"]) for row in summaries)
    files_successful = sum(int(row["files_successful"]) for row in summaries)
    files_failed_raw = sum(int(row["files_failed"]) for row in summaries)
    files_source_rejected = len(source_rejections)
    files_failed = len(unresolved_failures)
    if manifest_rows != files_successful:
        raise RuntimeError(
            f"Manifest contains {manifest_rows} rows but shard summaries report "
            f"{files_successful} successful files"
        )
    if manifest_frames != frames or manifest_train_frames != train_frames:
        raise RuntimeError(
            "Manifest/shard frame counts do not reconcile: "
            f"all {manifest_frames} != {frames}, train "
            f"{manifest_train_frames} != {train_frames}"
        )
    if files_failed_raw != files_source_rejected + files_failed:
        raise RuntimeError("Failure adjudication count does not match shard summaries")
    if files_requested != files_successful + files_source_rejected + files_failed:
        raise RuntimeError("Requested/success/rejection/failure counts do not reconcile")
    fallback_files = sum(
        int(row["smooth_root_fallback_files_new"]) for row in summaries
    )
    if smooth_root_policy_counts[SHORT_CLIP_SMOOTH_ROOT_POLICY] != fallback_files:
        raise RuntimeError(
            "Manifest/shard short-clip smoothing counts do not reconcile: "
            f"{smooth_root_policy_counts[SHORT_CLIP_SMOOTH_ROOT_POLICY]} != "
            f"{fallback_files}"
        )
    elapsed_sum = sum(float(row["elapsed_seconds"]) for row in summaries)
    qa_keys = summaries[0]["qa_max"].keys()
    qa_max = {
        key: max(float(row["qa_max"][key]) for row in summaries) for key in qa_keys
    }
    joint_error_count = sum(int(row["frames"]) * 22 for row in summaries)
    joint_error_weighted_sum = sum(
        float(row["source_vs_kimodo_fk_mpjpe_m"]) * int(row["frames"]) * 22
        for row in summaries
    )
    summary: dict[str, object] = {
        "schema": "motionmillion272_to_kimodo273_v1",
        "status": (
            "complete_with_failures"
            if files_failed
            else "complete_with_source_rejections"
            if files_source_rejected
            else "complete"
        ),
        "source_root": str(motionmillion_root / "motion_272rpr"),
        "output_root": str(output_root),
        "representation": {
            "input": "MotionStreamer raw 272D",
            "output": "KimodoMotionRep SMPLXSkeleton22 raw 273D",
            "fps": 30,
            "coordinate_system": "right-handed, Y-up, XZ ground, meters",
            "canonicalization": "preserve source frame-0 origin/heading; Kimodo to_canonicalize=False",
            "rest_pose": "official Kimodo SMPLXSkeleton22 neutral template",
        },
        "num_shards": num_shards,
        "files_requested": files_requested,
        "files_successful": files_successful,
        "files_source_rejected": files_source_rejected,
        "files_failed": files_failed,
        "files_failed_raw_before_adjudication": files_failed_raw,
        "frames": frames,
        "train_frames": train_frames,
        "smooth_root_fallback_files_new": fallback_files,
        "smooth_root_policy_counts": dict(sorted(smooth_root_policy_counts.items())),
        "velocity_single_frame_fallback_files": sum(
            int(row["velocity_single_frame_fallback_files"]) for row in summaries
        ),
        "foot_contact_non_binary_frames": sum(
            int(row["foot_contact_non_binary_frames"]) for row in summaries
        ),
        "qa_max": qa_max,
        "source_vs_kimodo_fk_mpjpe_m": joint_error_weighted_sum
        / max(joint_error_count, 1),
        "source_vs_kimodo_fk_joint_error_max_m": max(
            float(row["source_vs_kimodo_fk_joint_error_max_m"]) for row in summaries
        ),
        "kimodo_fk_min_y_m": min(float(row["kimodo_fk_min_y_m"]) for row in summaries),
        "clips_kimodo_fk_below_minus_10cm": sum(
            int(row["clips_kimodo_fk_below_minus_10cm"]) for row in summaries
        ),
        "clips_kimodo_fk_below_minus_20cm": sum(
            int(row["clips_kimodo_fk_below_minus_20cm"]) for row in summaries
        ),
        "source_position_hip_heading_low_dot_frames": sum(
            int(row["source_position_hip_heading_low_dot_frames"]) for row in summaries
        ),
        "source_root_up_negative_y_frames": sum(
            int(row["source_root_up_negative_y_frames"]) for row in summaries
        ),
        "aggregate_worker_seconds": elapsed_sum,
        "manifest": str(manifest_path),
        "motions": str(output_root / "motions"),
        "splits": str(target_split_root),
        "all_physical_split": str(all_physical_split),
        "split_filtering": split_filter_report,
        "source_rejections": str(rejection_path),
        "unresolved_failures": str(unresolved_path),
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
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--motionmillion-root", type=Path, default=DEFAULT_MOTIONMILLION_ROOT)
    parser.add_argument("--num-shards", type=int, default=128)
    parser.add_argument("--allow-failures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = aggregate(
        output_root=args.output_root,
        motionmillion_root=args.motionmillion_root,
        num_shards=args.num_shards,
        allow_failures=args.allow_failures,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
