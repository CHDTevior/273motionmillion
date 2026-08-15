"""Convert one deterministic inventory shard with atomic outputs and resume support."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .convert_core import (
    DEFAULT_KIMODO_ROOT,
    DIM_KIMODO273,
    K_FOOT_CONTACT_SLICE,
    K_GLOBAL_ROT_6D_SLICE,
    K_ROOT_HEADING_SLICE,
    load_kimodo_motion_rep,
    motionstreamer272_to_kimodo273,
    reconstruct_root_from_kimodo,
)
from .geometry272 import DIM_272, recover_272


DEFAULT_SOURCE_ROOT = Path("/mnt/afs/MotionMillion/motion_272rpr")
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22"
)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _read_inventory(path: Path, max_files: int) -> list[tuple[str, bool]]:
    rows: list[tuple[str, bool]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            relative, train_flag = line.rstrip("\n").split("\t")
            rows.append((relative, train_flag == "1"))
            if max_files > 0 and len(rows) >= max_files:
                break
    return rows


def _validate_existing(path: Path, expected_frames: int) -> np.ndarray:
    output = np.load(path)
    if output.shape != (expected_frames, DIM_KIMODO273):
        raise ValueError(
            f"Existing output has shape {output.shape}, expected {(expected_frames, DIM_KIMODO273)}"
        )
    if output.dtype != np.float32:
        raise ValueError(f"Existing output has dtype {output.dtype}, expected float32")
    if not np.isfinite(output).all():
        raise ValueError("Existing output contains non-finite values")
    return output


def _qa_from_output(output: np.ndarray, source_root: np.ndarray) -> dict[str, float | int]:
    heading = output[:, K_ROOT_HEADING_SLICE]
    rotations = output[:, K_GLOBAL_ROT_6D_SLICE].reshape(-1, 22, 6)
    first = rotations[..., :3]
    second = rotations[..., 3:]
    contacts = output[:, K_FOOT_CONTACT_SLICE]
    return {
        "root_reconstruction_abs_err_max": float(
            np.max(np.abs(reconstruct_root_from_kimodo(output) - source_root))
        ),
        "heading_norm_abs_err_max": float(
            np.max(np.abs(np.linalg.norm(heading, axis=-1) - 1.0))
        ),
        "global_rot6d_column_norm_abs_err_max": float(
            max(
                np.max(np.abs(np.linalg.norm(first, axis=-1) - 1.0)),
                np.max(np.abs(np.linalg.norm(second, axis=-1) - 1.0)),
            )
        ),
        "global_rot6d_column_dot_abs_max": float(
            np.max(np.abs(np.sum(first * second, axis=-1)))
        ),
        "foot_contact_non_binary_frames": int(
            np.logical_not(np.isclose(contacts, 0.0) | np.isclose(contacts, 1.0))
            .any(axis=-1)
            .sum()
        ),
        "output_abs_max": float(np.max(np.abs(output))),
    }


def convert_shard(
    *,
    source_root: Path,
    output_root: Path,
    inventory: Path,
    shard_id: int,
    num_shards: int,
    kimodo_root: Path,
    fps: int,
    device: str,
    resume: bool,
    max_files: int,
    heartbeat_every: int,
) -> dict[str, object]:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    inventory = inventory.expanduser().resolve()
    rows = _read_inventory(inventory, max_files)
    if not rows:
        raise RuntimeError(f"No rows in inventory {inventory}")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=fps)
    motions_root = output_root / "motions"
    shard_root = output_root / "_conversion" / "shards" / f"shard_{shard_id:05d}-of-{num_shards:05d}"
    shard_root.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_root / "manifest.jsonl"
    failures_path = shard_root / "failures.jsonl"
    summary_path = shard_root / "summary.json"
    heartbeat_path = shard_root / "heartbeat.json"
    stats_path = shard_root / "stats_sums.npz"

    sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    frames = 0
    train_frames = 0
    converted_new = 0
    resumed_existing = 0
    failed = 0
    fallback_smooth = 0
    fallback_velocity = 0
    joint_error_weighted_sum = 0.0
    joint_error_count = 0
    joint_error_max = 0.0
    kimodo_floor_min_y = float("inf")
    clips_below_minus_10cm = 0
    clips_below_minus_20cm = 0
    hip_heading_low_dot_frames = 0
    root_up_negative_y_frames = 0
    qa_max = {
        "root_reconstruction_abs_err_max": 0.0,
        "heading_norm_abs_err_max": 0.0,
        "global_rot6d_column_norm_abs_err_max": 0.0,
        "global_rot6d_column_dot_abs_max": 0.0,
        "output_abs_max": 0.0,
    }
    non_binary_contact_frames = 0
    created_parents: set[Path] = set()
    started = time.time()

    with manifest_path.open("w", encoding="utf-8") as manifest, failures_path.open(
        "w", encoding="utf-8"
    ) as failures:
        for index, (relative_text, in_train) in enumerate(
            tqdm(rows, desc=f"K273 shard {shard_id}/{num_shards}")
        ):
            source_path = source_root / relative_text
            output_path = motions_root / relative_text
            try:
                source = np.load(source_path)
                if source.ndim != 2 or source.shape[1] != DIM_272:
                    raise ValueError(f"Expected [T,{DIM_272}], got {source.shape}")
                if source.shape[0] < 1 or not np.isfinite(source).all():
                    raise ValueError("Source is empty or non-finite")
                info: dict[str, object]
                if output_path.is_file() and resume:
                    try:
                        existing = _validate_existing(output_path, source.shape[0])
                        recomputed, info = motionstreamer272_to_kimodo273(
                            source, motion_rep, device=device
                        )
                        if np.array_equal(existing, recomputed):
                            output = existing
                        else:
                            output = recomputed
                            _atomic_save_npy(output_path, output)
                        resumed_existing += 1
                    except Exception:
                        output, info = motionstreamer272_to_kimodo273(
                            source, motion_rep, device=device
                        )
                        _atomic_save_npy(output_path, output)
                        converted_new += 1
                else:
                    if output_path.exists() and not resume:
                        raise FileExistsError(
                            f"{output_path} exists; use --resume or a clean output root"
                        )
                    output, info = motionstreamer272_to_kimodo273(
                        source, motion_rep, device=device
                    )
                    if output_path.parent not in created_parents:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        created_parents.add(output_path.parent)
                    _atomic_save_npy(output_path, output)
                    converted_new += 1

                qa = info
                for key in qa_max:
                    qa_max[key] = max(qa_max[key], float(qa[key]))
                non_binary_contact_frames += int(qa["foot_contact_non_binary_frames"])
                fallback_smooth += int(info.get("smooth_root_fallback") is True)
                fallback_velocity += int(info.get("velocity_single_frame_fallback") is True)
                joint_count = output.shape[0] * 22
                joint_error_weighted_sum += float(
                    info["source_vs_kimodo_fk_mpjpe_m"]
                ) * joint_count
                joint_error_count += joint_count
                joint_error_max = max(
                    joint_error_max, float(info["source_vs_kimodo_fk_joint_error_max_m"])
                )
                clip_floor = float(info["kimodo_fk_min_y_m"])
                kimodo_floor_min_y = min(kimodo_floor_min_y, clip_floor)
                clips_below_minus_10cm += int(clip_floor < -0.10)
                clips_below_minus_20cm += int(clip_floor < -0.20)
                hip_heading_low_dot_frames += int(
                    info["source_position_hip_heading_low_dot_frames"]
                )
                root_up_negative_y_frames += int(info["source_root_up_negative_y_frames"])
                output64 = output.astype(np.float64)
                sums += output64.sum(axis=0)
                sums_sq += np.square(output64).sum(axis=0)
                frames += output.shape[0]
                if in_train:
                    train_sums += output64.sum(axis=0)
                    train_sums_sq += np.square(output64).sum(axis=0)
                    train_frames += output.shape[0]
                manifest.write(
                    json.dumps(
                        {
                            "relative_path": relative_text,
                            "frames": int(output.shape[0]),
                            "source_dtype": str(source.dtype),
                            "output_dtype": str(output.dtype),
                            "in_t2m_60_300_train": in_train,
                            "smooth_root_fallback": info.get("smooth_root_fallback"),
                            "smooth_root_policy": info.get("smooth_root_policy"),
                            "velocity_single_frame_fallback": bool(
                                info.get("velocity_single_frame_fallback")
                            ),
                            "source_vs_kimodo_fk_mpjpe_m": float(
                                info["source_vs_kimodo_fk_mpjpe_m"]
                            ),
                            "source_vs_kimodo_fk_joint_error_max_m": float(
                                info["source_vs_kimodo_fk_joint_error_max_m"]
                            ),
                            "kimodo_fk_min_y_m": clip_floor,
                            "source_position_hip_heading_low_dot_frames": int(
                                info["source_position_hip_heading_low_dot_frames"]
                            ),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.write(
                    json.dumps(
                        {"relative_path": relative_text, "error": repr(exc)}, sort_keys=True
                    )
                    + "\n"
                )

            if heartbeat_every > 0 and (index + 1) % heartbeat_every == 0:
                _atomic_write_json(
                    heartbeat_path,
                    {
                        "processed": index + 1,
                        "requested": len(rows),
                        "converted_new": converted_new,
                        "resumed_existing": resumed_existing,
                        "failed": failed,
                        "elapsed_seconds": time.time() - started,
                    },
                )

    np.savez(
        stats_path,
        sums=sums,
        sums_sq=sums_sq,
        frames=np.asarray(frames, dtype=np.int64),
        train_sums=train_sums,
        train_sums_sq=train_sums_sq,
        train_frames=np.asarray(train_frames, dtype=np.int64),
    )
    summary: dict[str, object] = {
        "schema": "motionmillion272_to_kimodo273_shard_v1",
        "status": "complete" if failed == 0 else "complete_with_failures",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "inventory": str(inventory),
        "shard_id": shard_id,
        "num_shards": num_shards,
        "fps": fps,
        "device": device,
        "files_requested": len(rows),
        "files_successful": len(rows) - failed,
        "files_converted_new": converted_new,
        "files_resumed_existing": resumed_existing,
        "files_failed": failed,
        "frames": frames,
        "train_frames": train_frames,
        "smooth_root_fallback_files_new": fallback_smooth,
        "velocity_single_frame_fallback_files": fallback_velocity,
        "foot_contact_non_binary_frames": non_binary_contact_frames,
        "source_vs_kimodo_fk_mpjpe_m": joint_error_weighted_sum
        / max(joint_error_count, 1),
        "source_vs_kimodo_fk_joint_error_max_m": joint_error_max,
        "kimodo_fk_min_y_m": kimodo_floor_min_y,
        "clips_kimodo_fk_below_minus_10cm": clips_below_minus_10cm,
        "clips_kimodo_fk_below_minus_20cm": clips_below_minus_20cm,
        "source_position_hip_heading_low_dot_frames": hip_heading_low_dot_frames,
        "source_root_up_negative_y_frames": root_up_negative_y_frames,
        "qa_max": qa_max,
        "elapsed_seconds": time.time() - started,
        "manifest": str(manifest_path),
        "failures": str(failures_path),
        "stats_sums": str(stats_path),
    }
    _atomic_write_json(summary_path, summary)
    _atomic_write_json(heartbeat_path, {**summary, "final": True})
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--heartbeat-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_shard(
        source_root=args.source_root,
        output_root=args.output_root,
        inventory=args.inventory,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        kimodo_root=args.kimodo_root,
        fps=args.fps,
        device=args.device,
        resume=args.resume,
        max_files=args.max_files,
        heartbeat_every=args.heartbeat_every,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
