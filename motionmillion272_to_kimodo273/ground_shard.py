"""Apply fixed-rig clip-global floor alignment to one successful raw shard."""

from __future__ import annotations

import argparse
import json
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
    K_LOCAL_JOINT_POS_SLICE,
    K_ROOT_HEADING_SLICE,
    K_SMOOTH_ROOT_SLICE,
    K_VELOCITY_SLICE,
    OFFICIAL_SMOOTH_ROOT_POLICY,
    SHORT_CLIP_SMOOTH_ROOT_POLICY,
    load_kimodo_motion_rep,
)
from .convert_shard import _atomic_save_npy, _atomic_write_json, _validate_existing
from .grounding import (
    DEFAULT_GROUNDED_OUTPUT_ROOT,
    GROUND_POLICY,
    ground_kimodo273_global_min_y,
)
from .inventory import DEFAULT_OUTPUT_ROOT


def _read_raw_manifest(path: Path, max_files: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_files > 0 and len(rows) >= max_files:
                break
    return rows


def _protected_channel_error(raw: np.ndarray, grounded: np.ndarray) -> float:
    raw_local = raw[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    grounded_local = grounded[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    errors = [
        np.max(np.abs(grounded[:, [0, 2]] - raw[:, [0, 2]])),
        np.max(
            np.abs(
                grounded[:, K_ROOT_HEADING_SLICE]
                - raw[:, K_ROOT_HEADING_SLICE]
            )
        ),
        np.max(np.abs(grounded_local[..., [0, 2]] - raw_local[..., [0, 2]])),
        np.max(
            np.abs(
                grounded[:, K_GLOBAL_ROT_6D_SLICE]
                - raw[:, K_GLOBAL_ROT_6D_SLICE]
            )
        ),
        np.max(
            np.abs(grounded[:, K_VELOCITY_SLICE] - raw[:, K_VELOCITY_SLICE])
        ),
    ]
    return float(max(errors))


def _vertical_shift_error(
    raw: np.ndarray, grounded: np.ndarray, delta_y: float
) -> float:
    raw_local = raw[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    grounded_local = grounded[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    smooth_error = np.max(
        np.abs(
            grounded[:, K_SMOOTH_ROOT_SLICE.start + 1]
            - raw[:, K_SMOOTH_ROOT_SLICE.start + 1]
            - delta_y
        )
    )
    local_error = np.max(
        np.abs(grounded_local[..., 1] - raw_local[..., 1] - delta_y)
    )
    return float(max(smooth_error, local_error))


def ground_shard(
    *,
    raw_root: Path,
    output_root: Path,
    raw_manifest: Path,
    shard_id: int,
    num_shards: int,
    kimodo_root: Path,
    fps: int,
    device: str,
    resume: bool,
    max_files: int,
    heartbeat_every: int,
    verify_every: int,
) -> dict[str, object]:
    raw_root = raw_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    raw_manifest = raw_manifest.expanduser().resolve()
    rows = _read_raw_manifest(raw_manifest, max_files)

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=fps)
    motions_root = output_root / "motions"
    shard_root = (
        output_root
        / "_conversion"
        / "shards"
        / f"shard_{shard_id:05d}-of-{num_shards:05d}"
    )
    shard_root.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_root / "manifest.jsonl"
    failures_path = shard_root / "failures.jsonl"
    heartbeat_path = shard_root / "heartbeat.json"
    stats_path = shard_root / "stats_sums.npz"
    summary_path = shard_root / "summary.json"

    sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    channel_min = np.full(DIM_KIMODO273, np.inf, dtype=np.float64)
    channel_max = np.full(DIM_KIMODO273, -np.inf, dtype=np.float64)
    train_sums = np.zeros(DIM_KIMODO273, dtype=np.float64)
    train_sums_sq = np.zeros(DIM_KIMODO273, dtype=np.float64)
    frames = 0
    train_frames = 0
    converted_new = 0
    resumed_existing = 0
    repaired_existing = 0
    failed = 0
    contact_values_changed = 0
    delta_sum = 0.0
    delta_sum_sq = 0.0
    delta_min = float("inf")
    delta_max = float("-inf")
    floor_abs_max = 0.0
    protected_error_max = 0.0
    vertical_error_max = 0.0
    root_channel_error_max = 0.0
    fk_verified_clips = 0
    fk_error_max = 0.0
    root_fk_error_max = 0.0
    non_binary_contacts = 0
    short_clip_smoothing_extensions = 0
    heading_norm_error_max = 0.0
    rot6d_column_norm_error_max = 0.0
    rot6d_column_dot_abs_max = 0.0
    created_parents: set[Path] = set()
    started = time.time()

    with manifest_path.open("w", encoding="utf-8") as manifest, failures_path.open(
        "w", encoding="utf-8"
    ) as failures:
        for index, raw_row in enumerate(
            tqdm(rows, desc=f"Ground K273 shard {shard_id}/{num_shards}")
        ):
            relative_text = str(raw_row["relative_path"])
            raw_path = raw_root / "motions" / relative_text
            output_path = motions_root / relative_text
            try:
                raw = np.load(raw_path, allow_pickle=False)
                if raw.shape != (int(raw_row["frames"]), DIM_KIMODO273):
                    raise ValueError(
                        f"Raw shape {raw.shape} disagrees with manifest "
                        f"{(int(raw_row['frames']), DIM_KIMODO273)}"
                    )
                if raw.dtype != np.float32 or not np.isfinite(raw).all():
                    raise ValueError("Raw input must be finite float32 Kimodo273")
                verify_fk = verify_every > 0 and index % verify_every == 0
                grounded, info = ground_kimodo273_global_min_y(
                    raw,
                    motion_rep,
                    device=device,
                    verify_fk=verify_fk,
                )
                if output_path.is_file() and resume:
                    try:
                        existing = _validate_existing(output_path, len(raw))
                    except Exception:  # damaged/incomplete prior atomic output
                        _atomic_save_npy(output_path, grounded)
                        repaired_existing += 1
                    else:
                        if np.array_equal(existing, grounded):
                            grounded = existing
                            resumed_existing += 1
                        else:
                            _atomic_save_npy(output_path, grounded)
                            repaired_existing += 1
                else:
                    if output_path.exists() and not resume:
                        raise FileExistsError(
                            f"{output_path} exists; use --resume or a clean output root"
                        )
                    if output_path.parent not in created_parents:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        created_parents.add(output_path.parent)
                    _atomic_save_npy(output_path, grounded)
                    converted_new += 1

                delta = float(info["delta_y_m"])
                protected_error = _protected_channel_error(raw, grounded)
                vertical_error = _vertical_shift_error(raw, grounded, delta)
                floor_abs = abs(float(info["fk_min_y_after_m"]))
                if protected_error != 0.0:
                    raise RuntimeError(
                        f"Grounding changed protected channels by {protected_error}"
                    )
                if vertical_error > 2e-6 or floor_abs > 2e-6:
                    raise RuntimeError(
                        f"Grounding invariant failed: vertical={vertical_error}, floor={floor_abs}"
                    )
                contacts = grounded[:, K_FOOT_CONTACT_SLICE]
                non_binary = int(
                    np.count_nonzero(
                        np.logical_not(
                            np.isclose(contacts, 0.0) | np.isclose(contacts, 1.0)
                        )
                    )
                )
                if non_binary:
                    raise RuntimeError(f"Grounded contacts contain {non_binary} non-binary values")
                if not np.isfinite(grounded).all():
                    raise RuntimeError("Grounded output contains non-finite values")

                heading = grounded[:, K_ROOT_HEADING_SLICE]
                heading_error = float(
                    np.max(np.abs(np.linalg.norm(heading, axis=-1) - 1.0))
                )
                rot6d = grounded[:, K_GLOBAL_ROT_6D_SLICE].reshape(-1, 22, 6)
                first_column = rot6d[..., :3]
                second_column = rot6d[..., 3:]
                rot_norm_error = float(
                    max(
                        np.max(
                            np.abs(np.linalg.norm(first_column, axis=-1) - 1.0)
                        ),
                        np.max(
                            np.abs(np.linalg.norm(second_column, axis=-1) - 1.0)
                        ),
                    )
                )
                rot_dot_error = float(
                    np.max(np.abs(np.sum(first_column * second_column, axis=-1)))
                )
                if heading_error > 1e-5 or rot_norm_error > 1e-5 or rot_dot_error > 1e-5:
                    raise RuntimeError(
                        "Invalid heading/rot6d basis: "
                        f"heading={heading_error}, norm={rot_norm_error}, dot={rot_dot_error}"
                    )

                delta_sum += delta
                delta_sum_sq += delta * delta
                delta_min = min(delta_min, delta)
                delta_max = max(delta_max, delta)
                contact_values_changed += int(info["contact_values_changed"])
                floor_abs_max = max(floor_abs_max, floor_abs)
                protected_error_max = max(protected_error_max, protected_error)
                vertical_error_max = max(vertical_error_max, vertical_error)
                root_channel_error_max = max(
                    root_channel_error_max,
                    float(info["root_channel_vs_inverse_abs_err_max_m"]),
                )
                non_binary_contacts += non_binary
                heading_norm_error_max = max(heading_norm_error_max, heading_error)
                rot6d_column_norm_error_max = max(
                    rot6d_column_norm_error_max, rot_norm_error
                )
                rot6d_column_dot_abs_max = max(
                    rot6d_column_dot_abs_max, rot_dot_error
                )
                if verify_fk:
                    fk_verified_clips += 1
                    fk_error_max = max(
                        fk_error_max,
                        float(info["fk_constant_shift_abs_err_max_m"]),
                    )
                    root_fk_error_max = max(
                        root_fk_error_max,
                        float(info["root_constant_shift_abs_err_max_m"]),
                    )

                output64 = grounded.astype(np.float64)
                sums += output64.sum(axis=0)
                sums_sq += np.square(output64).sum(axis=0)
                channel_min = np.minimum(channel_min, output64.min(axis=0))
                channel_max = np.maximum(channel_max, output64.max(axis=0))
                frames += len(grounded)
                in_train = bool(raw_row["in_t2m_60_300_train"])
                is_short_extension = bool(raw_row.get("smooth_root_fallback"))
                if is_short_extension and len(grounded) >= 5:
                    raise RuntimeError(
                        f"Invalid short-clip smoothing extension at T={len(grounded)}"
                    )
                smooth_root_policy = str(
                    raw_row.get("smooth_root_policy")
                    or (
                        SHORT_CLIP_SMOOTH_ROOT_POLICY
                        if is_short_extension
                        else OFFICIAL_SMOOTH_ROOT_POLICY
                    )
                )
                expected_smooth_root_policy = (
                    SHORT_CLIP_SMOOTH_ROOT_POLICY
                    if is_short_extension
                    else OFFICIAL_SMOOTH_ROOT_POLICY
                )
                if smooth_root_policy != expected_smooth_root_policy:
                    raise RuntimeError(
                        f"Unexpected smooth-root policy: {smooth_root_policy}"
                    )
                if is_short_extension and in_train:
                    raise RuntimeError("T<5 smoothing extension leaked into 60--300 train")
                short_clip_smoothing_extensions += int(is_short_extension)
                if in_train:
                    train_sums += output64.sum(axis=0)
                    train_sums_sq += np.square(output64).sum(axis=0)
                    train_frames += len(grounded)
                manifest.write(
                    json.dumps(
                        {
                            "relative_path": relative_text,
                            "frames": len(grounded),
                            "in_t2m_60_300_train": in_train,
                            "ground_policy": GROUND_POLICY,
                            "smooth_root_policy": smooth_root_policy,
                            "smooth_root_short_clip_extension": is_short_extension,
                            "delta_y_m": delta,
                            "fk_min_y_before_m": float(info["fk_min_y_before_m"]),
                            "fk_min_y_after_m": float(info["fk_min_y_after_m"]),
                            "contact_values_changed": int(
                                info["contact_values_changed"]
                            ),
                            "output_abs_max": float(np.max(np.abs(grounded))),
                            "smooth_root_abs_max": float(
                                np.max(np.abs(grounded[:, K_SMOOTH_ROOT_SLICE]))
                            ),
                            "local_position_abs_max": float(
                                np.max(np.abs(grounded[:, K_LOCAL_JOINT_POS_SLICE]))
                            ),
                            "velocity_abs_max_mps": float(
                                np.max(np.abs(grounded[:, K_VELOCITY_SLICE]))
                            ),
                            "fk_verified": verify_fk,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.write(
                    json.dumps(
                        {"relative_path": relative_text, "error": repr(exc)},
                        sort_keys=True,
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
                        "repaired_existing": repaired_existing,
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
        channel_min=channel_min,
        channel_max=channel_max,
    )
    successful = len(rows) - failed
    summary: dict[str, object] = {
        "schema": "motionmillion_kimodo273_ground_shard_v1",
        "status": "complete" if failed == 0 else "complete_with_failures",
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "raw_manifest": str(raw_manifest),
        "ground_policy": GROUND_POLICY,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "fps": fps,
        "device": device,
        "files_requested": len(rows),
        "files_successful": successful,
        "files_converted_new": converted_new,
        "files_resumed_existing": resumed_existing,
        "files_repaired_existing": repaired_existing,
        "files_failed": failed,
        "frames": frames,
        "train_frames": train_frames,
        "delta_y_m_sum": delta_sum,
        "delta_y_m_sum_sq": delta_sum_sq,
        "delta_y_m_min": delta_min if successful else None,
        "delta_y_m_max": delta_max if successful else None,
        "contact_values_changed": contact_values_changed,
        "foot_contact_non_binary_values": non_binary_contacts,
        "smooth_root_short_clip_extension_files": short_clip_smoothing_extensions,
        "heading_norm_abs_err_max": heading_norm_error_max,
        "global_rot6d_column_norm_abs_err_max": rot6d_column_norm_error_max,
        "global_rot6d_column_dot_abs_max": rot6d_column_dot_abs_max,
        "channel_min": channel_min.tolist() if successful else None,
        "channel_max": channel_max.tolist() if successful else None,
        "floor_abs_err_max_m": floor_abs_max,
        "protected_channel_abs_err_max": protected_error_max,
        "vertical_shift_abs_err_max_m": vertical_error_max,
        "root_channel_vs_inverse_abs_err_max_m": root_channel_error_max,
        "fk_verified_clips": fk_verified_clips,
        "fk_constant_shift_abs_err_max_m": fk_error_max,
        "root_constant_shift_abs_err_max_m": root_fk_error_max,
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
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_GROUNDED_OUTPUT_ROOT)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--heartbeat-every", type=int, default=100)
    parser.add_argument("--verify-every", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            ground_shard(
                raw_root=args.raw_root,
                output_root=args.output_root,
                raw_manifest=args.raw_manifest,
                shard_id=args.shard_id,
                num_shards=args.num_shards,
                kimodo_root=args.kimodo_root,
                fps=args.fps,
                device=args.device,
                resume=args.resume,
                max_files=args.max_files,
                heartbeat_every=args.heartbeat_every,
                verify_every=args.verify_every,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
