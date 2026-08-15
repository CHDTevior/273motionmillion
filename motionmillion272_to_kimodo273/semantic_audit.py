"""Independent sampled recomputation audit for a completed sharded conversion."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .convert_core import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep, motionstreamer272_to_kimodo273
from .geometry272 import recover_272
from .inventory import DEFAULT_OUTPUT_ROOT, DEFAULT_SOURCE_ROOT


def _sample_rows(path: Path, count: int) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [
            str(json.loads(line)["relative_path"])
            for line in handle
            if line.strip()
        ]
    if len(rows) <= count:
        return rows
    indices = np.linspace(0, len(rows) - 1, count, dtype=np.int64)
    return [rows[int(index)] for index in indices]


def semantic_audit(
    *,
    source_root: Path,
    output_root: Path,
    num_shards: int,
    samples_per_shard: int,
    kimodo_root: Path,
) -> dict[str, object]:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    shard_root = output_root / "_conversion" / "shards"
    skeleton, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=30)
    source_rot_vs_inverse_max = 0.0
    saved_vs_recomputed_max = 0.0
    root_error_max = 0.0
    position_error_sum = 0.0
    position_error_count = 0
    position_error_max = 0.0
    group_counts: Counter[str] = Counter()
    rows_checked = 0
    failures: list[dict[str, str]] = []

    for shard_id in range(num_shards):
        manifest = (
            shard_root
            / f"shard_{shard_id:05d}-of-{num_shards:05d}"
            / "manifest.jsonl"
        )
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        for relative_text in _sample_rows(manifest, samples_per_shard):
            try:
                source = np.load(source_root / relative_text)
                saved = np.load(output_root / "motions" / relative_text)
                recomputed, _ = motionstreamer272_to_kimodo273(source, motion_rep)
                saved_vs_recomputed_max = max(
                    saved_vs_recomputed_max,
                    float(np.max(np.abs(saved.astype(np.float64) - recomputed.astype(np.float64)))),
                )
                recovered = recover_272(source)
                with torch.no_grad():
                    decoded = motion_rep.inverse(
                        torch.from_numpy(saved[None].astype(np.float32)),
                        is_normalized=False,
                        posed_joints_from="rotations",
                    )
                local_rot = decoded["local_rot_mats"][0].cpu().numpy()
                root = decoded["root_positions"][0].cpu().numpy()
                positions = decoded["posed_joints"][0].cpu().numpy()
                source_rot_vs_inverse_max = max(
                    source_rot_vs_inverse_max,
                    float(np.max(np.abs(local_rot - recovered.rotations_matrix))),
                )
                root_error_max = max(
                    root_error_max, float(np.max(np.abs(root - recovered.translation)))
                )
                position_error = np.linalg.norm(positions - recovered.positions, axis=-1)
                position_error_sum += float(position_error.sum())
                position_error_count += int(position_error.size)
                position_error_max = max(position_error_max, float(position_error.max()))
                parts = Path(relative_text).parts
                group_counts["/".join(parts[:2])] += 1
                rows_checked += 1
            except Exception as exc:  # noqa: BLE001
                failures.append({"relative_path": relative_text, "error": repr(exc)})

    passed = (
        not failures
        and saved_vs_recomputed_max == 0.0
        and source_rot_vs_inverse_max <= 2e-6
        and root_error_max <= 2e-6
    )
    return {
        "schema": "motionmillion272_to_kimodo273_semantic_audit_v1",
        "status": "pass" if passed else "fail",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "kimodo_root": str(kimodo_root.expanduser().resolve()),
        "joint_names": list(skeleton.bone_order_names),
        "files_checked": rows_checked,
        "failures": failures,
        "saved_vs_recomputed_abs_err_max": saved_vs_recomputed_max,
        "source_local_rot_vs_kimodo_inverse_abs_err_max": source_rot_vs_inverse_max,
        "source_root_vs_kimodo_inverse_abs_err_max": root_error_max,
        "source_positions_vs_kimodo_fk_mpjpe_m": position_error_sum
        / max(position_error_count, 1),
        "source_positions_vs_kimodo_fk_joint_error_max_m": position_error_max,
        "sample_group_counts": dict(sorted(group_counts.items())),
        "coordinate_contract": {
            "up": "Y+",
            "ground": "XZ",
            "forward_at_zero_heading": "+Z",
            "units": "meters",
            "canonicalize": False,
            "rest_pose": "official Kimodo SMPLXSkeleton22 neutral template",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--num-shards", type=int, default=128)
    parser.add_argument("--samples-per-shard", type=int, default=3)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--write-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = semantic_audit(
        source_root=args.source_root,
        output_root=args.output_root,
        num_shards=args.num_shards,
        samples_per_shard=args.samples_per_shard,
        kimodo_root=args.kimodo_root,
    )
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
