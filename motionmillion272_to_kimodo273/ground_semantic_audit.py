"""Independent sampled recomputation audit for final target-grounded data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .convert_core import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep
from .ground_shard import _protected_channel_error, _vertical_shift_error
from .grounding import (
    DEFAULT_GROUNDED_OUTPUT_ROOT,
    GROUND_POLICY,
    ground_kimodo273_global_min_y,
)
from .inventory import DEFAULT_OUTPUT_ROOT


def _sample_rows(path: Path, count: int) -> list[dict[str, object]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) <= count:
        return rows
    indices = np.linspace(0, len(rows) - 1, num=count, dtype=np.int64)
    return [rows[int(index)] for index in indices]


def audit_grounded(
    *,
    raw_root: Path,
    output_root: Path,
    kimodo_root: Path,
    num_shards: int,
    samples_per_shard: int,
) -> dict[str, object]:
    raw_root = raw_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=30)
    rows: list[dict[str, object]] = []
    exact = 0
    max_recompute_error = 0.0
    max_floor_error = 0.0
    max_protected_error = 0.0
    max_vertical_error = 0.0
    max_fk_error = 0.0
    max_root_fk_error = 0.0

    for shard_id in range(num_shards):
        manifest = (
            output_root
            / "_conversion"
            / "shards"
            / f"shard_{shard_id:05d}-of-{num_shards:05d}"
            / "manifest.jsonl"
        )
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        for row in _sample_rows(manifest, samples_per_shard):
            relative_path = str(row["relative_path"])
            raw = np.load(raw_root / "motions" / relative_path, allow_pickle=False)
            saved = np.load(output_root / "motions" / relative_path, allow_pickle=False)
            recomputed, info = ground_kimodo273_global_min_y(
                raw, motion_rep, verify_fk=True
            )
            if saved.shape != raw.shape or saved.dtype != np.float32:
                raise RuntimeError(
                    f"Invalid saved output {relative_path}: {saved.shape} {saved.dtype}"
                )
            recompute_error = float(np.max(np.abs(saved - recomputed)))
            is_exact = bool(np.array_equal(saved, recomputed))
            protected_error = _protected_channel_error(raw, saved)
            vertical_error = _vertical_shift_error(
                raw, saved, float(info["delta_y_m"])
            )
            floor_error = abs(float(info["fk_min_y_after_m"]))
            exact += int(is_exact)
            max_recompute_error = max(max_recompute_error, recompute_error)
            max_floor_error = max(max_floor_error, floor_error)
            max_protected_error = max(max_protected_error, protected_error)
            max_vertical_error = max(max_vertical_error, vertical_error)
            max_fk_error = max(
                max_fk_error, float(info["fk_constant_shift_abs_err_max_m"])
            )
            max_root_fk_error = max(
                max_root_fk_error,
                float(info["root_constant_shift_abs_err_max_m"]),
            )
            rows.append(
                {
                    "shard_id": shard_id,
                    "relative_path": relative_path,
                    "frames": len(saved),
                    "array_equal_recomputation": is_exact,
                    "recompute_abs_err_max": recompute_error,
                    "delta_y_m": float(info["delta_y_m"]),
                    "floor_abs_err_m": floor_error,
                    "protected_channel_abs_err_max": protected_error,
                    "vertical_shift_abs_err_max_m": vertical_error,
                    "contact_values_changed": int(info["contact_values_changed"]),
                }
            )

    passed = (
        exact == len(rows)
        and max_floor_error <= 2e-6
        and max_protected_error == 0.0
        and max_vertical_error <= 2e-6
        and max_fk_error <= 2e-6
        and max_root_fk_error <= 2e-6
    )
    return {
        "schema": "motionmillion_kimodo273_ground_semantic_audit_v1",
        "status": "pass" if passed else "fail",
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "ground_policy": GROUND_POLICY,
        "num_shards": num_shards,
        "samples_per_shard": samples_per_shard,
        "samples": len(rows),
        "array_equal_recomputations": exact,
        "recompute_abs_err_max": max_recompute_error,
        "floor_abs_err_max_m": max_floor_error,
        "protected_channel_abs_err_max": max_protected_error,
        "vertical_shift_abs_err_max_m": max_vertical_error,
        "fk_constant_shift_abs_err_max_m": max_fk_error,
        "root_constant_shift_abs_err_max_m": max_root_fk_error,
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_GROUNDED_OUTPUT_ROOT)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--num-shards", type=int, default=128)
    parser.add_argument("--samples-per-shard", type=int, default=3)
    parser.add_argument("--write-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = audit_grounded(
        raw_root=args.raw_root,
        output_root=args.output_root,
        kimodo_root=args.kimodo_root,
        num_shards=args.num_shards,
        samples_per_shard=args.samples_per_shard,
    )
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
