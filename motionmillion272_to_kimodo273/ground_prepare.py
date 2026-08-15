"""Prepare metadata for the corrected target-grounded Kimodo273 pass."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .grounding import DEFAULT_GROUNDED_OUTPUT_ROOT, GROUND_POLICY
from .inventory import DEFAULT_OUTPUT_ROOT


def prepare_ground_pass(
    *, raw_root: Path,
    output_root: Path,
    num_shards: int,
) -> dict[str, object]:
    raw_root = raw_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if raw_root == output_root:
        raise ValueError("Grounded output must not overwrite the raw intermediate")
    raw_summary_path = raw_root / "conversion_summary.json"
    if not raw_summary_path.is_file():
        raise FileNotFoundError(
            f"Raw conversion is not aggregated yet: {raw_summary_path}"
        )
    raw_summary = json.loads(raw_summary_path.read_text(encoding="utf-8"))
    if int(raw_summary.get("files_failed", -1)) != 0:
        raise RuntimeError("Raw conversion has unresolved failures")
    if int(raw_summary.get("num_shards", -1)) != num_shards:
        raise ValueError(
            f"Raw conversion used {raw_summary.get('num_shards')} shards, not {num_shards}"
        )

    source_inventory = raw_root / "_inventory"
    target_inventory = output_root / "_inventory"
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_inventory, target_inventory, dirs_exist_ok=True)
    inventory_summary_path = target_inventory / "inventory_summary.json"
    inventory_summary = json.loads(
        inventory_summary_path.read_text(encoding="utf-8")
    )
    inventory_summary.update(
        {
            "schema": "motionmillion_kimodo273_ground_inventory_v1",
            "raw_inventory_files": int(inventory_summary["files"]),
            "files": int(raw_summary["files_successful"]),
            "raw_root": str(raw_root),
            "output_root": str(output_root),
            "ground_policy": GROUND_POLICY,
            "inventory_note": (
                "Ground shards read successful rows from raw per-shard manifests; "
                "copied 272 inventory TSVs are provenance only."
            ),
        }
    )
    inventory_summary_path.write_text(
        json.dumps(inventory_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    payload: dict[str, object] = {
        "schema": "motionmillion_kimodo273_ground_prepare_v1",
        "status": "ready",
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "ground_policy": GROUND_POLICY,
        "num_shards": num_shards,
        "files": int(raw_summary["files_successful"]),
        "source_rejections": int(raw_summary["files_source_rejected"]),
    }
    staging = output_root / "_conversion"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "ground_prepare.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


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
            prepare_ground_pass(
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
