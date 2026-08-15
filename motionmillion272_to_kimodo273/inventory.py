"""Build a deterministic, sharded inventory of the physical MotionMillion 272 tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


DEFAULT_MOTIONMILLION_ROOT = Path("/mnt/afs/MotionMillion")
DEFAULT_SOURCE_ROOT = DEFAULT_MOTIONMILLION_ROOT / "motion_272rpr"
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22"
)
PROCESSING_ORDER = "source_group_rotated_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_ids(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def _iter_npy_relative_paths(root: Path):
    find_process = subprocess.Popen(
        ["find", str(root), "-type", "f", "-name", "*.npy", "-printf", "%P\\n"],
        stdout=subprocess.PIPE,
    )
    assert find_process.stdout is not None
    sort_environment = os.environ.copy()
    sort_environment["LC_ALL"] = "C"
    sort_process = subprocess.Popen(
        ["sort"],
        stdin=find_process.stdout,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1024 * 1024,
        env=sort_environment,
    )
    find_process.stdout.close()
    assert sort_process.stdout is not None
    try:
        for line in sort_process.stdout:
            yield Path(line.rstrip("\n"))
    finally:
        sort_process.stdout.close()
        sort_return_code = sort_process.wait()
        find_return_code = find_process.wait()
        if find_return_code != 0 or sort_return_code != 0:
            raise RuntimeError(
                "Inventory scan failed: "
                f"find={find_return_code}, sort={sort_return_code}"
            )


def _relative_group(relative_text: str) -> str:
    parts = Path(relative_text).parts
    return "/".join(parts[:2]) if len(parts) >= 2 else parts[0]


def _rotate_shard_group_blocks(
    shard_root: Path,
    *,
    num_shards: int,
    group_order: list[str],
) -> None:
    """Desynchronize source directories across concurrent shard workers."""
    if not group_order:
        raise ValueError("Cannot rotate shard rows without source groups")
    for shard_id in range(num_shards):
        path = shard_root / f"shard_{shard_id:05d}-of-{num_shards:05d}.tsv"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        grouped: dict[str, list[str]] = {}
        for line in lines:
            relative_text = line.split("\t", 1)[0]
            grouped.setdefault(_relative_group(relative_text), []).append(line)
        offset = shard_id % len(group_order)
        rotated_groups = group_order[offset:] + group_order[:offset]
        reordered = [line for group in rotated_groups for line in grouped.get(group, [])]
        if len(reordered) != len(lines):
            raise RuntimeError(f"Reordering lost inventory rows in {path}")
        temporary = path.with_name(f".{path.name}.reorder-{os.getpid()}")
        temporary.write_text("".join(reordered), encoding="utf-8")
        os.replace(temporary, path)


def reorder_existing_inventory(*, output_root: Path, num_shards: int) -> dict[str, object]:
    """Upgrade an existing round-robin inventory without rescanning 1.7M files."""
    output_root = output_root.expanduser().resolve()
    inventory_root = output_root / "_inventory"
    ready_path = inventory_root / "READY"
    summary_path = inventory_root / "inventory_summary.json"
    if not ready_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("A complete READY inventory is required for reordering")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary.get("num_shards", -1)) != num_shards:
        raise RuntimeError(
            f"Inventory has {summary.get('num_shards')} shards, requested {num_shards}"
        )
    if summary.get("processing_order") == PROCESSING_ORDER:
        return summary
    group_order = sorted(dict(summary.get("group_counts", {})))
    _rotate_shard_group_blocks(
        inventory_root / "shards",
        num_shards=num_shards,
        group_order=group_order,
    )
    summary["processing_order"] = PROCESSING_ORDER
    summary["processing_order_note"] = (
        "Rows remain exhaustive and deterministic; source-group blocks are rotated "
        "per shard to avoid concurrent workers contending on one output directory."
    )
    temporary = summary_path.with_name(f".{summary_path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, summary_path)
    return summary


def build_inventory(
    *,
    motionmillion_root: Path,
    source_root: Path,
    output_root: Path,
    num_shards: int,
    force: bool,
) -> dict[str, object]:
    motionmillion_root = motionmillion_root.expanduser().resolve()
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    inventory_root = output_root / "_inventory"
    ready_path = inventory_root / "READY"
    summary_path = inventory_root / "inventory_summary.json"
    if ready_path.is_file() and not force:
        if not summary_path.is_file():
            raise RuntimeError(f"READY exists but summary is missing: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {
            "schema": "motionmillion272_inventory_v1",
            "motionmillion_root": str(motionmillion_root),
            "source_root": str(source_root),
            "output_root": str(output_root),
            "num_shards": num_shards,
            "processing_order": PROCESSING_ORDER,
        }
        mismatches = {
            key: {"expected": value, "actual": summary.get(key)}
            for key, value in expected.items()
            if summary.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                "Existing inventory does not match this request; rebuild with --force: "
                + json.dumps(mismatches, sort_keys=True)
            )
        shard_root = inventory_root / "shards"
        missing_shards = [
            index
            for index in range(num_shards)
            if not (
                shard_root / f"shard_{index:05d}-of-{num_shards:05d}.tsv"
            ).is_file()
        ]
        if missing_shards:
            raise RuntimeError(
                f"READY inventory is missing {len(missing_shards)} shard files; "
                "rebuild with --force"
            )
        return summary
    if inventory_root.exists():
        if not force:
            raise FileExistsError(
                f"Partial inventory exists at {inventory_root}; pass --force to rebuild"
            )
        shutil.rmtree(inventory_root)
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if num_shards < 1:
        raise ValueError("num_shards must be positive")

    split_root = motionmillion_root / "split" / "version1" / "t2m_60_300"
    train_path = split_root / "train.txt"
    train_ids = _read_ids(train_path)
    inventory_root.mkdir(parents=True)
    shard_root = inventory_root / "shards"
    shard_root.mkdir()
    group_counts: Counter[str] = Counter()
    shard_counts = [0] * num_shards
    total_files = 0
    train_physical_matches = 0
    with ExitStack() as stack:
        shard_handles = [
            stack.enter_context(
                (shard_root / f"shard_{index:05d}-of-{num_shards:05d}.tsv").open(
                    "w", encoding="utf-8"
                )
            )
            for index in range(num_shards)
        ]
        for relative in _iter_npy_relative_paths(source_root):
            relative_text = relative.as_posix()
            motion_id = relative_text[:-4]
            in_train = int(motion_id in train_ids)
            row = f"{relative_text}\t{in_train}\n"
            shard_id = total_files % num_shards
            shard_handles[shard_id].write(row)
            shard_counts[shard_id] += 1
            parts = relative.parts
            group = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
            group_counts[group] += 1
            train_physical_matches += in_train
            total_files += 1

    group_order = sorted(group_counts)
    _rotate_shard_group_blocks(
        shard_root,
        num_shards=num_shards,
        group_order=group_order,
    )

    missing_train_ids = len(train_ids) - train_physical_matches
    summary: dict[str, object] = {
        "schema": "motionmillion272_inventory_v1",
        "motionmillion_root": str(motionmillion_root),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "num_shards": num_shards,
        "processing_order": PROCESSING_ORDER,
        "processing_order_note": (
            "Rows remain exhaustive and deterministic; source-group blocks are rotated "
            "per shard to avoid concurrent workers contending on one output directory."
        ),
        "files": total_files,
        "source_bytes": None,
        "source_bytes_note": "Skipped intentionally to avoid 1.7M extra stat calls on AFS.",
        "group_counts": dict(sorted(group_counts.items())),
        "shard_count_min": min(shard_counts),
        "shard_count_max": max(shard_counts),
        "t2m_60_300_train_ids": len(train_ids),
        "t2m_60_300_train_physical_matches": train_physical_matches,
        "t2m_60_300_train_missing": missing_train_ids,
        "train_split": str(train_path),
        "train_split_sha256": _sha256(train_path),
        "readme_sha256": _sha256(motionmillion_root / "README.md"),
        "all_files": None,
        "all_files_note": "Inventory is stored only in deterministic shard TSV files.",
        "shard_root": str(shard_root),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    ready_path.write_text("complete\n", encoding="ascii")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--motionmillion-root", type=Path, default=DEFAULT_MOTIONMILLION_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--num-shards", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--reorder-existing",
        action="store_true",
        help="Upgrade an existing READY inventory to the source-group-rotated order",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.reorder_existing:
        if args.force:
            raise ValueError("--reorder-existing and --force are mutually exclusive")
        summary = reorder_existing_inventory(
            output_root=args.output_root,
            num_shards=args.num_shards,
        )
    else:
        summary = build_inventory(
            motionmillion_root=args.motionmillion_root,
            source_root=args.source_root,
            output_root=args.output_root,
            num_shards=args.num_shards,
            force=args.force,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
