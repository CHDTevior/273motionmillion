"""Build split files that reference only successfully converted motions."""

from __future__ import annotations

import shutil
from pathlib import Path


def copy_filtered_splits(
    source_root: Path,
    target_root: Path,
    successful_ids: set[str],
) -> dict[str, dict[str, int]]:
    """Copy text splits while removing IDs absent from the successful manifest.

    MotionMillion's cached ``*.npz`` split indexes encode offsets into the source
    representation and are invalid after filtering, so only canonical ``*.txt``
    files are rebuilt.
    """
    source_root = source_root.expanduser().resolve()
    target_root = target_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if target_root.exists():
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True)

    report: dict[str, dict[str, int]] = {}
    split_paths = sorted(
        path
        for path in source_root.rglob("*.txt")
        if " copy.txt" not in path.name
    )
    if not split_paths:
        raise RuntimeError(f"No canonical text splits found under {source_root}")

    for source_path in split_paths:
        relative = source_path.relative_to(source_root)
        target_path = target_root / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        source_entries = 0
        kept_entries = 0
        with source_path.open("r", encoding="utf-8") as source, target_path.open(
            "w", encoding="utf-8"
        ) as target:
            for line in source:
                motion_id = line.strip()
                if not motion_id:
                    continue
                source_entries += 1
                if motion_id in successful_ids:
                    target.write(motion_id + "\n")
                    kept_entries += 1
        report[relative.as_posix()] = {
            "source_entries": source_entries,
            "kept_entries": kept_entries,
            "filtered_entries": source_entries - kept_entries,
        }
    return report
