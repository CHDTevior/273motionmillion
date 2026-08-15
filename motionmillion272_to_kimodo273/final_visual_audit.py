"""Render cross-source and numeric-outlier QA from the final grounded corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .convert_core import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep
from .grounding import DEFAULT_GROUNDED_OUTPUT_ROOT, decode_kimodo_fk_positions
from .inventory import DEFAULT_SOURCE_ROOT
from .prototype import PROTOTYPE_PATHS
from .visualize import render_compare


DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_final_visual_qa"
)


def _selected_paths(final_root: Path, outliers_per_metric: int) -> list[str]:
    selected = list(PROTOTYPE_PATHS)
    summary_path = final_root / "conversion_summary.json"
    if summary_path.is_file() and outliers_per_metric > 0:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for rows in dict(summary.get("top_clip_metrics", {})).values():
            selected.extend(
                str(row["relative_path"])
                for row in rows[:outliers_per_metric]
            )
    return list(dict.fromkeys(selected))


def render_final_audit(
    *,
    source_root: Path,
    final_root: Path,
    output_root: Path,
    kimodo_root: Path,
    outliers_per_metric: int,
) -> dict[str, object]:
    source_root = source_root.expanduser().resolve()
    final_root = final_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=30)
    rows: list[dict[str, object]] = []

    for relative_path in _selected_paths(final_root, outliers_per_metric):
        source_path = source_root / relative_path
        final_path = final_root / "motions" / relative_path
        if not source_path.is_file() or not final_path.is_file():
            rows.append(
                {
                    "relative_path": relative_path,
                    "status": "missing",
                    "source_exists": source_path.is_file(),
                    "final_exists": final_path.is_file(),
                }
            )
            continue
        source = np.load(source_path, allow_pickle=False)
        final = np.load(final_path, allow_pickle=False)
        joints, _ = decode_kimodo_fk_positions(final, motion_rep)
        gif_path = output_root / "gifs" / (
            relative_path.replace("/", "__")[:-4] + "__272_vs_grounded273.gif"
        )
        render_compare(
            source272=source,
            kimodo273=final,
            output=gif_path,
            title=f"{relative_path[:-4]} | source272 vs final grounded273",
            kimodo_root=kimodo_root,
            source_fps=30,
            max_frames=120,
            stride=max(1, min(4, len(source) // 40)),
            gif_fps=10,
        )
        rows.append(
            {
                "relative_path": relative_path,
                "status": "rendered",
                "frames": int(len(final)),
                "final_dtype": str(final.dtype),
                "final_abs_max": float(np.max(np.abs(final))),
                "final_fk_min_y_m": float(joints[..., 1].min()),
                "gif": str(gif_path),
            }
        )

    summary: dict[str, object] = {
        "schema": "motionmillion272_to_kimodo273_final_visual_qa_v1",
        "source_root": str(source_root),
        "final_root": str(final_root),
        "output_root": str(output_root),
        "coordinate_system": "right-handed, Y-up, XZ ground, meters",
        "render_contract": (
            "left=MotionStreamer272 position recovery/integrated root; "
            "right=Kimodo inverse/SMPLX22 FK; both show Y=0 ground, XYZ, "
            "root trajectory, and facing/heading"
        ),
        "requested": len(rows),
        "rendered": sum(row["status"] == "rendered" for row in rows),
        "missing": sum(row["status"] == "missing" for row in rows),
        "rows": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "visual_audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--final-root", type=Path, default=DEFAULT_GROUNDED_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--outliers-per-metric", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = render_final_audit(
        source_root=args.source_root,
        final_root=args.final_root,
        output_root=args.output_root,
        kimodo_root=args.kimodo_root,
        outliers_per_metric=args.outliers_per_metric,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if int(summary["missing"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
