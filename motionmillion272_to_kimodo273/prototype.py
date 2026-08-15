"""Cross-source prototype conversion, regression checks, and visual QA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .convert_core import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep, motionstreamer272_to_kimodo273
from .geometry272 import recover_272, root_forward_from_rotations
from .visualize import render_compare


DEFAULT_MOTIONMILLION_ROOT = Path("/mnt/afs/MotionMillion")
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_prototype"
)

PROTOTYPE_PATHS = [
    "MotionGV/folder1/084407.npy",
    "Mirror_MotionGV/folder0/011870.npy",
    "MotionLLAMA/interhuman/standard_smplx/3027/P2.npy",
    "MotionLLAMA/interx/standard_smplx/G022T003A018R019/P2.npy",
    "MotionLLAMA/aist/standard_smplx/gJB_sBM_cAll_d09_mJB5_ch01.npy",
    "MotionUnion/humanml/M011875_0.npy",
    "Mirror_MotionUnion/humanml/M011875_0.npy",
    "MotionUnion/CombatMotion_seperate/CMP006387_2.npy",
    "BABEL/new_joint_vecs_prefix/000000.npy",
    "Mirror_BABEL/new_joint_vecs_prefix/000000.npy",
    "PhantomDanceDatav1.1/smpl_params/000_0_300.npy",
    "Mirror_PhantomDanceDatav1.1/smpl_params/000_0_300.npy",
]

VISUAL_INDICES = [0, 1, 2, 3, 5, 8, 10]


def run_prototype(
    *,
    motionmillion_root: Path,
    output_root: Path,
    kimodo_root: Path,
    render: bool,
) -> dict[str, object]:
    source_root = motionmillion_root.expanduser().resolve() / "motion_272rpr"
    output_root = output_root.expanduser().resolve()
    data_root = output_root / "data"
    visual_root = output_root / "visual"
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=30)
    rows: list[dict[str, object]] = []

    for index, relative_text in enumerate(PROTOTYPE_PATHS):
        source_path = source_root / relative_text
        source = np.load(source_path)
        recovered = recover_272(source)
        output, info, components = motionstreamer272_to_kimodo273(
            source, motion_rep, return_components=True
        )
        target_path = data_root / relative_text
        target_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(target_path, output)
        kimodo_positions = components["global_joints_positions"]
        position_error = np.linalg.norm(kimodo_positions - recovered.positions, axis=-1)
        source_forward = root_forward_from_rotations(recovered.rotations_matrix)
        source_up = recovered.rotations_matrix[:, 0] @ np.asarray([0.0, 1.0, 0.0])
        hip_across = recovered.positions[:, 2] - recovered.positions[:, 1]
        source_hip_heading = np.stack(
            [hip_across[:, 2], np.zeros(len(hip_across)), -hip_across[:, 0]], axis=-1
        )
        source_hip_heading /= np.maximum(
            np.linalg.norm(source_hip_heading, axis=-1, keepdims=True), 1e-8
        )
        kimodo_heading = output[:, 3:5]
        kimodo_forward = np.stack(
            [kimodo_heading[:, 1], np.zeros(len(kimodo_heading)), kimodo_heading[:, 0]],
            axis=-1,
        )
        horizontal_source = source_forward.copy()
        horizontal_source[:, 1] = 0.0
        horizontal_source /= np.maximum(
            np.linalg.norm(horizontal_source, axis=-1, keepdims=True), 1e-8
        )
        face_dot = np.sum(horizontal_source * kimodo_forward, axis=-1)
        hip_heading_dot = np.sum(source_hip_heading * kimodo_forward, axis=-1)
        row = {
            "relative_path": relative_text,
            "frames": int(source.shape[0]),
            "input_dtype": str(source.dtype),
            "output_dtype": str(output.dtype),
            "source_min_y": float(recovered.positions[..., 1].min()),
            "kimodo_fk_min_y": float(kimodo_positions[..., 1].min()),
            "source_vs_kimodo_fk_mpjpe_m": float(position_error.mean()),
            "source_vs_kimodo_fk_p95_m": float(np.percentile(position_error, 95)),
            "source_root_vs_kimodo_root_abs_err_max": float(
                info["root_reconstruction_abs_err_max"]
            ),
            "source_root_forward_vs_kimodo_hip_heading_dot_mean": float(face_dot.mean()),
            "source_root_forward_vs_kimodo_hip_heading_dot_p01": float(
                np.percentile(face_dot, 1)
            ),
            "source_position_hip_heading_vs_kimodo_heading_dot_mean": float(
                hip_heading_dot.mean()
            ),
            "source_position_hip_heading_vs_kimodo_heading_dot_p01": float(
                np.percentile(hip_heading_dot, 1)
            ),
            "source_root_up_world_y_mean": float(source_up[:, 1].mean()),
            "source_root_forward_world_y_abs_mean": float(
                np.abs(source_forward[:, 1]).mean()
            ),
            **info,
        }
        rows.append(row)
        if render and index in VISUAL_INDICES:
            visual_path = visual_root / (relative_text.replace("/", "__")[:-4] + ".gif")
            render_compare(
                source272=source,
                kimodo273=output,
                output=visual_path,
                title=relative_text[:-4],
                kimodo_root=kimodo_root,
                source_fps=30,
                max_frames=120,
                stride=max(1, min(4, source.shape[0] // 40)),
                gif_fps=10,
            )

    regression = {
        "checked": False,
        "hy201_max_abs": None,
        "kimodo273_max_abs": None,
        "kimodo273_array_equal": None,
    }
    reference = Path(
        "/mnt/afs/mogo_base/datasets/HumanML3D/kimodo273_from_hy201_smplx22/motion_data/M011875.npy"
    )
    candidate = data_root / "MotionUnion/humanml/M011875_0.npy"
    if reference.is_file() and candidate.is_file():
        expected = np.load(reference)
        actual = np.load(candidate)
        regression.update(
            {
                "checked": True,
                "kimodo273_max_abs": float(np.max(np.abs(expected - actual))),
                "kimodo273_array_equal": bool(np.array_equal(expected, actual)),
            }
        )
    summary = {
        "schema": "motionmillion272_to_kimodo273_prototype_v1",
        "motionmillion_root": str(motionmillion_root.expanduser().resolve()),
        "output_root": str(output_root),
        "kimodo_root": str(kimodo_root.expanduser().resolve()),
        "files": len(rows),
        "fps": 30,
        "coordinate_system": "right-handed, Y-up, XZ ground, meters",
        "rows": rows,
        "humanml3d_archive_regression": regression,
    }
    (output_root / "prototype_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--motionmillion-root", type=Path, default=DEFAULT_MOTIONMILLION_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--no-render", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_prototype(
        motionmillion_root=args.motionmillion_root,
        output_root=args.output_root,
        kimodo_root=args.kimodo_root,
        render=not args.no_render,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
