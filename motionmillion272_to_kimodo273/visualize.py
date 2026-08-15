"""Render MotionStreamer272 and Kimodo273 using each representation's own rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .convert_core import (
    DEFAULT_KIMODO_ROOT,
    K_FOOT_CONTACT_SLICE,
    K_SMOOTH_ROOT_SLICE,
    kimodo_heading_forward,
    load_kimodo_motion_rep,
    motionstreamer272_to_kimodo273,
)
from .geometry272 import SMPLX22_PARENTS, recover_272, root_forward_from_rotations


def _bounds(points: list[np.ndarray], pad: float = 0.25):
    flat = np.concatenate([point.reshape(-1, 3) for point in points if point.size], axis=0)
    flat = np.concatenate([flat, np.zeros((1, 3))], axis=0)
    minimum = flat.min(axis=0)
    maximum = flat.max(axis=0)
    center = (minimum + maximum) / 2.0
    radius = max(float(np.max(maximum - minimum)) / 2.0 + pad, 1.0)
    return (
        center[0] - radius,
        center[0] + radius,
        min(0.0, center[1] - radius),
        center[1] + radius,
        center[2] - radius,
        center[2] + radius,
    )


def _ground_axes(ax, limits) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = limits
    for x in np.linspace(xmin, xmax, 9):
        ax.plot([x, x], [zmin, zmax], [0, 0], color="#cbd5e1", linewidth=0.5)
    for z in np.linspace(zmin, zmax, 9):
        ax.plot([xmin, xmax], [z, z], [0, 0], color="#cbd5e1", linewidth=0.5)
    length = max((xmax - xmin) * 0.15, 0.3)
    ax.quiver(0, 0, 0, length, 0, 0, color="#dc2626", linewidth=2.2)
    ax.quiver(0, 0, 0, 0, length, 0, color="#2563eb", linewidth=2.2)
    ax.quiver(0, 0, 0, 0, 0, length, color="#16a34a", linewidth=2.2)
    ax.text(length * 1.08, 0, 0, "+X", color="#dc2626")
    ax.text(0, length * 1.08, 0, "+Z", color="#2563eb")
    ax.text(0, 0, length * 1.08, "+Y", color="#16a34a")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.view_init(elev=21, azim=-65)


def _skeleton(ax, joints, parents, color, label) -> None:
    ax.scatter(joints[:, 0], joints[:, 2], joints[:, 1], s=12, c=color, depthshade=False)
    first = True
    for child, parent in enumerate(parents):
        if parent < 0:
            continue
        segment = joints[[parent, child]]
        ax.plot(
            segment[:, 0],
            segment[:, 2],
            segment[:, 1],
            color=color,
            linewidth=2.0,
            label=label if first else None,
        )
        first = False


def _trajectory(ax, roots, color, label) -> None:
    if len(roots) > 1:
        ax.plot(
            roots[:, 0], roots[:, 2], roots[:, 1], color=color, linewidth=1.5, label=label
        )


def _face(ax, root, direction, color, text) -> None:
    direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
    ax.quiver(
        root[0],
        root[2],
        root[1],
        direction[0] * 0.45,
        direction[2] * 0.45,
        direction[1] * 0.45,
        color=color,
        linewidth=3.0,
    )
    ax.text(root[0], root[2], root[1] + 0.12, text, color=color)


def render_compare(
    *,
    source272: np.ndarray,
    kimodo273: np.ndarray,
    output: Path,
    title: str,
    kimodo_root: Path,
    source_fps: int,
    max_frames: int,
    stride: int,
    gif_fps: int,
) -> None:
    skeleton, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=source_fps)
    source = recover_272(source272)
    source_forward = root_forward_from_rotations(source.rotations_matrix)
    hip_across = source.positions[:, 2] - source.positions[:, 1]
    source_hip_heading = np.stack(
        [hip_across[:, 2], np.zeros(len(hip_across)), -hip_across[:, 0]], axis=-1
    )
    source_hip_heading /= np.maximum(
        np.linalg.norm(source_hip_heading, axis=-1, keepdims=True), 1e-8
    )
    with torch.no_grad():
        decoded = motion_rep.inverse(
            torch.from_numpy(kimodo273[None].astype(np.float32)),
            is_normalized=False,
            posed_joints_from="rotations",
        )
    kimodo_joints = decoded["posed_joints"][0].cpu().numpy()
    kimodo_roots = decoded["root_positions"][0].cpu().numpy()
    smooth_roots = kimodo273[:, K_SMOOTH_ROOT_SLICE]
    kimodo_forward = kimodo_heading_forward(kimodo273)
    kimodo_parents = np.asarray(skeleton.joint_parents.cpu(), dtype=np.int64)
    contacts = kimodo273[:, K_FOOT_CONTACT_SLICE]
    frame_count = min(len(source.positions), len(kimodo_joints), max_frames)
    frames = list(range(0, frame_count, max(1, stride)))
    limits = _bounds(
        [
            source.positions[frames],
            source.translation[:frame_count],
            kimodo_joints[frames],
            kimodo_roots[:frame_count],
            smooth_roots[:frame_count],
        ]
    )

    images = []
    for frame in frames:
        figure = plt.figure(figsize=(18, 8), dpi=140)
        left = figure.add_subplot(121, projection="3d")
        right = figure.add_subplot(122, projection="3d")
        for axis in (left, right):
            _ground_axes(axis, limits)

        _skeleton(left, source.positions[frame], SMPLX22_PARENTS, "#d9480f", "272 positions")
        _trajectory(left, source.translation[: frame + 1], "#7c3aed", "integrated root")
        _face(left, source.translation[frame], source_forward[frame], "#111827", "root +Z")
        _face(
            left,
            source.translation[frame],
            source_hip_heading[frame],
            "#0891b2",
            "joint heading",
        )
        left.set_title("MotionStreamer272 rules: position recovery + integrated root")

        _skeleton(right, kimodo_joints[frame], kimodo_parents, "#1d4ed8", "Kimodo FK")
        _trajectory(right, kimodo_roots[: frame + 1], "#7c3aed", "decoded root")
        _trajectory(right, smooth_roots[: frame + 1], "#16a34a", "smooth root")
        _face(right, kimodo_roots[frame], kimodo_forward[frame], "#111827", "hip heading")
        bits = "".join("1" if value > 0.5 else "0" for value in contacts[frame])
        right.text2D(
            0.02,
            0.96,
            f"contacts [Lankle,Lfoot,Rankle,Rfoot]={bits}",
            transform=right.transAxes,
        )
        right.set_title("Kimodo273 rules: official inverse + SMPLX22 FK")

        for axis in (left, right):
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                unique = dict(zip(labels, handles))
                axis.legend(unique.values(), unique.keys(), loc="upper right", fontsize=8)
        figure.suptitle(f"{title} | frame {frame + 1}/{frame_count}")
        figure.tight_layout()
        figure.canvas.draw()
        images.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, images, duration=1.0 / gif_fps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-272", type=Path, required=True)
    parser.add_argument("--input-kimodo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--source-fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--gif-fps", type=int, default=10)
    parser.add_argument("--title", default="MotionMillion 272 to Kimodo273")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = np.load(args.input_272)
    if args.input_kimodo is None:
        _, motion_rep = load_kimodo_motion_rep(args.kimodo_root, fps=args.source_fps)
        kimodo, _ = motionstreamer272_to_kimodo273(source, motion_rep)
    else:
        kimodo = np.load(args.input_kimodo)
    render_compare(
        source272=source,
        kimodo273=kimodo,
        output=args.output,
        title=args.title,
        kimodo_root=args.kimodo_root,
        source_fps=args.source_fps,
        max_frames=args.max_frames,
        stride=args.stride,
        gif_fps=args.gif_fps,
    )
    print(f"[ok] wrote {args.output}")


if __name__ == "__main__":
    main()
