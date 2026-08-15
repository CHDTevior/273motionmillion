"""Compare defensible clip-constant Y retargeting policies across sources."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .convert_core import (
    DEFAULT_KIMODO_ROOT,
    K_FOOT_CONTACT_SLICE,
    K_VELOCITY_SLICE,
    load_kimodo_motion_rep,
    motionstreamer272_to_kimodo273,
)
from .geometry272 import recover_272
from .grounding import decode_kimodo_fk_positions, shift_kimodo273_y
from .inventory import DEFAULT_MOTIONMILLION_ROOT
from .prototype import PROTOTYPE_PATHS
from .visualize import render_compare


DEFAULT_INVENTORY_ROOT = Path(
    "/mnt/afs/mogo_base/datasets/MotionMillion/"
    "kimodo273_from_motionstreamer272_smplx22/_inventory"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs/UMO_debug/eval_runs/"
    "motionmillion272_to_kimodo273_ground_policy_audit"
)
ANCHORS = [
    "MotionGV/folder1/081708.npy",
    "MotionUnion/humanml/M001670_0.npy",
]
VISUAL_POLICIES = {
    "raw_source_root_y",
    "target_global_min_zero",
    "source_support_median_match",
}


def _source_group(relative_path: str) -> str:
    parts = Path(relative_path).parts
    if len(parts) < 2:
        return parts[0]
    if parts[0] in {"MotionGV", "Mirror_MotionGV"}:
        return "/".join(parts[:2])
    if parts[0] in {"BABEL", "Mirror_BABEL", "PhantomDanceDatav1.1", "Mirror_PhantomDanceDatav1.1"}:
        return "/".join(parts[:2])
    return "/".join(parts[:2])


def select_cross_source_paths(
    inventory_root: Path, samples_per_group: int = 1
) -> list[str]:
    """Take evenly spaced deterministic clips from every physical source group."""
    if samples_per_group < 1:
        raise ValueError("samples_per_group must be positive")
    grouped: dict[str, list[str]] = defaultdict(list)
    shard_root = inventory_root / "shards"
    for inventory_path in sorted(shard_root.glob("shard_*-of-*.tsv")):
        with inventory_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                relative_path = line.split("\t", 1)[0]
                group = _source_group(relative_path)
                grouped[group].append(relative_path)
    paths: set[str] = set()
    for group_paths in grouped.values():
        group_paths.sort()
        count = min(samples_per_group, len(group_paths))
        indices = np.linspace(0, len(group_paths) - 1, count, dtype=np.int64)
        paths.update(group_paths[int(index)] for index in indices)
    paths.update(PROTOTYPE_PATHS)
    paths.update(ANCHORS)
    return sorted(paths)


def _positions_velocity_contacts(
    positions: np.ndarray,
    motion_rep: Any,
) -> tuple[np.ndarray, np.ndarray]:
    from kimodo.motion_rep.feature_utils import compute_vel_xyz
    from kimodo.motion_rep.feet import foot_detect_from_pos_and_vel

    tensor = torch.from_numpy(positions.astype(np.float32))[None]
    lengths = torch.tensor([len(positions)], dtype=torch.long)
    with torch.no_grad():
        if len(positions) < 2:
            velocity = torch.zeros_like(tensor)
        else:
            velocity = compute_vel_xyz(tensor, motion_rep.fps, lengths=lengths)
        contacts = foot_detect_from_pos_and_vel(
            tensor, velocity, motion_rep.skeleton, 0.15, 0.10
        )
    return velocity[0].numpy(), contacts[0].numpy()


def _contact_scores(reference: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    ref = reference > 0.5
    pred = predicted > 0.5
    tp = int(np.count_nonzero(ref & pred))
    fp = int(np.count_nonzero(~ref & pred))
    fn = int(np.count_nonzero(ref & ~pred))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "contact_precision": precision,
        "contact_recall": recall,
        "contact_f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
    }


def _policy_metrics(
    features: np.ndarray,
    delta_y: float,
    source_positions: np.ndarray,
    source_contacts: np.ndarray,
    motion_rep: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    shifted, shift_info = shift_kimodo273_y(features, delta_y, motion_rep)
    target_positions, _ = decode_kimodo_fk_positions(shifted, motion_rep)
    feet = list(motion_rep.skeleton.left_foot_joint_idx[:2]) + list(
        motion_rep.skeleton.right_foot_joint_idx[:2]
    )
    source_foot_y = source_positions[:, feet, 1]
    target_foot_y = target_positions[:, feet, 1]
    support = source_contacts > 0.5
    support_error = target_foot_y[support] - source_foot_y[support]
    support_heights = target_foot_y[support]
    contacts = shifted[:, K_FOOT_CONTACT_SLICE]
    metrics: dict[str, float] = {
        "delta_y_m": float(delta_y),
        "target_min_y_m": float(target_positions[..., 1].min()),
        "target_joint_values_lt_minus_1cm": float(
            np.count_nonzero(target_positions[..., 1] < -0.01)
        ),
        "target_joint_values_lt_minus_5cm": float(
            np.count_nonzero(target_positions[..., 1] < -0.05)
        ),
        "target_joint_values_lt_minus_10cm": float(
            np.count_nonzero(target_positions[..., 1] < -0.10)
        ),
        "source_support_values": float(np.count_nonzero(support)),
        "support_height_gt_10cm": float(np.count_nonzero(support_heights > 0.10)),
        "support_y_match_mae_m": float(
            np.mean(np.abs(support_error)) if support_error.size else np.nan
        ),
        "support_y_match_p95_m": float(
            np.percentile(np.abs(support_error), 95) if support_error.size else np.nan
        ),
        "contact_values_changed": float(shift_info["contact_values_changed"]),
        **_contact_scores(source_contacts, contacts),
    }
    return shifted, metrics


def audit(
    *,
    motionmillion_root: Path,
    inventory_root: Path,
    output_root: Path,
    kimodo_root: Path,
    render_count: int,
    samples_per_group: int,
) -> dict[str, object]:
    source_root = motionmillion_root.expanduser().resolve() / "motion_272rpr"
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=30)
    selected_paths = select_cross_source_paths(inventory_root, samples_per_group)
    rows: list[dict[str, object]] = []
    policy_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    visual_candidates: list[tuple[float, str, np.ndarray, dict[str, np.ndarray]]] = []

    for relative_path in selected_paths:
        source_path = source_root / relative_path
        try:
            source = np.load(source_path, allow_pickle=False)
            recovered = recover_272(source)
            raw, _ = motionstreamer272_to_kimodo273(source, motion_rep)
        except (OSError, ValueError, RuntimeError) as exc:
            rows.append({"relative_path": relative_path, "error": repr(exc)})
            continue

        source_velocity, source_contacts = _positions_velocity_contacts(
            recovered.positions, motion_rep
        )
        raw_positions, _ = decode_kimodo_fk_positions(raw, motion_rep)
        feet = list(motion_rep.skeleton.left_foot_joint_idx[:2]) + list(
            motion_rep.skeleton.right_foot_joint_idx[:2]
        )
        support = source_contacts > 0.5
        source_foot_y = recovered.positions[:, feet, 1]
        raw_foot_y = raw_positions[:, feet, 1]
        if np.any(support):
            support_match_delta = float(
                np.median((source_foot_y - raw_foot_y)[support])
            )
            support_min_delta = float(-np.min(raw_foot_y[support]))
            support_fallback = False
        else:
            support_match_delta = float(-raw_positions[..., 1].min())
            support_min_delta = support_match_delta
            support_fallback = True
        del source_velocity
        policies = {
            "raw_source_root_y": 0.0,
            "target_global_min_zero": float(-raw_positions[..., 1].min()),
            "source_support_median_match": support_match_delta,
            "source_support_median_with_floor_guard": max(
                support_match_delta, float(-raw_positions[..., 1].min())
            ),
            "source_support_target_min_zero": support_min_delta,
        }
        rendered: dict[str, np.ndarray] = {}
        metrics_by_policy: dict[str, dict[str, float]] = {}
        for policy, delta in policies.items():
            shifted, metrics = _policy_metrics(
                raw,
                delta,
                recovered.positions,
                source_contacts,
                motion_rep,
            )
            rendered[policy] = shifted
            metrics_by_policy[policy] = metrics
            for key, value in metrics.items():
                if np.isfinite(value):
                    policy_values[policy][key].append(float(value))
        row: dict[str, object] = {
            "relative_path": relative_path,
            "frames": int(len(source)),
            "source_min_y_m": float(recovered.positions[..., 1].min()),
            "source_support_values": int(np.count_nonzero(support)),
            "support_policy_fallback": support_fallback,
            "policies": metrics_by_policy,
        }
        rows.append(row)
        severity = abs(float(raw_positions[..., 1].min()))
        if relative_path in ANCHORS:
            severity += 10.0
        visual_candidates.append((severity, relative_path, source, rendered))

    aggregate: dict[str, dict[str, float]] = {}
    for policy, values_by_metric in policy_values.items():
        aggregate[policy] = {}
        for key, values in values_by_metric.items():
            data = np.asarray(values, dtype=np.float64)
            aggregate[policy][f"{key}_mean"] = float(data.mean())
            aggregate[policy][f"{key}_p95"] = float(np.percentile(data, 95))
            aggregate[policy][f"{key}_max"] = float(data.max())
            aggregate[policy][f"{key}_sum"] = float(data.sum())

    visual_candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, relative_path, source, rendered in visual_candidates[:render_count]:
        for policy, features in rendered.items():
            if policy not in VISUAL_POLICIES:
                continue
            output = output_root / "visual" / (
                relative_path.replace("/", "__")[:-4] + f"__{policy}.gif"
            )
            render_compare(
                source272=source,
                kimodo273=features,
                output=output,
                title=f"{relative_path[:-4]} | {policy}",
                kimodo_root=kimodo_root,
                source_fps=30,
                max_frames=120,
                stride=max(1, min(4, len(source) // 40)),
                gif_fps=10,
            )

    summary: dict[str, object] = {
        "schema": "motionmillion_kimodo273_ground_policy_audit_v1",
        "source_root": str(source_root),
        "inventory_root": str(inventory_root.expanduser().resolve()),
        "output_root": str(output_root),
        "coordinate_system": "right-handed, Y-up, XZ ground, meters",
        "files_requested": len(selected_paths),
        "samples_per_group": samples_per_group,
        "files_successful": sum("error" not in row for row in rows),
        "files_failed_source": sum("error" in row for row in rows),
        "policy_aggregate": aggregate,
        "rows": rows,
    }
    (output_root / "ground_policy_audit.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--motionmillion-root", type=Path, default=DEFAULT_MOTIONMILLION_ROOT)
    parser.add_argument("--inventory-root", type=Path, default=DEFAULT_INVENTORY_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--render-count", type=int, default=6)
    parser.add_argument("--samples-per-group", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = audit(
        motionmillion_root=args.motionmillion_root,
        inventory_root=args.inventory_root,
        output_root=args.output_root,
        kimodo_root=args.kimodo_root,
        render_count=args.render_count,
        samples_per_group=args.samples_per_group,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
