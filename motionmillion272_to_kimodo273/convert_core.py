"""In-memory MotionStreamer272 to official Kimodo SMPLX22 273D conversion."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import einops
import numpy as np
import torch

from .geometry272 import decode_hy201_rot_trans, recover_272, recovered_272_to_hy201


DIM_KIMODO273 = 273
DEFAULT_KIMODO_ROOT = Path("/mnt/afs/UMO_debug/outside_material/kimodo")

K_SMOOTH_ROOT_SLICE = slice(0, 3)
K_ROOT_HEADING_SLICE = slice(3, 5)
K_LOCAL_JOINT_POS_SLICE = slice(5, 71)
K_GLOBAL_ROT_6D_SLICE = slice(71, 203)
K_VELOCITY_SLICE = slice(203, 269)
K_FOOT_CONTACT_SLICE = slice(269, 273)
OFFICIAL_SMOOTH_ROOT_POLICY = "official_kimodo_admm"
SHORT_CLIP_SMOOTH_ROOT_POLICY = "identity_xz_for_t_lt_5"


def load_kimodo_motion_rep(
    kimodo_root: str | Path = DEFAULT_KIMODO_ROOT,
    *,
    fps: int = 30,
) -> tuple[Any, Any]:
    """Load the official Kimodo skeleton and representation implementation."""
    root = Path(kimodo_root).expanduser().resolve()
    candidates = [root, root / "src"]
    package_root = next((path for path in candidates if (path / "kimodo").is_dir()), None)
    if package_root is None:
        raise FileNotFoundError(f"No kimodo package under {root} or {root / 'src'}")
    package_text = str(package_root)
    if package_text not in sys.path:
        sys.path.insert(0, package_text)
    from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep
    from kimodo.skeleton.definitions import SMPLXSkeleton22

    skeleton = SMPLXSkeleton22()
    return skeleton, KimodoMotionRep(skeleton, fps=fps)


def _smooth_root_or_fallback(
    root_positions: torch.Tensor,
) -> tuple[torch.Tensor, bool, str | None]:
    from kimodo.motion_rep.smooth_root import get_smooth_root_pos

    frames = int(root_positions.shape[1])
    if frames < 5:
        # Kimodo's first multigrid level has at most two points here, making
        # A.T @ A singular with its zero position weight and ADMM step size.
        return root_positions.clone(), True, SHORT_CLIP_SMOOTH_ROOT_POLICY
    return get_smooth_root_pos(root_positions), False, OFFICIAL_SMOOTH_ROOT_POLICY


def build_kimodo273(
    local_joint_rotations: torch.Tensor,
    root_positions: torch.Tensor,
    motion_rep: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, object]]:
    """Pack channels with the official Kimodo operators and short-clip fallback."""
    from kimodo.geometry import matrix_to_cont6d
    from kimodo.motion_rep.feature_utils import compute_heading_angle, compute_vel_xyz
    from kimodo.motion_rep.feet import foot_detect_from_pos_and_vel
    from kimodo.skeleton.kinematics import fk

    if local_joint_rotations.ndim != 5 or root_positions.ndim != 3:
        raise ValueError(
            "Expected rotations [B,T,J,3,3] and roots [B,T,3], got "
            f"{tuple(local_joint_rotations.shape)} and {tuple(root_positions.shape)}"
        )
    lengths = torch.full(
        (local_joint_rotations.shape[0],),
        local_joint_rotations.shape[1],
        dtype=torch.long,
        device=local_joint_rotations.device,
    )
    global_rotations, global_positions, local_origin = fk(
        local_joint_rotations, root_positions, motion_rep.skeleton
    )
    heading_angle = compute_heading_angle(global_positions, motion_rep.skeleton)
    heading = torch.stack([torch.cos(heading_angle), torch.sin(heading_angle)], dim=-1)
    smooth_root, smooth_fallback, smooth_policy = _smooth_root_or_fallback(root_positions)
    hips_offset = root_positions - smooth_root
    hips_offset[..., 1] = root_positions[..., 1]
    local_positions = local_origin + hips_offset[:, :, None]

    velocity_fallback = local_joint_rotations.shape[1] < 2
    if velocity_fallback:
        velocities = torch.zeros_like(global_positions)
    else:
        velocities = compute_vel_xyz(global_positions, motion_rep.fps, lengths=lengths)
    contacts = foot_detect_from_pos_and_vel(
        global_positions, velocities, motion_rep.skeleton, 0.15, 0.10
    )
    global_rot6d = matrix_to_cont6d(global_rotations)
    features, _ = einops.pack(
        [smooth_root, heading, local_positions, global_rot6d, velocities, contacts],
        "batch time *",
    )
    components = {
        "smooth_root_pos": smooth_root,
        "global_root_heading": heading,
        "local_joints_positions": local_positions,
        "global_rot_data": global_rot6d,
        "velocities": velocities,
        "foot_contacts": contacts,
        "global_joints_rots": global_rotations,
        "global_joints_positions": global_positions,
    }
    info: dict[str, object] = {
        "smooth_root_fallback": bool(smooth_fallback),
        "smooth_root_policy": smooth_policy,
        "velocity_single_frame_fallback": bool(velocity_fallback),
    }
    return features, components, info


def motionstreamer272_to_kimodo273(
    features272: np.ndarray,
    motion_rep: Any,
    *,
    device: str = "cpu",
    return_components: bool = False,
) -> tuple[np.ndarray, dict[str, object]] | tuple[
    np.ndarray, dict[str, object], dict[str, np.ndarray]
]:
    """Convert one raw 272D clip without writing the temporary HY201 tensor."""
    recovered = recover_272(features272)
    hy201 = recovered_272_to_hy201(recovered)
    local_rotations, root_positions = decode_hy201_rot_trans(hy201)
    local = torch.from_numpy(local_rotations).to(device=device, dtype=torch.float32)
    roots = torch.from_numpy(root_positions).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        packed, components, info = build_kimodo273(local[None], roots[None], motion_rep)
    output = packed[0].detach().cpu().numpy().astype(np.float32)
    if output.ndim != 2 or output.shape[1] != DIM_KIMODO273:
        raise RuntimeError(f"Kimodo returned unexpected shape {output.shape}")
    if not np.isfinite(output).all():
        raise RuntimeError("Kimodo output contains non-finite values")
    reconstructed_root = reconstruct_root_from_kimodo(output)
    global_rot6d = output[:, K_GLOBAL_ROT_6D_SLICE].reshape(-1, 22, 6)
    first_column = global_rot6d[..., :3]
    second_column = global_rot6d[..., 3:]
    contacts = output[:, K_FOOT_CONTACT_SLICE]
    info.update(
        {
            "root_reconstruction_abs_err_max": float(
                np.max(np.abs(reconstructed_root - root_positions))
            ),
            "heading_norm_abs_err_max": float(
                np.max(
                    np.abs(
                        np.linalg.norm(output[:, K_ROOT_HEADING_SLICE], axis=-1) - 1.0
                    )
                )
            ),
            "global_rot6d_column_norm_abs_err_max": float(
                max(
                    np.max(np.abs(np.linalg.norm(first_column, axis=-1) - 1.0)),
                    np.max(np.abs(np.linalg.norm(second_column, axis=-1) - 1.0)),
                )
            ),
            "global_rot6d_column_dot_abs_max": float(
                np.max(np.abs(np.sum(first_column * second_column, axis=-1)))
            ),
            "foot_contact_non_binary_frames": int(
                np.logical_not(np.isclose(contacts, 0.0) | np.isclose(contacts, 1.0))
                .any(axis=-1)
                .sum()
            ),
            "output_abs_max": float(np.max(np.abs(output))),
        }
    )
    kimodo_positions = components["global_joints_positions"][0].detach().cpu().numpy()
    joint_error = np.linalg.norm(kimodo_positions - recovered.positions, axis=-1)
    source_hip_across = recovered.positions[:, 2] - recovered.positions[:, 1]
    source_hip_heading = np.stack(
        [
            source_hip_across[:, 2],
            np.zeros(len(source_hip_across)),
            -source_hip_across[:, 0],
        ],
        axis=-1,
    )
    source_hip_heading /= np.maximum(
        np.linalg.norm(source_hip_heading, axis=-1, keepdims=True), 1e-8
    )
    kimodo_forward = kimodo_heading_forward(output)
    heading_dot = np.sum(source_hip_heading * kimodo_forward, axis=-1)
    source_up = recovered.rotations_matrix[:, 0] @ np.asarray([0.0, 1.0, 0.0])
    info.update(
        {
            "source_vs_kimodo_fk_mpjpe_m": float(joint_error.mean()),
            "source_vs_kimodo_fk_joint_error_max_m": float(joint_error.max()),
            "source_min_y_m": float(recovered.positions[..., 1].min()),
            "kimodo_fk_min_y_m": float(kimodo_positions[..., 1].min()),
            "source_position_hip_heading_vs_kimodo_dot_min": float(heading_dot.min()),
            "source_position_hip_heading_low_dot_frames": int((heading_dot < 0.5).sum()),
            "source_root_up_negative_y_frames": int((source_up[:, 1] < 0.0).sum()),
        }
    )
    if not return_components:
        return output, info
    numpy_components = {
        name: tensor[0].detach().cpu().numpy().astype(np.float32)
        for name, tensor in components.items()
    }
    return output, info, numpy_components


def reconstruct_root_from_kimodo(features: np.ndarray) -> np.ndarray:
    """Recover root XYZ directly from smooth-root and local-position channels."""
    features = np.asarray(features)
    smooth = features[:, K_SMOOTH_ROOT_SLICE]
    local_root = features[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)[:, 0]
    root = local_root.copy()
    root[:, 0] += smooth[:, 0]
    root[:, 2] += smooth[:, 2]
    return root


def kimodo_heading_forward(features: np.ndarray) -> np.ndarray:
    """Map Kimodo [cos(theta), sin(theta)] heading to world XYZ forward."""
    heading = np.asarray(features)[:, K_ROOT_HEADING_SLICE]
    return np.stack([heading[:, 1], np.zeros(len(heading)), heading[:, 0]], axis=-1)
