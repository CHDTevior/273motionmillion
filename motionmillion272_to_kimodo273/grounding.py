"""Vertical retargeting for raw Kimodo273 clips on the fixed SMPLX22 rig.

MotionStreamer272 stores pelvis height from its source joint geometry.  Reusing
that height with Kimodo's fixed skeleton can bury the longer Kimodo feet below
the floor.  This module applies only a clip-constant Y translation and then
recomputes official Kimodo foot contacts.  It intentionally leaves motion,
heading, rotations, XZ trajectory, and velocities unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .convert_core import (
    DIM_KIMODO273,
    K_FOOT_CONTACT_SLICE,
    K_LOCAL_JOINT_POS_SLICE,
    K_SMOOTH_ROOT_SLICE,
    K_VELOCITY_SLICE,
    reconstruct_root_from_kimodo,
)


GROUND_POLICY = "target_smplx22_clip_global_min_y_zero"
DEFAULT_GROUNDED_OUTPUT_ROOT = Path(
    "/mnt/afs/mogo_base/datasets/MotionMillion/"
    "kimodo273_from_motionstreamer272_smplx22_target_grounded_v2"
)


def validate_kimodo273(features: np.ndarray) -> np.ndarray:
    """Validate one raw, unnormalized Kimodo273 clip."""
    array = np.asarray(features)
    if array.ndim != 2 or array.shape[1] != DIM_KIMODO273:
        raise ValueError(f"Expected Kimodo shape [T,{DIM_KIMODO273}], got {array.shape}")
    if array.shape[0] < 1:
        raise ValueError("Kimodo clip has no frames")
    if not np.isfinite(array).all():
        raise ValueError("Kimodo clip contains non-finite values")
    return array.astype(np.float32, copy=False)


def decode_kimodo_fk_positions(
    features: np.ndarray,
    motion_rep: Any,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Decode root and posed joints through official Kimodo rotation/FK rules."""
    array = validate_kimodo273(features)
    tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        decoded = motion_rep.inverse(
            tensor[None],
            is_normalized=False,
            posed_joints_from="rotations",
        )
    joints = decoded["posed_joints"][0].detach().cpu().numpy().astype(np.float32)
    roots = decoded["root_positions"][0].detach().cpu().numpy().astype(np.float32)
    return joints, roots


def shift_kimodo273_y(
    features: np.ndarray,
    delta_y: float,
    motion_rep: Any,
    *,
    device: str = "cpu",
    decoded_joints_and_roots: tuple[np.ndarray, np.ndarray] | None = None,
    verify_fk: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Translate a Kimodo clip vertically and recompute official contacts.

    A constant world-Y translation changes the duplicated vertical position in
    ``smooth_root_pos`` and every ``local_joints_positions`` Y component.  It
    does not change velocities because the derivative of a constant is zero.
    """
    from kimodo.motion_rep.feet import foot_detect_from_pos_and_vel

    array = validate_kimodo273(features)
    delta = float(delta_y)
    if not np.isfinite(delta):
        raise ValueError(f"delta_y must be finite, got {delta_y}")

    if decoded_joints_and_roots is None:
        before_joints, before_roots = decode_kimodo_fk_positions(
            array, motion_rep, device=device
        )
    else:
        before_joints, before_roots = decoded_joints_and_roots
    output = array.copy()
    output[:, K_SMOOTH_ROOT_SLICE.start + 1] += delta
    local_positions = output[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    local_positions[..., 1] += delta

    shifted_joints = before_joints.copy()
    shifted_joints[..., 1] += delta
    velocities = output[:, K_VELOCITY_SLICE].reshape(-1, 22, 3)
    joints_tensor = torch.from_numpy(shifted_joints).to(
        device=device, dtype=torch.float32
    )
    velocities_tensor = torch.from_numpy(velocities).to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        contacts = foot_detect_from_pos_and_vel(
            joints_tensor[None],
            velocities_tensor[None],
            motion_rep.skeleton,
            0.15,
            0.10,
        )[0]
    old_contacts = output[:, K_FOOT_CONTACT_SLICE].copy()
    output[:, K_FOOT_CONTACT_SLICE] = contacts.detach().cpu().numpy()

    expected_joints = before_joints.copy()
    expected_joints[..., 1] += delta
    expected_roots = before_roots.copy()
    expected_roots[..., 1] += delta
    if verify_fk:
        after_joints, after_roots = decode_kimodo_fk_positions(
            output, motion_rep, device=device
        )
        fk_error: float | None = float(
            np.max(np.abs(after_joints - expected_joints))
        )
        root_error: float | None = float(
            np.max(np.abs(after_roots - expected_roots))
        )
    else:
        after_joints = expected_joints
        after_roots = expected_roots
        fk_error = None
        root_error = None
    root_channels = reconstruct_root_from_kimodo(output)
    info: dict[str, object] = {
        "delta_y_m": delta,
        "fk_min_y_before_m": float(before_joints[..., 1].min()),
        "fk_min_y_after_m": float(after_joints[..., 1].min()),
        "fk_verified": verify_fk,
        "fk_constant_shift_abs_err_max_m": fk_error,
        "root_constant_shift_abs_err_max_m": root_error,
        "root_channel_vs_inverse_abs_err_max_m": float(
            np.max(np.abs(root_channels - after_roots))
        ),
        "contact_values_changed": int(
            np.count_nonzero(old_contacts != contacts.cpu().numpy())
        ),
        "contact_non_binary_values": int(
            np.count_nonzero(
                np.logical_not(
                    np.isclose(output[:, K_FOOT_CONTACT_SLICE], 0.0)
                    | np.isclose(output[:, K_FOOT_CONTACT_SLICE], 1.0)
                )
            )
        ),
    }
    if not np.isfinite(output).all():
        raise RuntimeError("Grounded Kimodo output contains non-finite values")
    return output, info


def ground_kimodo273_global_min_y(
    features: np.ndarray,
    motion_rep: Any,
    *,
    device: str = "cpu",
    verify_fk: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Place the target SMPLX22 clip-global lowest joint exactly on Y=0."""
    joints, roots = decode_kimodo_fk_positions(features, motion_rep, device=device)
    minimum_y = float(joints[..., 1].min())
    grounded, info = shift_kimodo273_y(
        features,
        -minimum_y,
        motion_rep,
        device=device,
        decoded_joints_and_roots=(joints, roots),
        verify_fk=verify_fk,
    )
    info.update(
        {
            "ground_policy": GROUND_POLICY,
            "target_min_y_used_m": minimum_y,
        }
    )
    return grounded, info
