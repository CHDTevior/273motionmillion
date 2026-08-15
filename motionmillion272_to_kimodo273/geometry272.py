"""Exact MotionStreamer 272D decoding used by the archived conversion pipeline.

MotionStreamer stores 6D rotations as the first two matrix rows. The temporary
HY201 bridge stores the first two matrix columns interleaved by row. Going
through matrices is required; copying either 6D block directly is incorrect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NUM_JOINTS = 22
DIM_272 = 272
DIM_HY201 = 201

ROOT_VEL_SLICE = slice(0, 2)
HEADING_6D_SLICE = slice(2, 8)
LOCAL_POS_SLICE = slice(8, 74)
LOCAL_VEL_SLICE = slice(74, 140)
LOCAL_ROT_6D_SLICE = slice(140, 272)

HY_TRANSL_SLICE = slice(0, 3)
HY_ROOT_ROT_6D_SLICE = slice(3, 9)
HY_BODY_ROT_6D_SLICE = slice(9, 135)
HY_AUX_SLICE = slice(135, 201)

SMPLX22_PARENTS = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
    dtype=np.int64,
)


@dataclass(frozen=True)
class Recovered272:
    rotations_matrix: np.ndarray
    translation: np.ndarray
    positions: np.ndarray
    heading_matrix: np.ndarray
    local_positions: np.ndarray


def _normalize(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.maximum(norm, eps)


def validate_272(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != DIM_272:
        raise ValueError(f"Expected MotionStreamer shape [T,{DIM_272}], got {features.shape}")
    if features.shape[0] < 1:
        raise ValueError("MotionStreamer clip has no frames")
    if not np.isfinite(features).all():
        raise ValueError("MotionStreamer clip contains non-finite values")
    return features.astype(np.float64, copy=False)


def motionstreamer_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """Decode MotionStreamer row-6D to rotation matrices."""
    d6 = np.asarray(d6, dtype=np.float64)
    if d6.shape[-1] != 6:
        raise ValueError(f"Expected last dimension 6, got {d6.shape}")
    a1 = d6[..., :3]
    a2 = d6[..., 3:]
    b1 = _normalize(a1)
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_hymotion_6d(matrix: np.ndarray) -> np.ndarray:
    """Encode matrices as HY o6dp interleaved-column 6D."""
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected matrices [...,3,3], got {matrix.shape}")
    return matrix[..., :, :2].reshape(*matrix.shape[:-2], 6)


def hymotion_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """Decode HY o6dp interleaved-column 6D to rotation matrices."""
    d6 = np.asarray(d6, dtype=np.float64)
    if d6.shape[-1] != 6:
        raise ValueError(f"Expected last dimension 6, got {d6.shape}")
    columns = d6.reshape(*d6.shape[:-1], 3, 2)
    a1 = columns[..., 0]
    a2 = columns[..., 1]
    b1 = _normalize(a1)
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-1)


def _accumulate_heading(relative_rotations: np.ndarray) -> np.ndarray:
    relative_rotations = np.asarray(relative_rotations, dtype=np.float64)
    total = [relative_rotations[0]]
    for relative in relative_rotations[1:]:
        total.append(relative @ total[-1])
    return np.asarray(total, dtype=np.float64)


def recover_272(features: np.ndarray) -> Recovered272:
    """Recover absolute root transform and world joints from raw 272D."""
    features = validate_272(features)
    nframes = features.shape[0]
    local_positions = features[:, LOCAL_POS_SLICE].reshape(nframes, NUM_JOINTS, 3)
    local_rotations = motionstreamer_6d_to_matrix(
        features[:, LOCAL_ROT_6D_SLICE].reshape(nframes, NUM_JOINTS, 6)
    )
    heading_delta = motionstreamer_6d_to_matrix(features[:, HEADING_6D_SLICE])
    heading = _accumulate_heading(heading_delta)
    inverse_heading = np.swapaxes(heading, -1, -2)

    rotations = local_rotations.copy()
    rotations[:, 0] = inverse_heading @ rotations[:, 0]

    root_velocity = np.zeros((nframes, 3), dtype=np.float64)
    root_velocity[:, 0] = features[:, ROOT_VEL_SLICE.start]
    root_velocity[:, 2] = features[:, ROOT_VEL_SLICE.start + 1]
    if nframes > 1:
        root_velocity[1:] = (
            inverse_heading[:-1] @ root_velocity[1:, :, None]
        ).squeeze(-1)

    translation = np.cumsum(root_velocity, axis=0)
    translation[:, 1] = local_positions[:, 0, 1]
    positions = (
        np.repeat(inverse_heading[:, None], NUM_JOINTS, axis=1)
        @ local_positions[..., None]
    ).squeeze(-1)
    positions[:, :, 0] += translation[:, 0:1]
    positions[:, :, 2] += translation[:, 2:3]
    return Recovered272(
        rotations_matrix=rotations,
        translation=translation,
        positions=positions,
        heading_matrix=heading,
        local_positions=local_positions,
    )


def convert_272_to_hy201_in_memory(features: np.ndarray) -> np.ndarray:
    """Build the exact temporary HY201 tensor used by the validated archive."""
    return recovered_272_to_hy201(recover_272(features))


def recovered_272_to_hy201(recovered: Recovered272) -> np.ndarray:
    """Encode an already recovered 272 clip as the exact temporary HY201 tensor."""
    nframes = recovered.translation.shape[0]
    aux_positions = recovered.local_positions - recovered.local_positions[:, 0:1]
    output = np.zeros((nframes, DIM_HY201), dtype=np.float32)
    output[:, HY_TRANSL_SLICE] = recovered.translation.astype(np.float32)
    output[:, HY_ROOT_ROT_6D_SLICE] = matrix_to_hymotion_6d(
        recovered.rotations_matrix[:, 0]
    ).astype(np.float32)
    output[:, HY_BODY_ROT_6D_SLICE] = matrix_to_hymotion_6d(
        recovered.rotations_matrix[:, 1:]
    ).reshape(nframes, 21 * 6).astype(np.float32)
    output[:, HY_AUX_SLICE] = aux_positions.reshape(nframes, NUM_JOINTS * 3).astype(
        np.float32
    )
    return output


def decode_hy201_rot_trans(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode the temporary HY201 bridge into local rotations and root XYZ."""
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != DIM_HY201:
        raise ValueError(f"Expected HY201 shape [T,{DIM_HY201}], got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("HY201 bridge contains non-finite values")
    nframes = features.shape[0]
    root = hymotion_6d_to_matrix(features[:, HY_ROOT_ROT_6D_SLICE])[:, None]
    body = hymotion_6d_to_matrix(
        features[:, HY_BODY_ROT_6D_SLICE].reshape(nframes, 21, 6)
    )
    return np.concatenate([root, body], axis=1), features[:, HY_TRANSL_SLICE].astype(
        np.float64, copy=False
    )


def root_forward_from_rotations(rotations: np.ndarray) -> np.ndarray:
    """Return the world direction of the root canonical +Z axis."""
    rotations = np.asarray(rotations)
    return rotations[:, 0] @ np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
