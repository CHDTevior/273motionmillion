import json
from pathlib import Path

import numpy as np
import pytest
import torch

from motionmillion272_to_kimodo273.convert_core import (
    K_FOOT_CONTACT_SLICE,
    K_GLOBAL_ROT_6D_SLICE,
    K_LOCAL_JOINT_POS_SLICE,
    K_ROOT_HEADING_SLICE,
    K_SMOOTH_ROOT_SLICE,
    K_VELOCITY_SLICE,
    SHORT_CLIP_SMOOTH_ROOT_POLICY,
    _smooth_root_or_fallback,
    load_kimodo_motion_rep,
    motionstreamer272_to_kimodo273,
    reconstruct_root_from_kimodo,
)
from motionmillion272_to_kimodo273.aggregate import (
    _adjudicate_shard_failures,
    _source_rejection_reason,
    _stats_from_sums,
    aggregate,
)
from motionmillion272_to_kimodo273.dataset import MotionMillionKimodo273Dataset
from motionmillion272_to_kimodo273.geometry272 import (
    convert_272_to_hy201_in_memory,
    decode_hy201_rot_trans,
    motionstreamer_6d_to_matrix,
    recover_272,
)
from motionmillion272_to_kimodo273.inventory import _rotate_shard_group_blocks
from motionmillion272_to_kimodo273.grounding import (
    decode_kimodo_fk_positions,
    ground_kimodo273_global_min_y,
)
from motionmillion272_to_kimodo273.ground_aggregate import aggregate_ground_pass
from motionmillion272_to_kimodo273.ground_shard import ground_shard


SOURCE = Path(
    "/mnt/afs/MotionMillion/motion_272rpr/MotionUnion/humanml/M011875_0.npy"
)
HY_REFERENCE = Path(
    "/mnt/afs/mogo_base/datasets/HumanML3D/hymotion201_o6dp_hml272/motion_data/M011875.npy"
)
KIMODO_REFERENCE = Path(
    "/mnt/afs/mogo_base/datasets/HumanML3D/kimodo273_from_hy201_smplx22/motion_data/M011875.npy"
)
KIMODO_ROOT = Path("/mnt/afs/UMO_debug/outside_material/kimodo")


def test_channel_layout_is_273() -> None:
    assert K_SMOOTH_ROOT_SLICE == slice(0, 3)
    assert K_ROOT_HEADING_SLICE == slice(3, 5)
    assert K_LOCAL_JOINT_POS_SLICE == slice(5, 71)
    assert K_GLOBAL_ROT_6D_SLICE == slice(71, 203)
    assert K_VELOCITY_SLICE == slice(203, 269)
    assert K_FOOT_CONTACT_SLICE == slice(269, 273)


def test_motionstreamer_row6d_identity() -> None:
    identity_row6d = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(
        motionstreamer_6d_to_matrix(identity_row6d), np.eye(3), atol=1e-12
    )


def test_short_clip_smoothing_extension_is_deterministic() -> None:
    load_kimodo_motion_rep(KIMODO_ROOT, fps=30)
    roots = torch.randn(1, 4, 3)
    smoothed, extended, policy = _smooth_root_or_fallback(roots)
    assert extended is True
    assert policy == SHORT_CLIP_SMOOTH_ROOT_POLICY
    torch.testing.assert_close(smoothed, roots, rtol=0.0, atol=0.0)


def test_constant_statistics_use_unit_scale() -> None:
    mean, std = _stats_from_sums(
        np.asarray([6.0, 9.0]), np.asarray([12.0, 27.0]), frames=3
    )
    np.testing.assert_array_equal(mean, np.asarray([2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(std, np.ones(2, dtype=np.float32))


def test_inventory_group_rotation_preserves_rows(tmp_path: Path) -> None:
    group_order = ["source/a", "source/b", "source/c"]
    originals: dict[int, list[str]] = {}
    for shard_id in range(4):
        lines = [
            f"source/a/{shard_id}.npy\t0\n",
            f"source/b/{shard_id}.npy\t1\n",
            f"source/c/{shard_id}.npy\t0\n",
        ]
        originals[shard_id] = lines
        (tmp_path / f"shard_{shard_id:05d}-of-00004.tsv").write_text(
            "".join(lines), encoding="utf-8"
        )
    _rotate_shard_group_blocks(
        tmp_path, num_shards=4, group_order=group_order
    )
    for shard_id in range(4):
        path = tmp_path / f"shard_{shard_id:05d}-of-00004.tsv"
        actual = path.read_text(encoding="utf-8").splitlines(keepends=True)
        assert sorted(actual) == sorted(originals[shard_id])
        expected_group = group_order[shard_id % len(group_order)]
        assert actual[0].startswith(expected_group + "/")


def test_source_failure_adjudication(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    shard_root = tmp_path / "shard"
    source_root.mkdir()
    shard_root.mkdir()
    np.save(source_root / "empty.npy", np.empty((0, 272), dtype=np.float32))
    nonfinite = np.zeros((2, 272), dtype=np.float32)
    nonfinite[1, 8] = np.nan
    np.save(source_root / "nonfinite.npy", nonfinite)
    np.save(source_root / "valid.npy", np.zeros((2, 272), dtype=np.float32))
    records = [
        {"relative_path": "empty.npy", "error": "ValueError('source')"},
        {"relative_path": "nonfinite.npy", "error": "ValueError('source')"},
        {"relative_path": "valid.npy", "error": "RuntimeError('converter')"},
    ]
    (shard_root / "failures.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )
    summary = {
        "files_failed": 3,
        "shard_id": 4,
        "source_root": str(source_root),
    }
    rejected, unresolved = _adjudicate_shard_failures(shard_root, summary)
    assert [row["relative_path"] for row in rejected] == [
        "empty.npy",
        "nonfinite.npy",
    ]
    assert [row["relative_path"] for row in unresolved] == ["valid.npy"]
    assert _source_rejection_reason(source_root / "valid.npy") is None


def test_all_physical_loader_and_stats_scope(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    motion_path = root / "motions" / "source" / "clip.npy"
    motion_path.parent.mkdir(parents=True)
    motion = np.full((3, 273), 4.0, dtype=np.float32)
    np.save(motion_path, motion)
    (root / "splits").mkdir()
    (root / "splits" / "all_physical.txt").write_text(
        "source/clip\n", encoding="utf-8"
    )
    stats_root = root / "stats" / "all_physical"
    stats_root.mkdir(parents=True)
    np.save(stats_root / "Mean.npy", np.ones(273, dtype=np.float32))
    np.save(stats_root / "Std.npy", np.full(273, 3.0, dtype=np.float32))
    dataset = MotionMillionKimodo273Dataset(
        root,
        split="all_physical",
        normalized=True,
        stats_scope="all_physical",
        text_root=None,
    )
    item = dataset[0]
    assert item["motion_id"] == "source/clip"
    np.testing.assert_array_equal(item["motion"], np.ones((3, 273), dtype=np.float32))


def test_loader_resolves_babel_family_text(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    motion_id = "Mirror_BABEL/new_joint_vecs_prefix/003082"
    motion_path = root / "motions" / f"{motion_id}.npy"
    motion_path.parent.mkdir(parents=True)
    np.save(motion_path, np.zeros((4, 273), dtype=np.float32))
    split = root / "splits" / "all_physical.txt"
    split.parent.mkdir(parents=True)
    split.write_text(motion_id + "\n", encoding="utf-8")
    main_text_root = tmp_path / "texts"
    main_text_root.mkdir()
    babel_text_root = tmp_path / "babel_texts"
    babel_text_root.mkdir()
    (babel_text_root / "003082.txt").write_text(
        "transition#transition/NOUN#0.0#0.0\n", encoding="utf-8"
    )
    dataset = MotionMillionKimodo273Dataset(
        root,
        split="all_physical",
        text_root=main_text_root,
        babel_text_root=babel_text_root,
    )
    assert dataset[0]["captions"] == ["transition"]


def test_aggregate_accepts_only_adjudicated_source_rejections(tmp_path: Path) -> None:
    motionmillion_root = tmp_path / "MotionMillion"
    source_root = motionmillion_root / "motion_272rpr"
    source_root.mkdir(parents=True)
    np.save(source_root / "invalid.npy", np.empty((0, 272), dtype=np.float32))
    split_root = motionmillion_root / "split" / "version1" / "t2m_60_300"
    split_root.mkdir(parents=True)
    for name in ["all", "train", "val", "test"]:
        (split_root / f"{name}.txt").write_text(
            "valid\ninvalid\nmissing\n" if name in {"all", "train"} else "invalid\n",
            encoding="utf-8",
        )

    output_root = tmp_path / "output"
    shard_root = output_root / "_conversion" / "shards" / "shard_00000-of-00001"
    shard_root.mkdir(parents=True)
    manifest_row = {
        "relative_path": "valid.npy",
        "frames": 2,
        "in_t2m_60_300_train": True,
    }
    (shard_root / "manifest.jsonl").write_text(
        json.dumps(manifest_row) + "\n", encoding="utf-8"
    )
    (shard_root / "failures.jsonl").write_text(
        json.dumps(
            {
                "relative_path": "invalid.npy",
                "error": "ValueError('Source is empty or non-finite')",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    zeros = np.zeros(273, dtype=np.float64)
    np.savez(
        shard_root / "stats_sums.npz",
        sums=zeros,
        sums_sq=zeros,
        frames=np.asarray(2, dtype=np.int64),
        train_sums=zeros,
        train_sums_sq=zeros,
        train_frames=np.asarray(2, dtype=np.int64),
    )
    qa_max = {
        "root_reconstruction_abs_err_max": 0.0,
        "heading_norm_abs_err_max": 0.0,
        "global_rot6d_column_norm_abs_err_max": 0.0,
        "global_rot6d_column_dot_abs_max": 0.0,
        "output_abs_max": 1.0,
    }
    shard_summary = {
        "status": "complete_with_failures",
        "source_root": str(source_root),
        "shard_id": 0,
        "files_requested": 2,
        "files_successful": 1,
        "files_failed": 1,
        "frames": 2,
        "train_frames": 2,
        "smooth_root_fallback_files_new": 0,
        "velocity_single_frame_fallback_files": 0,
        "foot_contact_non_binary_frames": 0,
        "source_vs_kimodo_fk_mpjpe_m": 0.0,
        "source_vs_kimodo_fk_joint_error_max_m": 0.0,
        "kimodo_fk_min_y_m": 0.0,
        "clips_kimodo_fk_below_minus_10cm": 0,
        "clips_kimodo_fk_below_minus_20cm": 0,
        "source_position_hip_heading_low_dot_frames": 0,
        "source_root_up_negative_y_frames": 0,
        "qa_max": qa_max,
        "elapsed_seconds": 1.0,
    }
    (shard_root / "summary.json").write_text(
        json.dumps(shard_summary), encoding="utf-8"
    )

    result = aggregate(
        output_root=output_root,
        motionmillion_root=motionmillion_root,
        num_shards=1,
        allow_failures=False,
    )
    assert result["status"] == "complete_with_source_rejections"
    assert result["files_successful"] == 1
    assert result["files_source_rejected"] == 1
    assert result["files_failed"] == 0
    assert (output_root / "splits" / "all_physical.txt").read_text() == "valid\n"
    assert (output_root / "splits" / "version1" / "t2m_60_300" / "train.txt").read_text() == "valid\n"
    assert (output_root / "splits" / "version1" / "t2m_60_300" / "test.txt").read_text() == ""
    assert result["split_filtering"]["version1/t2m_60_300/train.txt"] == {
        "source_entries": 3,
        "kept_entries": 1,
        "filtered_entries": 2,
    }
    rejection = json.loads((output_root / "source_rejections.jsonl").read_text())
    assert rejection["relative_path"] == "invalid.npy"
    assert rejection["rejection_reason"].startswith("empty_clip")


def test_ground_aggregate_preserves_counts_and_builds_stats(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    output_root = tmp_path / "grounded"
    splits = raw_root / "splits" / "version1" / "t2m_60_300"
    splits.mkdir(parents=True)
    for name in ["all", "train", "val", "test"]:
        (splits / f"{name}.txt").write_text(
            "source/clip\nsource/stale\n" if name in {"all", "train"} else "source/stale\n",
            encoding="utf-8",
        )
    (raw_root / "splits" / "all_physical.txt").write_text(
        "source/clip\n", encoding="utf-8"
    )
    (raw_root / "source_rejections.jsonl").write_text("", encoding="utf-8")
    (raw_root / "unresolved_failures.jsonl").write_text("", encoding="utf-8")
    (raw_root / "conversion_summary.json").write_text(
        json.dumps(
            {
                "source_root": "/source/272",
                "files_successful": 1,
                "files_source_rejected": 0,
                "frames": 2,
            }
        ),
        encoding="utf-8",
    )
    shard_root = output_root / "_conversion" / "shards" / "shard_00000-of-00001"
    shard_root.mkdir(parents=True)
    (shard_root / "manifest.jsonl").write_text(
        json.dumps(
            {
                "relative_path": "source/clip.npy",
                "frames": 2,
                "in_t2m_60_300_train": True,
                "delta_y_m": 0.2,
                "output_abs_max": 272.0,
                "smooth_root_abs_max": 2.0,
                "local_position_abs_max": 70.0,
                "velocity_abs_max_mps": 268.0,
                "contact_values_changed": 3,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    values = np.arange(273, dtype=np.float64)
    np.savez(
        shard_root / "stats_sums.npz",
        sums=values * 2,
        sums_sq=np.square(values) * 2,
        frames=np.asarray(2, dtype=np.int64),
        train_sums=values * 2,
        train_sums_sq=np.square(values) * 2,
        train_frames=np.asarray(2, dtype=np.int64),
        channel_min=values,
        channel_max=values,
    )
    shard_summary = {
        "status": "complete",
        "files_requested": 1,
        "files_successful": 1,
        "files_failed": 0,
        "delta_y_m_sum": 0.2,
        "delta_y_m_sum_sq": 0.04,
        "delta_y_m_min": 0.2,
        "delta_y_m_max": 0.2,
        "contact_values_changed": 3,
        "foot_contact_non_binary_values": 0,
        "heading_norm_abs_err_max": 0.0,
        "global_rot6d_column_norm_abs_err_max": 0.0,
        "global_rot6d_column_dot_abs_max": 0.0,
        "floor_abs_err_max_m": 0.0,
        "protected_channel_abs_err_max": 0.0,
        "vertical_shift_abs_err_max_m": 1e-7,
        "root_channel_vs_inverse_abs_err_max_m": 0.0,
        "fk_verified_clips": 1,
        "fk_constant_shift_abs_err_max_m": 1e-7,
        "root_constant_shift_abs_err_max_m": 1e-7,
    }
    (shard_root / "summary.json").write_text(
        json.dumps(shard_summary), encoding="utf-8"
    )

    result = aggregate_ground_pass(
        raw_root=raw_root,
        output_root=output_root,
        num_shards=1,
    )
    assert result["status"] == "complete"
    assert result["files_successful"] == 1
    assert result["delta_y_m_mean"] == pytest.approx(0.2)
    assert result["protected_channel_abs_err_max"] == 0.0
    assert result["clip_metric_distributions"]["delta_y_m"]["p50"] == pytest.approx(0.2)
    assert result["top_clip_metrics"]["abs_delta_y_m"] == [
        {"relative_path": "source/clip.npy", "value": pytest.approx(0.2)}
    ]
    np.testing.assert_array_equal(result["channel_min"], values)
    np.testing.assert_array_equal(result["channel_max"], values)
    np.testing.assert_array_equal(
        np.load(output_root / "stats" / "Mean.npy"), values.astype(np.float32)
    )
    assert (output_root / "splits" / "all_physical.txt").read_text() == "source/clip\n"
    assert (output_root / "splits" / "version1" / "t2m_60_300" / "train.txt").read_text() == "source/clip\n"
    assert result["split_filtering"]["version1/t2m_60_300/train.txt"]["filtered_entries"] == 1


def test_ground_resume_repairs_corrupt_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root = tmp_path / "raw"
    output_root = tmp_path / "grounded"
    raw_motion_path = raw_root / "motions" / "source" / "clip.npy"
    raw_motion_path.parent.mkdir(parents=True)
    raw = np.zeros((2, 273), dtype=np.float32)
    raw[:, K_ROOT_HEADING_SLICE] = np.asarray([1.0, 0.0], dtype=np.float32)
    raw[:, K_GLOBAL_ROT_6D_SLICE] = np.tile(
        np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), 22
    )
    np.save(raw_motion_path, raw)
    raw_manifest = tmp_path / "manifest.jsonl"
    raw_manifest.write_text(
        json.dumps(
            {
                "relative_path": "source/clip.npy",
                "frames": 2,
                "in_t2m_60_300_train": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    existing_path = output_root / "motions" / "source" / "clip.npy"
    existing_path.parent.mkdir(parents=True)
    existing_path.write_bytes(b"not a valid npy")

    import motionmillion272_to_kimodo273.ground_shard as ground_shard_module

    monkeypatch.setattr(
        ground_shard_module, "load_kimodo_motion_rep", lambda *_args, **_kwargs: (None, object())
    )
    monkeypatch.setattr(
        ground_shard_module,
        "ground_kimodo273_global_min_y",
        lambda motion, *_args, **_kwargs: (
            motion.copy(),
            {
                "delta_y_m": 0.0,
                "fk_min_y_after_m": 0.0,
                "root_channel_vs_inverse_abs_err_max_m": 0.0,
                "contact_values_changed": 0,
                "fk_min_y_before_m": 0.0,
                "fk_constant_shift_abs_err_max_m": 0.0,
                "root_constant_shift_abs_err_max_m": 0.0,
            },
        ),
    )

    result = ground_shard(
        raw_root=raw_root,
        output_root=output_root,
        raw_manifest=raw_manifest,
        shard_id=0,
        num_shards=1,
        kimodo_root=tmp_path / "kimodo",
        fps=30,
        device="cpu",
        resume=True,
        max_files=0,
        heartbeat_every=0,
        verify_every=0,
    )
    assert result["files_failed"] == 0
    assert result["files_resumed_existing"] == 0
    assert result["files_repaired_existing"] == 1
    np.testing.assert_array_equal(np.load(existing_path), raw)


@pytest.mark.skipif(not SOURCE.is_file(), reason="MotionMillion fixture unavailable")
def test_exact_archived_humanml3d_regression() -> None:
    source = np.load(SOURCE)
    hy = convert_272_to_hy201_in_memory(source)
    if HY_REFERENCE.is_file():
        np.testing.assert_array_equal(hy, np.load(HY_REFERENCE))
    _, motion_rep = load_kimodo_motion_rep(KIMODO_ROOT, fps=30)
    output, info = motionstreamer272_to_kimodo273(source, motion_rep)
    local_rotations, root_positions = decode_hy201_rot_trans(hy)
    with torch.no_grad():
        official = motion_rep(
            torch.from_numpy(local_rotations[None]).float(),
            torch.from_numpy(root_positions[None]).float(),
            to_normalize=False,
            to_canonicalize=False,
            lengths=torch.tensor([len(source)]),
        )[0].numpy()
    np.testing.assert_array_equal(output, official)
    np.testing.assert_array_equal(output, np.load(KIMODO_REFERENCE))
    recovered = recover_272(source)
    np.testing.assert_allclose(
        reconstruct_root_from_kimodo(output), recovered.translation, atol=1e-6
    )
    assert info["heading_norm_abs_err_max"] < 1e-6
    assert info["global_rot6d_column_norm_abs_err_max"] < 1e-6
    assert info["global_rot6d_column_dot_abs_max"] < 1e-6
    assert info["foot_contact_non_binary_frames"] == 0


@pytest.mark.skipif(not SOURCE.is_file(), reason="MotionMillion fixture unavailable")
def test_grounding_is_constant_y_and_preserves_nonvertical_channels() -> None:
    source = np.load(SOURCE)
    _, motion_rep = load_kimodo_motion_rep(KIMODO_ROOT, fps=30)
    raw, _ = motionstreamer272_to_kimodo273(source, motion_rep)
    grounded, info = ground_kimodo273_global_min_y(raw, motion_rep)
    raw_joints, raw_roots = decode_kimodo_fk_positions(raw, motion_rep)
    grounded_joints, grounded_roots = decode_kimodo_fk_positions(grounded, motion_rep)
    delta = float(info["delta_y_m"])

    expected_joints = raw_joints.copy()
    expected_joints[..., 1] += delta
    expected_roots = raw_roots.copy()
    expected_roots[..., 1] += delta
    np.testing.assert_allclose(grounded_joints, expected_joints, atol=2e-6)
    np.testing.assert_allclose(grounded_roots, expected_roots, atol=2e-6)
    assert abs(float(grounded_joints[..., 1].min())) < 2e-6

    np.testing.assert_array_equal(grounded[:, 0], raw[:, 0])
    np.testing.assert_array_equal(grounded[:, 2:5], raw[:, 2:5])
    raw_local = raw[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    grounded_local = grounded[:, K_LOCAL_JOINT_POS_SLICE].reshape(-1, 22, 3)
    np.testing.assert_array_equal(grounded_local[..., [0, 2]], raw_local[..., [0, 2]])
    np.testing.assert_array_equal(
        grounded[:, K_GLOBAL_ROT_6D_SLICE], raw[:, K_GLOBAL_ROT_6D_SLICE]
    )
    np.testing.assert_array_equal(grounded[:, K_VELOCITY_SLICE], raw[:, K_VELOCITY_SLICE])
    assert info["contact_non_binary_values"] == 0
