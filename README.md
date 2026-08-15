# MotionMillion MotionStreamer272 to Kimodo273

This repository converts the physical MotionMillion `motion_272rpr` tree from
raw MotionStreamer 272D features to target-grounded Kimodo-like SMPLX22 273D
features. The final training dataset uses Kimodo's fixed skeleton and floor
semantics; a numerically reproducible ungrounded intermediate is retained only
for audit and regression.

## Fixed representation contract

- Input: raw, unnormalized MotionStreamer `[T,272]` arrays at 30 FPS.
- Output: raw, unnormalized Kimodo-compatible `SMPLXSkeleton22` `[T,273]`
  arrays at 30 FPS, using the official operators and channel layout.
- Coordinates: right-handed, `Y+` up, `XZ` ground plane, metres.
- Canonical body reference: SMPL/SMPL-X canonical zero pose, `+Z` forward.
- Kimodo rest pose: the official fixed `SMPLXSkeleton22` neutral template.
- Sequence transform: preserve MotionStreamer's frame-0 origin/heading;
  equivalent to Kimodo `to_canonicalize=False`.
- Vertical retargeting: one clip-constant `delta_y` places the lowest joint
  produced by official target SMPLX22 FK at `Y=0`.
- Contact retargeting: recompute the four channels with Kimodo's official
  height/velocity detector after vertical retargeting.

Kimodo channels are:

```text
[0:3]     smooth_root_pos
[3:5]     global_root_heading = [cos(theta), sin(theta)] from the hips
[5:71]    local_joints_positions, 22x3 relative to smooth root in XZ
[71:203]  global_rot_data, 22x6 official Kimodo cont6d
[203:269] velocities, 22x3, metres/second at 30 FPS
[269:273] foot_contacts [left_ankle,left_foot,right_ankle,right_foot]
```

The raw converter intentionally passes through an in-memory HY201 tensor. This is
not an additional representation assumption: it preserves the already audited
and archived `272 -> HY201 -> Kimodo273` numeric path exactly. The temporary
HY201 tensor is never written during the full conversion.

Kimodo's ADMM root smoother is mathematically singular for `T<5` because its
first multigrid system has at most two points. For those clips only, this repo
uses the deterministic extension `identity_xz_for_t_lt_5`: smooth-root XZ is
the original root XZ (Y is already unchanged by Kimodo). Every such clip is
marked in both manifests. For `T>=5`, the official Kimodo ADMM implementation
must succeed or conversion fails. These very short clips are outside the
official 60--300-frame training split.

## Dataset scope

Input root:

```text
/mnt/afs/MotionMillion/motion_272rpr
```

Only `.npy` files below this physical representation root are converted.
Top-level processing caches (`aist_smpl85*`, downloaded HumanML3D/BABEL repos,
and other intermediate folders) are not recursively included because they
duplicate or precede `motion_272rpr`.

The physical tree contains 1,729,132 arrays (about 534 GiB), including both
original and official `Mirror_*` augmentation,
plus BABEL and PhantomDance assets that are not all referenced by the current
`t2m_60_300/all.txt`. Therefore physical inventory, not one stale split file,
defines full conversion scope. Source split text files are rebuilt against the
successful manifest; stale cached split indexes are intentionally omitted.

## Prototype

```bash
cd /mnt/afs/UMO_debug/motionmillion272_to_kimodo273
bash scripts/run_prototype.sh
```

Prototype output:

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_prototype
```

Each visual uses the representation-specific rule:

- left: MotionStreamer root integration plus its 22-joint position channels;
- right: official Kimodo inverse plus official SMPLX22 FK;
- both: true `Y=0` ground, world XYZ axes, root trajectory, and face/heading.

No render-only ground alignment is applied in this first prototype, so
penetration or scale errors stay visible.

The fixed-rig ground policy audit compares raw source root-Y, source support-foot
alignment, and target clip-global floor alignment on one deterministic sample
from every physical source group plus regression anchors:

```bash
PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.ground_policy_audit \
  --render-count 6
```

The final policy decision is also checked on 16 evenly spaced clips per source
group (no rendering) with `--samples-per-group 16 --render-count 0`. Its
artifact is:

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_ground_policy_audit_stratified16
```

All 1,066 clips passed. Preserving raw source pelvis-Y produced 424,805 target
joint values below `-1 cm`; target-global-min produced zero. Mean contact F1
changed from `0.8618` to `0.9081`, and mean source-support Y error changed from
`6.76 cm` to `0.634 cm`.

Audit JSON and GIFs:

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_ground_policy_audit
```

Across 79 source-stratified clips, preserving source pelvis-Y produced 27,516
joint values below `-1 cm`. Target clip-global alignment produced zero values
below the floor. The chosen policy exactly repeats MotionStreamer's source
preprocessing convention, but evaluates the floor after FK on the target
Kimodo skeleton.

## Full conversion

The full pipeline uses deterministic inventory shards, atomic `.npy` writes,
per-shard manifests/statistics, and `--resume` validation. Within each shard,
source-group blocks use a deterministic per-shard rotation. This keeps the same
physical inventory while preventing parallel workers from all writing one AFS
directory at the same time.

```bash
cd /mnt/afs/UMO_debug/motionmillion272_to_kimodo273
NUM_SHARDS=128 MAX_PARALLEL=32 bash scripts/run_full_parallel.sh
```

Monitor a running conversion from atomic heartbeat files:

```bash
PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.monitor \
  --started-at 2026-08-15T08:11:47+08:00
```

Raw regression intermediate:

```text
/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22
```

Do not merge that raw intermediate into a Kimodo training corpus: it preserves
pelvis height from heterogeneous source skeleton geometry, so the fixed Kimodo
feet can penetrate the floor and bias contact labels.

After the raw pass aggregates successfully, run the target-grounded pass:

```bash
cd /mnt/afs/UMO_debug/motionmillion272_to_kimodo273
NUM_SHARDS=128 MAX_PARALLEL=32 bash scripts/run_ground_full_parallel.sh
```

For unattended execution, `scripts/run_ground_after_raw.sh` waits for the raw
aggregate and starts grounded-v2 only after raw count/failure reconciliation,
the 1,066-clip policy audit, and the full unit suite pass.

Final training output and loader default:

```text
/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22_target_grounded_v2
```

The completed 2026-08-15 run contains 1,729,116 valid motions and
261,331,969 frames. Sixteen deterministically invalid source arrays were
excluded (four non-finite files and twelve empty `[0,272]` files); no failure
on a valid finite input remains unresolved. The official 60--300-frame split
contains 700,903 train, 43,291 validation, and 131,819 test motions.

Full-run QA passed:

- 1,024 raw clips independently recomputed from source 272 with exactly zero
  saved-versus-recomputed elementwise error;
- 1,024 final clips independently regrounded with exact array equality;
- full-corpus floor error and protected-channel error are both exactly zero;
- 6,784 clips replayed through official Kimodo inverse/FK, with maximum
  constant-shift FK error `2.38e-7 m`;
- 16 source-stratified and numeric-outlier GIFs rendered with zero missing.

The complete Chinese handoff, including absolute paths, rejected-source
adjudication, extrema analysis, loader smoke results, and visual conclusions,
is in [`FULL_CONVERSION_REPORT_ZH.md`](FULL_CONVERSION_REPORT_ZH.md).

Default `stats/Mean.npy` and `stats/Std.npy` use the official
`t2m_60_300/train.txt` scope. Statistics over every physical motion are also
saved under `stats/all_physical/`.

The converter never repairs an empty, malformed, unreadable, or non-finite 272
array by zero filling or interpolation. Final aggregation independently reloads
every failed source path. Deterministically invalid inputs are excluded and
listed in `source_rejections.jsonl`; any failure on a valid finite `[T,272]`
array remains unresolved and blocks aggregation. `splits/all_physical.txt`
contains every successfully converted physical motion and excludes rejected
sources. Every copied train/val/test split is filtered by the same successful
manifest, so no split can reference a missing converted file.

## Loading

```python
from motionmillion272_to_kimodo273.dataset import MotionMillionKimodo273TorchDataset

dataset = MotionMillionKimodo273TorchDataset(
    "/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22_target_grounded_v2",
    split="train",
    normalized=True,
)
item = dataset[0]
motion = item["motion"]  # [T,273], float32
```

The loader resolves normal MotionMillion captions below `texts/` and maps both
`BABEL/...` and `Mirror_BABEL/...` IDs to
`272-dim-BABEL/texts/<clip>.txt`.

Load every successfully converted physical motion and normalize with physical
dataset statistics:

```python
dataset = MotionMillionKimodo273TorchDataset(
    "/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22_target_grounded_v2",
    split="all_physical",
    normalized=True,
    stats_scope="all_physical",
)
```

After both full passes, run an independent sampled recomputation audit on the
raw conversion and a grounded invariant audit on the final corpus:

```bash
PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.semantic_audit \
  --num-shards 128 \
  --samples-per-shard 8 \
  --write-json /mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_full_semantic_audit.json

PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.ground_semantic_audit \
  --num-shards 128 \
  --samples-per-shard 8 \
  --write-json /mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_grounded_full_semantic_audit.json

PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.final_visual_audit
```

The final visual audit renders all 12 cross-source prototype anchors plus the
largest per-clip numeric candidates from the full aggregate. Every GIF shows
the true `Y=0` ground, world XYZ axes, trajectories, and facing/heading, with
each representation decoded by its own rules.

Completed visual artifacts:

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_final_visual_qa
```

This directory also contains contact sheets and the official Kimodo
SMPLX22 identity-FK neutral rest-pose image. Numeric extrema are retained in
the exhaustive corpus and reported rather than silently filtered; the largest
examples were traced back to the same high-altitude, long-trajectory, or
teleport behavior in the source 272 arrays.

## Regression anchor

`MotionUnion/humanml/M011875_0.npy` is byte-identical to the archived
HumanML3D 272 source. Its temporary HY201 tensor and final Kimodo273 tensor are
both bitwise identical to the previously audited HumanML3D archive. The test is
kept in `tests/test_conversion.py`.
