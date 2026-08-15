# MotionMillion 272 -> Kimodo-like 273 全量转换报告

日期：2026-08-15

## 1. 最终结论

可训练的最终数据集已经完成：

```text
/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22_target_grounded_v2
```

结果为：

- 源 `.npy`：1,729,132 条；
- 成功转换：1,729,116 条；
- 确定坏源并排除：16 条；
- 合法有限 `[T,272]` 上的未解决转换失败：0 条；
- 成功数据总帧数：261,331,969；
- FPS：30；
- 输出：未归一化 `float32 [T,273]`；
- final floor、受保护通道、旋转和 root 语义检查全部通过。

不要用下面这个 raw 中间结果直接训练：

```text
/mnt/afs/mogo_base/datasets/MotionMillion/kimodo273_from_motionstreamer272_smplx22
```

raw 结果保留异构源 skeleton 的 pelvis-Y。换成 Kimodo 固定
SMPLX22 skeleton 做 FK 后，有 354,659 段低于 `Y=-10 cm`，其中 6,246
段低于 `Y=-20 cm`，会污染 floor/contact 语义。最终目录已经完成目标
skeleton grounding 和 contact 重算。

## 2. 转换范围

MotionMillion 根目录：

```text
/mnt/afs/MotionMillion
```

本次只递归转换物理 272 表示树：

```text
/mnt/afs/MotionMillion/motion_272rpr
```

没有递归处理顶层下载仓库、SMPL 参数缓存或数据预处理缓存，因为它们不是
最终 272 表示，且会造成重复。`motion_272rpr` 中的 original、官方
`Mirror_*`、BABEL 和 PhantomDance 均按物理文件清单纳入。

全量范围以物理 `.npy` inventory 为准，不以某一个旧 split 为准。所有
source split 都在成功 manifest 上重建。

## 3. 表示和坐标语义

### 3.1 MotionStreamer 272 输入

```text
[0:2]     root horizontal velocity，XZ，每帧位移
[2:8]     heading delta，MotionStreamer row-6D
[8:74]    22x3 heading-local joint positions
[74:140]  22x3 local joint velocities
[140:272] 22x6 local joint rotations，MotionStreamer row-6D
```

root XZ 需要结合累计 heading 后积分；Y 取 position root 的高度。
MotionStreamer row-6D 表示旋转矩阵的前两行，不能直接复制到 Kimodo
cont6d。

### 3.2 最终 Kimodo-like 273 输出

```text
[0:3]     smooth_root_pos
[3:5]     global_root_heading = [cos(theta), sin(theta)]
[5:71]    local_joints_positions，22x3
[71:203]  global_rot_data，22x6 Kimodo cont6d
[203:269] global joint velocities，22x3，m/s
[269:273] contacts [left_ankle,left_foot,right_ankle,right_foot]
```

固定约定：

- 右手系；
- `Y+` 向上；
- `XZ` 为地面；
- 单位为米，速度单位为米/秒；
- canonical zero heading 面朝 `+Z`；
- 不做首帧 heading canonicalization；
- 不在离线转换中做随机 heading augmentation；
- 帧数、30 FPS 和源 frame-0 XZ/heading 均保留。

随机 heading augmentation 是训练策略，不属于本次离线转换。

### 3.3 rest pose

输出使用 Kimodo 官方固定 `SMPLXSkeleton22` neutral template。22 个 local
rotation 全为 identity 时，官方 FK 得到该 neutral rest pose；它是
Y-up、canonical `+Z` forward 的标准 SMPL/SMPL-X 系列参考框架。

rest-pose 图：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_final_visual_qa/kimodo_smplx22_neutral_rest_pose.png
```

MotionMillion 272 的位置通道来自多个源 skeleton，而 273 rotation/FK
统一使用固定 Kimodo SMPLX22。全量 source-position 与 target-FK 的平均
MPJPE 为 3.54 cm；这是骨长 retarget 差异，不是旋转转换误差。

## 4. 实际转换流程

1. 按 MotionStreamer 规则累计 heading、积分 root XZ，并恢复 source
   22-joint positions 和 22 个 local rotations。
2. 旋转先恢复为 `3x3` matrix，再编码为正确的 Kimodo cont6d；中间内存
   路径与已归档的 `272 -> HY201 -> Kimodo273` 数值路径一致，但不写
   HY201 文件。
3. 使用 Kimodo 官方 SMPLX22 FK 得到 global rotations/positions。
4. 使用官方 hip-heading、ADMM smooth-root、velocity 和 foot-contact
   operator 打包 273 通道。
5. 对每个 clip 的目标 SMPLX22 FK 全帧、全关节求 `min_y`，用一个
   clip-constant `delta_y` 将其平移到 `Y=0`。
6. 只修改 smooth-root Y 和 22 个 local-position Y；随后按官方 Kimodo
   规则重算 4 个 contact。XZ、heading、rot6d、velocity 和时长不变。

最终 grounding policy 名称：

```text
target_smplx22_clip_global_min_y_zero
```

Kimodo ADMM 对 `T<5` 数学奇异。本仓库对 4,542 条短片使用确定性的
`identity_xz_for_t_lt_5` 扩展；它们均不在官方 60--300 train split 中。

## 5. 数据目录与 split/stats

```text
<final_root>/motions/<source-relative-path>.npy
<final_root>/manifest.jsonl
<final_root>/splits/all_physical.txt
<final_root>/splits/version1/t2m_60_300/{train,val,test,all}.txt
<final_root>/stats/Mean.npy
<final_root>/stats/Std.npy
<final_root>/stats/t2m_60_300_train/{Mean,Std}.npy
<final_root>/stats/all_physical/{Mean,Std}.npy
<final_root>/source_rejections.jsonl
<final_root>/unresolved_failures.jsonl
<final_root>/conversion_summary.json
```

计数：

```text
all_physical  1,729,116
train           700,903
val              43,291
test            131,819
t2m all         876,766
```

默认 `stats/Mean.npy`、`stats/Std.npy` 与
`stats/t2m_60_300_train/` 完全相同。使用 `all_physical` 训练时，应显式
选择 `stats_scope="all_physical"`。

文本没有复制一份到 final 目录。普通 caption 从
`/mnt/afs/MotionMillion/texts` 读取；BABEL/Mirror_BABEL fallback 到
`/mnt/afs/MotionMillion/272-dim-BABEL/texts`。

## 6. 坏源裁决

最终聚合会独立重载每个 worker failure。只有可重复确认的源数据问题才进入
`source_rejections.jsonl`；合法有限 `[T,272]` 上的失败会阻断聚合。

排除的 16 条为：

- 4 条 non-finite：original/Mirror 的
  `MotionUnion/game_motion/subset_8/{000144,000147}.npy`，每条包含
  66,530 个非有限值；
- 12 条空数组 `[0,272]`：original/Mirror 下 HumanML 的
  `{000912_0,002398_2,010305_0,M000912_0,M002398_2,M010305_0}.npy`。

`unresolved_failures.jsonl` 为 0 行。上述坏源本来就不在官方
60--300 split 中；`all_physical.txt` 根据成功 manifest 重建，因此也不包含
它们。

## 7. 数值和语义 QA

### 7.1 全量不变量

```text
files successful                         1,729,116
frames                                  261,331,969
floor_abs_err_max_m                               0
protected_channel_abs_err_max                      0
heading_norm_abs_err_max                    5.96e-8
rot6d column norm abs error max             4.77e-7
rot6d column dot abs max                     5.96e-7
root channel vs official inverse error              0
FK replay clips                                 6,784
FK constant-Y replay error max              2.38e-7 m
vertical shift algebra error max            9.54e-7 m
non-binary contact values                           0
```

grounding `delta_y`：mean `+0.06755 m`，std `0.03986 m`，min
`-0.46471 m`，max `+0.27605 m`。共 67,418,355 个 contact 值因固定
target skeleton grounding 而重算改变。

### 7.2 独立重算审计

raw 272 -> 273：128 shard x 8 条，共 1,024 条：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_full_semantic_audit.json
```

- saved vs recomputed max error：0；
- source local rotation vs Kimodo inverse：`4.77e-7`；
- source root vs Kimodo inverse：`1.19e-7 m`；
- 状态：PASS。

final grounding：128 shard x 8 条，共 1,024 条：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_grounded_full_semantic_audit.json
```

- 1,024/1,024 重算结果与保存数组精确相等；
- floor error：0；
- protected-channel error：0；
- 状态：PASS。

grounding policy 的 1,066 条 source-stratified 审计：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_ground_policy_audit_stratified16
```

- 1,066/1,066 成功；
- target-global-min 后低于 `-1 cm` 的 joint 值：0；
- contact F1：raw `0.8618` -> final policy `0.9081`；
- source-support Y MAE：`6.76 cm` -> `0.634 cm`。

## 8. extrema / 源数据异常分析

全量输出全部 finite。以下是需要知道的长尾，不是转换器产生 NaN 或通道错位：

### 8.1 高速度/瞬移

- `velocity_abs_max > 50 m/s`：64 条，其中 train 22 条；
- `velocity_abs_max > 100 m/s`：4 条，其中 train 2 条；
- 最大值 `144.92 m/s`：
  `MotionUnion/game_motion/subset_10/000011.npy`。

该样本源 272 在 frame 99 附近的 root 一帧跳变 `5.411 m`；30 FPS 下正好
对应约 `162.4 m/s` 的 joint speed。source272 和 final273 同时发生跳变，
因此是 game-motion 的源侧 teleport/动作语义，不是转换新增。

聚焦图：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_final_visual_qa/contact_sheets/MotionUnion__game_motion__subset_10__000011__teleport_focus_frames47_54.jpg
```

### 8.2 高空 CombatMotion

- `local_position_abs_max > 20 m`：66 条，全部来自 original/Mirror
  CombatMotion，其中 train 39 条；
- top：`Mirror_MotionUnion/CombatMotion_seperate/CMP007955_2.npy`，
  `29.59 m`。

源 272 本身的 root-Y 为 `0.93 .. 28.45 m`，源 local-position max 为
`29.43 m`。GIF 中人物从约 28 m 高空下降；两种表示一致。这是源动作的
高空/falling 内容，不是 local-position 通道爆炸。

### 8.3 HuMMan 长距离漂移

`MotionUnion/humman/Lie_on_your_back_leg_alternately_Scissor_Kick_1_clip1.npy`
的 smooth-root abs max 为 `40.51 m`。源 272 root 同样沿 Z 移动约
40.47 m，因此属于源轨迹长尾/漂移。该 clip 有 608 帧，不在默认
60--300 train split 中。

### 8.4 大 grounding shift

- `abs(delta_y) > 0.25 m`：16 条，其中 train 10 条；
- `abs(delta_y) > 0.4 m`：8 条，其中 train 4 条，均为 HumanML family；
- top：`MotionUnion/humanml/003148_1.npy`，`delta_y=-0.46471 m`。

该项是 source skeleton 的位置地面与固定 target SMPLX22 FK 地面的差异。
视觉中姿态、面朝向和 XZ 对齐，final target feet 正确落在 `Y=0`；它不表示
rot6d 或坐标轴错误。

本次目标是“整个 MotionMillion”的无损语义转换，因此没有用主观阈值静默
删除 finite 长尾。官方 split 原样保留；如果下游只训练自然日常动作，应按
任务定义额外过滤 teleport/game/high-altitude 类别，而不是修改 273 转换规则。
完整 top-20 指标在 final `conversion_summary.json` 的
`top_clip_metrics` 中。

## 9. 视觉 QA

最终 GIF、contact sheet、summary 和 rest pose：

```text
/mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_final_visual_qa
```

共 16/16 GIF，0 缺失。每个 GIF：

- 左：严格按 MotionStreamer272 的 position recovery + root integration；
- 右：严格按 Kimodo official inverse + SMPLX22 FK；
- 都显示真实 `Y=0` 地面、世界 XYZ、root/smooth-root 轨迹和 face/heading；
- 没有 render-only ground alignment。

目视结论：HumanML3D、BABEL、AIST、InterHuman、Inter-X、MotionGV、
PhantomDance 和 CombatMotion anchors 的姿态、轨迹、尺度与 heading 对齐。
source/final 的小骨长差异来自统一 SMPLX22 retarget。四类 extrema 的异常运动
都可在 source272 同步复现。

## 10. 加载和训练

代码仓库：

```text
/mnt/afs/UMO_debug/motionmillion272_to_kimodo273
```

```python
from motionmillion272_to_kimodo273.dataset import (
    MotionMillionKimodo273TorchDataset,
    collate_motion_batch,
)

root = (
    "/mnt/afs/mogo_base/datasets/MotionMillion/"
    "kimodo273_from_motionstreamer272_smplx22_target_grounded_v2"
)

dataset = MotionMillionKimodo273TorchDataset(
    root,
    split="train",
    normalized=True,
)

item = dataset[0]
motion = item["motion"]       # torch.float32 [T,273]
length = item["length"]
captions = item["captions"]
```

加载全部物理动作时：

```python
dataset = MotionMillionKimodo273TorchDataset(
    root,
    split="all_physical",
    normalized=True,
    stats_scope="all_physical",
)
```

实测结果：train 700,903 条，all_physical 1,729,116 条；归一化样本 finite；
`collate_motion_batch` 的 padding/mask/length 一致；BABEL caption fallback
实测可读。

## 11. 复现命令

```bash
cd /mnt/afs/UMO_debug/motionmillion272_to_kimodo273

# raw 数值回归中间层
NUM_SHARDS=128 MAX_PARALLEL=32 bash scripts/run_full_parallel.sh

# target-SMPLX22 grounded final
NUM_SHARDS=128 MAX_PARALLEL=32 bash scripts/run_ground_full_parallel.sh

# 独立审计
PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.semantic_audit \
  --num-shards 128 --samples-per-shard 8 \
  --write-json /mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_full_semantic_audit.json

PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.ground_semantic_audit \
  --num-shards 128 --samples-per-shard 8 \
  --write-json /mnt/afs/UMO_debug/eval_runs/motionmillion272_to_kimodo273_grounded_full_semantic_audit.json

PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python \
  -m motionmillion272_to_kimodo273.final_visual_audit
```

转换命令支持原子写入和 `--resume`。任何已有损坏或语义不一致的输出会在
resume 时重算，而不是盲目跳过。
