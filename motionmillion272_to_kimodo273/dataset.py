"""NumPy and PyTorch loaders for converted MotionMillion Kimodo273 motions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .convert_core import DIM_KIMODO273
from .grounding import DEFAULT_GROUNDED_OUTPUT_ROOT
from .inventory import DEFAULT_MOTIONMILLION_ROOT


class MotionMillionKimodo273Dataset:
    def __init__(
        self,
        root: str | Path = DEFAULT_GROUNDED_OUTPUT_ROOT,
        *,
        split: str = "train",
        split_protocol: str = "t2m_60_300",
        normalized: bool = False,
        stats_scope: str = "t2m_60_300_train",
        text_root: str | Path | None = DEFAULT_MOTIONMILLION_ROOT / "texts",
        babel_text_root: str | Path | None = DEFAULT_MOTIONMILLION_ROOT
        / "272-dim-BABEL"
        / "texts",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.motion_root = self.root / "motions"
        if split == "all_physical":
            self.split_path = self.root / "splits" / "all_physical.txt"
        else:
            self.split_path = (
                self.root / "splits" / "version1" / split_protocol / f"{split}.txt"
            )
        if not self.split_path.is_file():
            raise FileNotFoundError(self.split_path)
        with self.split_path.open("r", encoding="utf-8") as handle:
            self.motion_ids = [line.strip() for line in handle if line.strip()]
        self.normalized = normalized
        self.text_root = (
            Path(text_root).expanduser().resolve() if text_root is not None else None
        )
        self.babel_text_root = (
            Path(babel_text_root).expanduser().resolve()
            if text_root is not None and babel_text_root is not None
            else None
        )
        self.mean = None
        self.std = None
        if normalized:
            stats_roots = {
                "t2m_60_300_train": self.root / "stats" / "t2m_60_300_train",
                "train": self.root / "stats" / "t2m_60_300_train",
                "all_physical": self.root / "stats" / "all_physical",
            }
            if stats_scope not in stats_roots:
                raise ValueError(
                    f"Unknown stats_scope {stats_scope!r}; expected one of "
                    f"{sorted(stats_roots)}"
                )
            stats_root = stats_roots[stats_scope]
            self.mean = np.load(stats_root / "Mean.npy").astype(np.float32)
            self.std = np.load(stats_root / "Std.npy").astype(np.float32)
            if self.mean.shape != (DIM_KIMODO273,) or self.std.shape != (
                DIM_KIMODO273,
            ):
                raise ValueError("Expected 273D Mean.npy and Std.npy")

    def __len__(self) -> int:
        return len(self.motion_ids)

    def _text(self, motion_id: str) -> list[str]:
        if self.text_root is None:
            return []
        candidates = [self.text_root / f"{motion_id}.txt"]
        family = Path(motion_id).parts[0]
        if family in {"BABEL", "Mirror_BABEL"} and self.babel_text_root is not None:
            candidates.append(self.babel_text_root / f"{Path(motion_id).name}.txt")
        captions: list[str] = []
        seen: set[str] = set()
        for path in candidates:
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    caption = line.strip().split("#", 1)[0].strip()
                    if caption and caption not in seen:
                        captions.append(caption)
                        seen.add(caption)
        return captions

    def __getitem__(self, index: int) -> dict[str, Any]:
        motion_id = self.motion_ids[index]
        path = self.motion_root / f"{motion_id}.npy"
        motion = np.load(path).astype(np.float32, copy=False)
        if motion.ndim != 2 or motion.shape[1] != DIM_KIMODO273:
            raise ValueError(f"Expected [T,273] at {path}, got {motion.shape}")
        if self.normalized:
            assert self.mean is not None and self.std is not None
            motion = (motion - self.mean) / self.std
        return {
            "motion_id": motion_id,
            "motion": motion,
            "length": int(motion.shape[0]),
            "captions": self._text(motion_id),
            "path": str(path),
        }


try:
    import torch
    from torch.utils.data import Dataset

    class MotionMillionKimodo273TorchDataset(Dataset):
        def __init__(self, *args, **kwargs) -> None:
            self.dataset = MotionMillionKimodo273Dataset(*args, **kwargs)

        def __len__(self) -> int:
            return len(self.dataset)

        def __getitem__(self, index: int) -> dict[str, Any]:
            item = self.dataset[index]
            item["motion"] = torch.from_numpy(item["motion"])
            return item

except ImportError:
    MotionMillionKimodo273TorchDataset = None  # type: ignore[assignment]


def collate_motion_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty batch")
    import torch

    lengths = torch.tensor([item["length"] for item in items], dtype=torch.long)
    maximum = int(lengths.max())
    motions = torch.zeros((len(items), maximum, DIM_KIMODO273), dtype=torch.float32)
    mask = torch.zeros((len(items), maximum), dtype=torch.bool)
    for index, item in enumerate(items):
        length = item["length"]
        motion = item["motion"]
        if not isinstance(motion, torch.Tensor):
            motion = torch.from_numpy(motion)
        motions[index, :length] = motion
        mask[index, :length] = True
    return {
        "motion": motions,
        "length": lengths,
        "mask": mask,
        "motion_id": [item["motion_id"] for item in items],
        "captions": [item["captions"] for item in items],
    }
