"""PyTorch Dataset 2.5D cho BraTS 2020 (ghép S lát lân cận dọc trục Z thành 4*S kênh)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.brats2d_dataset import (
    apply_brain_intensity_aug,
    build_train_geometric_augmenter,
    prepare_mmap_cache,
)


def extract_25d_stack(img_mmap: np.ndarray, z: int, num_slices: int) -> np.ndarray:
    """
    Trích cụm S lát lân cận quanh lát tâm z với kẹp biên [0, Z-1].
    Đầu vào img_mmap: [Z, C, H, W] -> đầu ra float32 [S * C, H, W].
    Thứ tự kênh: lát z-k (4 chuỗi), ..., lát z (4 chuỗi), ..., lát z+k (4 chuỗi).
    """
    if num_slices < 1 or num_slices % 2 == 0:
        raise ValueError(f"num_slices phải là số nguyên lẻ >= 1, nhận được: {num_slices}")
    num_z = int(img_mmap.shape[0])
    if num_slices == 1:
        return np.array(img_mmap[z], dtype=np.float32)

    half = num_slices // 2
    z_indices = np.clip(np.arange(z - half, z + half + 1), 0, num_z - 1)
    stack = np.array(img_mmap[z_indices], dtype=np.float32)  # [S, C, H, W]
    s, c, h, w = stack.shape
    return stack.reshape(s * c, h, w)


class BraTS25DDataset(Dataset):
    """
    Dataset trả về cụm S lát axial (float32 [4*S, 224, 224], mask lát tâm [1, 224, 224], case_id, z).
    Khi num_slices=1, hành vi tương đương hoàn toàn với BraTS2DDataset.
    Khi aug_cfg là None hoặc rỗng {}, tắt hoàn toàn augmentation (phục vụ Ablation).
    """

    def __init__(
        self,
        cache_dir: Path,
        manifest: dict[str, dict[str, Any]],
        case_ids: list[str],
        num_slices: int = 3,
        is_train: bool = False,
        aug_cfg: dict[str, Any] | None = None,
        neg_slice_ratio: float = 1.0,
        brain_only: bool = False,
        seed: int = 42,
    ) -> None:
        if num_slices < 1 or num_slices % 2 == 0:
            raise ValueError(f"num_slices phải là số nguyên lẻ >= 1, nhận được: {num_slices}")

        self.cache_dir = Path(cache_dir)
        self.manifest = manifest
        self.case_ids = list(case_ids)
        self.num_slices = int(num_slices)
        self.is_train = is_train
        self.aug_cfg = aug_cfg if aug_cfg else None
        self.neg_slice_ratio = float(neg_slice_ratio)
        self.brain_only = brain_only
        self.base_seed = seed

        self.geo_aug = (
            build_train_geometric_augmenter(self.aug_cfg)
            if (is_train and self.aug_cfg is not None)
            else None
        )
        self.pos_samples: list[tuple[str, int]] = []
        self.neg_samples: list[tuple[str, int]] = []
        self.samples: list[tuple[str, int]] = []

        for cid in self.case_ids:
            info = self.manifest[cid]
            num_z = int(info["num_slices_z"])
            has_tumor = info["slice_has_tumor"]
            has_brain = info["slice_has_brain"]
            for z in range(num_z):
                if self.brain_only and not has_brain[z]:
                    continue
                if has_tumor[z]:
                    self.pos_samples.append((cid, z))
                else:
                    self.neg_samples.append((cid, z))

        self.resample_epoch(epoch=0)

    def resample_epoch(self, epoch: int) -> None:
        """Lấy mẫu lại tập lát âm (không có u) mỗi epoch khi train; val/test luôn giữ 100% lát."""
        if not self.is_train or self.neg_slice_ratio >= 1.0:
            self.samples = self.pos_samples + self.neg_samples
            if not self.is_train:
                self.samples.sort(key=lambda x: (x[0], x[1]))
            return

        rng = np.random.default_rng(self.base_seed + epoch)
        n_neg = max(0, int(round(len(self.neg_samples) * self.neg_slice_ratio)))
        if n_neg > 0 and self.neg_samples:
            chosen_idx = rng.choice(len(self.neg_samples), size=n_neg, replace=False)
            sampled_neg = [self.neg_samples[int(i)] for i in chosen_idx]
        else:
            sampled_neg = []
        self.samples = self.pos_samples + sampled_neg

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        cid, z = self.samples[idx]
        img_mmap = np.load(self.cache_dir / f"{cid}_img.npy", mmap_mode="r")
        msk_mmap = np.load(self.cache_dir / f"{cid}_msk.npy", mmap_mode="r")

        # [4*S, H, W] float32 và mask lát tâm [H, W] uint8
        img = extract_25d_stack(img_mmap, z, self.num_slices)
        msk = np.array(msk_mmap[z], dtype=np.uint8)

        if self.is_train and self.geo_aug is not None and self.aug_cfg is not None:
            # Áp dụng CÙNG phép biến đổi hình học cho cả S lát (4*S kênh) và mask lát tâm
            hwc = np.transpose(img, (1, 2, 0))
            augmented = self.geo_aug(image=hwc, mask=msk)
            img = np.transpose(augmented["image"], (2, 0, 1)).astype(np.float32)
            msk = augmented["mask"]

            rng = np.random.default_rng()
            img = apply_brain_intensity_aug(img, rng, self.aug_cfg)

        img_tensor = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
        msk_tensor = torch.from_numpy(np.ascontiguousarray(msk, dtype=np.float32)).unsqueeze(0)
        return img_tensor, msk_tensor, cid, int(z)


__all__ = ["BraTS25DDataset", "extract_25d_stack", "prepare_mmap_cache"]
