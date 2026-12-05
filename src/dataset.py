
"""
dataset.py
----------
NYU Depth V2 dataset utilities for the revised COMPVIS project.

Key design choices:
1. Training mode:
   - RGB and depth are resized to model/training resolution, default 518x518.
   - RGB is normalized with ImageNet statistics.
   - Optional light augmentation is applied only in training.

2. Evaluation mode:
   - RGB and ground-truth depth are kept at native NYU resolution: 480x640.
   - No normalization is applied by the dataset.
   - Model wrappers/evaluation code will handle model-specific resizing.
   - Metrics should be computed at native resolution after resizing predictions back to 480x640.

NYU .mat orientation verified in Colab:
    images: (1449, 3, 640, 480) uint8
    depths: (1449, 640, 480) float32

After loading:
    images -> (1449, 480, 640, 3)
    depths -> (1449, 480, 640)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import h5py
import numpy as np
import scipy.io
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

NYU_NATIVE_H = 480
NYU_NATIVE_W = 640

DEFAULT_TRAIN_H = 518
DEFAULT_TRAIN_W = 518

MIN_DEPTH = 1e-3
MAX_DEPTH = 10.0

# Standard NYU/Eigen crop at native 480x640 resolution:
# top, left, bottom, right
EIGEN_CROP = (20, 24, 460, 616)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# Split container
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SplitIndices:
    train: list[int]
    val: list[int]
    test: list[int]


# --------------------------------------------------------------------------- #
# Raw NYU loading
# --------------------------------------------------------------------------- #

def load_nyu_arrays(mat_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load NYU Depth V2 labeled subset from HDF5 .mat.

    Args:
        mat_path: path to nyu_depth_v2_labeled.mat

    Returns:
        images: uint8 array, shape (N, 480, 640, 3)
        depths: float32 array, shape (N, 480, 640), units: meters
    """
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"NYU .mat file not found: {mat_path}")

    with h5py.File(mat_path, "r") as f:
        if "images" not in f or "depths" not in f:
            raise KeyError(f"Expected keys 'images' and 'depths' in {mat_path}")

        # Verified raw shapes:
        # images: (N, 3, 640, 480) -> (N, 480, 640, 3)
        # depths: (N, 640, 480)    -> (N, 480, 640)
        images = np.array(f["images"], dtype=np.uint8).transpose(0, 3, 2, 1)
        depths = np.array(f["depths"], dtype=np.float32).transpose(0, 2, 1)

    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Unexpected images shape after transpose: {images.shape}")

    if depths.ndim != 3:
        raise ValueError(f"Unexpected depths shape after transpose: {depths.shape}")

    if images.shape[0] != depths.shape[0]:
        raise ValueError(f"Image/depth count mismatch: {images.shape[0]} vs {depths.shape[0]}")

    if images.shape[1:3] != (NYU_NATIVE_H, NYU_NATIVE_W):
        raise ValueError(f"Unexpected native image size: {images.shape[1:3]}")

    if depths.shape[1:3] != (NYU_NATIVE_H, NYU_NATIVE_W):
        raise ValueError(f"Unexpected native depth size: {depths.shape[1:3]}")

    return images, depths


def load_split_indices(
    splits_path: str | Path,
    n_total: int = 1449,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> SplitIndices:
    """
    Load train/test split from splits.mat.

    If trainNdxs exists, use it as the official trainval pool.
    Then split trainNdxs into train/validation using fixed seed.

    NYU split indices are 1-based in .mat, converted to 0-based here.

    Args:
        splits_path: path to splits.mat
        n_total: total number of labeled pairs
        val_ratio: fraction of trainval images used for validation
        seed: random seed for train/val split

    Returns:
        SplitIndices(train, val, test)
    """
    splits_path = Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(f"splits.mat not found: {splits_path}")

    try:
        mat = scipy.io.loadmat(splits_path)
        test_raw = mat["testNdxs"].squeeze().astype(int)
        if "trainNdxs" in mat:
            trainval_raw = mat["trainNdxs"].squeeze().astype(int)
        else:
            trainval_raw = None
    except Exception:
        with h5py.File(splits_path, "r") as f:
            test_raw = np.array(f["testNdxs"]).squeeze().astype(int)
            trainval_raw = np.array(f["trainNdxs"]).squeeze().astype(int) if "trainNdxs" in f else None

    test_idx = (test_raw - 1).tolist()

    if trainval_raw is not None:
        trainval_idx = (trainval_raw - 1).tolist()
    else:
        test_set = set(test_idx)
        trainval_idx = [i for i in range(n_total) if i not in test_set]

    # Validation split from trainval pool
    rng = np.random.default_rng(seed)
    trainval_idx = list(trainval_idx)
    rng.shuffle(trainval_idx)

    n_val = int(len(trainval_idx) * val_ratio)
    val_idx = trainval_idx[:n_val]
    train_idx = trainval_idx[n_val:]

    # Validation checks
    all_idx = train_idx + val_idx + test_idx
    if min(all_idx) < 0 or max(all_idx) >= n_total:
        raise ValueError(f"Split indices out of range. min={min(all_idx)}, max={max(all_idx)}, n_total={n_total}")

    if len(set(test_idx)) != len(test_idx):
        raise ValueError("Duplicate indices found in test split.")

    if set(train_idx) & set(val_idx):
        raise ValueError("Train and validation splits overlap.")

    if set(train_idx) & set(test_idx):
        raise ValueError("Train and test splits overlap.")

    if set(val_idx) & set(test_idx):
        raise ValueError("Validation and test splits overlap.")

    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)


# --------------------------------------------------------------------------- #
# Mask helpers
# --------------------------------------------------------------------------- #

def make_valid_depth_mask(
    depth: torch.Tensor,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """
    Create valid depth mask.

    Args:
        depth: tensor with shape (..., H, W) or (..., 1, H, W), units: meters

    Returns:
        bool tensor with same shape as depth
    """
    return (depth > min_depth) & (depth < max_depth)


def make_eigen_crop_mask(
    height: int = NYU_NATIVE_H,
    width: int = NYU_NATIVE_W,
    crop: tuple[int, int, int, int] = EIGEN_CROP,
) -> torch.Tensor:
    """
    Create Eigen crop mask at a given resolution.

    For native NYU resolution 480x640, crop is:
        top=20, left=24, bottom=460, right=616

    Args:
        height: image height
        width: image width
        crop: (top, left, bottom, right)

    Returns:
        bool tensor, shape (1, height, width)
    """
    top, left, bottom, right = crop

    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError(f"Invalid crop {crop} for resolution {(height, width)}")

    mask = torch.zeros((1, height, width), dtype=torch.bool)
    mask[:, top:bottom, left:right] = True
    return mask


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class NYUDepthV2Dataset(Dataset):
    """
    NYU Depth V2 dataset.

    Modes:
        train:
            returns resized + ImageNet-normalized RGB and resized depth.
            Intended for supervised fine-tuning.

        eval:
            returns native RGB in [0,1] and native depth in meters.
            Intended for evaluation/calibration/visualization.

    Returned sample fields:
        train mode:
            image: normalized float tensor, shape (3, train_H, train_W)
            depth: float tensor, shape (1, train_H, train_W)
            index: int

        eval mode:
            image: float tensor in [0,1], shape (3, 480, 640)
            depth: float tensor, shape (1, 480, 640)
            index: int
            native_size: tensor [480, 640]
    """

    def __init__(
        self,
        mat_path: str | Path,
        indices: list[int],
        mode: Literal["train", "eval"],
        images: Optional[np.ndarray] = None,
        depths: Optional[np.ndarray] = None,
        train_size: tuple[int, int] = (DEFAULT_TRAIN_H, DEFAULT_TRAIN_W),
        augment: bool = False,
        color_jitter: bool = True,
    ):
        self.mat_path = Path(mat_path)
        self.indices = list(indices)
        self.mode = mode
        self.train_size = train_size
        self.augment = bool(augment)
        self.color_jitter = bool(color_jitter)

        if self.mode not in {"train", "eval"}:
            raise ValueError(f"mode must be 'train' or 'eval', got {self.mode}")

        if images is None or depths is None:
            self.images, self.depths = load_nyu_arrays(self.mat_path)
        else:
            self.images = images
            self.depths = depths

        if len(self.indices) == 0:
            raise ValueError("Dataset received empty indices.")

        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | int]:
        idx = int(self.indices[i])

        img_np = self.images[idx]  # (480, 640, 3), uint8
        dep_np = self.depths[idx]  # (480, 640), float32, meters

        if self.mode == "eval":
            # Native evaluation path: no resize, no ImageNet normalization.
            img_t = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
            dep_t = torch.from_numpy(dep_np).unsqueeze(0).float()

            return {
                "image": img_t,
                "depth": dep_t,
                "index": idx,
                "native_size": torch.tensor([NYU_NATIVE_H, NYU_NATIVE_W], dtype=torch.long),
            }

        # Training path: resize to train_size and normalize RGB.
        img_pil = Image.fromarray(img_np)
        dep_t = torch.from_numpy(dep_np).unsqueeze(0).float()

        train_h, train_w = self.train_size
        img_pil = img_pil.resize((train_w, train_h), Image.BILINEAR)

        # Depth is continuous. Bilinear is more appropriate than nearest for resizing
        # in-painted dense depth maps.
        dep_t = TF.resize(
            dep_t,
            size=(train_h, train_w),
            interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )

        if self.augment:
            img_pil, dep_t = self._augment_train(img_pil, dep_t)

        img_t = TF.to_tensor(img_pil)
        img_t = self.normalize(img_t)

        return {
            "image": img_t,
            "depth": dep_t,
            "index": idx,
        }

    def _augment_train(self, img_pil: Image.Image, dep_t: torch.Tensor):
        """
        Conservative augmentation for metric depth fine-tuning:
        - random horizontal flip
        - optional mild color jitter

        We intentionally avoid random crop-resize by default because it can
        change apparent scale cues while leaving metric depth unchanged.
        """
        if torch.rand(()) > 0.5:
            img_pil = TF.hflip(img_pil)
            dep_t = TF.hflip(dep_t)

        if self.color_jitter:
            jitter = T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)
            img_pil = jitter(img_pil)

        return img_pil, dep_t


# --------------------------------------------------------------------------- #
# Dataset / DataLoader factories
# --------------------------------------------------------------------------- #

def build_datasets(
    mat_path: str | Path,
    splits_path: str | Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    train_size: tuple[int, int] = (DEFAULT_TRAIN_H, DEFAULT_TRAIN_W),
    load_to_memory: bool = True,
):
    """
    Build train/eval datasets.

    Returns:
        datasets: dict with keys:
            train_resized
            val_resized
            val_native
            test_native
        splits: SplitIndices
    """
    splits = load_split_indices(splits_path, val_ratio=val_ratio, seed=seed)

    if load_to_memory:
        print(f"[dataset] Loading NYU arrays once from: {mat_path}")
        images, depths = load_nyu_arrays(mat_path)
        print(f"[dataset] Loaded arrays: images={images.shape}, depths={depths.shape}")
    else:
        images, depths = None, None

    train_resized = NYUDepthV2Dataset(
        mat_path=mat_path,
        indices=splits.train,
        mode="train",
        images=images,
        depths=depths,
        train_size=train_size,
        augment=True,
    )

    val_resized = NYUDepthV2Dataset(
        mat_path=mat_path,
        indices=splits.val,
        mode="train",
        images=images,
        depths=depths,
        train_size=train_size,
        augment=False,
    )

    val_native = NYUDepthV2Dataset(
        mat_path=mat_path,
        indices=splits.val,
        mode="eval",
        images=images,
        depths=depths,
        train_size=train_size,
        augment=False,
    )

    test_native = NYUDepthV2Dataset(
        mat_path=mat_path,
        indices=splits.test,
        mode="eval",
        images=images,
        depths=depths,
        train_size=train_size,
        augment=False,
    )

    datasets = {
        "train_resized": train_resized,
        "val_resized": val_resized,
        "val_native": val_native,
        "test_native": test_native,
    }

    print(
        "[dataset] Split sizes -> "
        f"train={len(splits.train)}, val={len(splits.val)}, test={len(splits.test)}"
    )

    return datasets, splits


def build_loaders(
    mat_path: str | Path,
    splits_path: str | Path,
    batch_size_train: int = 4,
    batch_size_eval: int = 2,
    num_workers: int = 0,
    val_ratio: float = 0.15,
    seed: int = 42,
    train_size: tuple[int, int] = (DEFAULT_TRAIN_H, DEFAULT_TRAIN_W),
):
    """
    Build DataLoaders for revised workflow.

    num_workers defaults to 0 to avoid duplicating large HDF5-loaded arrays
    in Colab. You may increase it if RAM behavior is stable.
    """
    datasets, splits = build_datasets(
        mat_path=mat_path,
        splits_path=splits_path,
        val_ratio=val_ratio,
        seed=seed,
        train_size=train_size,
        load_to_memory=True,
    )

    train_loader = DataLoader(
        datasets["train_resized"],
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_train_loader = DataLoader(
        datasets["val_resized"],
        batch_size=batch_size_train,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_eval_loader = DataLoader(
        datasets["val_native"],
        batch_size=batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    test_eval_loader = DataLoader(
        datasets["test_native"],
        batch_size=batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    loaders = {
        "train": train_loader,
        "val_train": val_train_loader,
        "val_eval": val_eval_loader,
        "test_eval": test_eval_loader,
    }

    return loaders, datasets, splits


# --------------------------------------------------------------------------- #
# Backward-compatible names
# --------------------------------------------------------------------------- #

# Old code imported NYUDepthV2 and get_loaders.
# Keep aliases so older notebooks do not immediately break.
NYUDepthV2 = NYUDepthV2Dataset

def make_splits(
    splits_path: str | Path,
    n_total: int = 1449,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    splits = load_split_indices(
        splits_path=splits_path,
        n_total=n_total,
        val_ratio=val_ratio,
        seed=seed,
    )
    return splits.train, splits.val, splits.test


def get_loaders(
    mat_path: str | Path,
    splits_path: str | Path,
    batch_size: int = 4,
    num_workers: int = 0,
    img_size: tuple[int, int] = (DEFAULT_TRAIN_H, DEFAULT_TRAIN_W),
    val_ratio: float = 0.15,
    seed: int = 42,
):
    loaders, _, _ = build_loaders(
        mat_path=mat_path,
        splits_path=splits_path,
        batch_size_train=batch_size,
        batch_size_eval=batch_size,
        num_workers=num_workers,
        val_ratio=val_ratio,
        seed=seed,
        train_size=img_size,
    )
    return loaders["train"], loaders["val_train"], loaders["test_eval"]
