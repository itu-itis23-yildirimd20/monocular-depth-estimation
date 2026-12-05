
"""
calibration.py
--------------
Affine calibration and alignment utilities for monocular depth evaluation.

We support two mapping spaces:

1. depth:
       gt_depth ≈ a * pred + b
       pred_depth_calibrated = a * pred + b

2. inverse_depth:
       1 / gt_depth ≈ a * pred + b
       pred_depth_calibrated = 1 / (a * pred + b)

Why inverse_depth?
    MiDaS / DPT models often produce relative inverse-depth / disparity-like
    outputs rather than metric depth in meters. Therefore, calibration in
    inverse-depth space can be more appropriate for MiDaS. We do not assume this
    blindly; evaluation code should compare candidate mappings on validation set.

Expected tensor shapes:
    pred: (B, 1, H, W)
    gt:   (B, 1, H, W)
    mask: (B, 1, H, W)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional

import math
import torch

from metrics import ensure_b1hw, clamp_depth, MIN_DEPTH_DEFAULT, MAX_DEPTH_DEFAULT, EPS


MappingSpace = Literal["depth", "inverse_depth"]


# --------------------------------------------------------------------------- #
# Data structure
# --------------------------------------------------------------------------- #

@dataclass
class CalibrationParams:
    """
    Stores a global or per-image affine mapping.

    mapping_space:
        "depth":
            pred_depth = a * pred + b

        "inverse_depth":
            pred_inv_depth = a * pred + b
            pred_depth = 1 / pred_inv_depth
    """

    mapping_space: MappingSpace
    scale: float
    shift: float
    min_depth: float = MIN_DEPTH_DEFAULT
    max_depth: float = MAX_DEPTH_DEFAULT
    source: str = ""
    valid_pixels: int = 0
    clipped_fraction: Optional[float] = None
    val_abs_rel: Optional[float] = None
    val_rmse: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Least-squares accumulator
# --------------------------------------------------------------------------- #

@dataclass
class AffineFitAccumulator:
    """
    Streaming least-squares fit for y ≈ a*x + b.

    Normal equations:
        [sum(x^2) sum(x)] [a] = [sum(x*y)]
        [sum(x)   n     ] [b]   [sum(y)]

    This avoids storing all validation pixels in memory.
    """

    s_xx: float = 0.0
    s_x: float = 0.0
    s_xy: float = 0.0
    s_y: float = 0.0
    n: int = 0

    def update_xy(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """
        x and y must already be 1D tensors of valid pixels.
        """
        if x.numel() != y.numel():
            raise ValueError(f"x/y size mismatch: {x.numel()} vs {y.numel()}")

        if x.numel() == 0:
            return

        x = x.detach().float().reshape(-1)
        y = y.detach().float().reshape(-1)

        finite = torch.isfinite(x) & torch.isfinite(y)
        x = x[finite]
        y = y[finite]

        if x.numel() == 0:
            return

        self.s_xx += torch.sum(x * x).item()
        self.s_x += torch.sum(x).item()
        self.s_xy += torch.sum(x * y).item()
        self.s_y += torch.sum(y).item()
        self.n += int(x.numel())

    def solve(self, eps: float = 1e-12) -> tuple[float, float]:
        """
        Solve for a,b.

        Returns:
            scale, shift
        """
        if self.n <= 1:
            raise ValueError("Not enough valid pixels for affine fit.")

        denom = self.s_xx * self.n - self.s_x * self.s_x

        if abs(denom) < eps:
            raise ValueError(
                "Degenerate affine fit: denominator too small. "
                "Prediction may be nearly constant."
            )

        a = (self.s_xy * self.n - self.s_y * self.s_x) / denom
        b = (self.s_xx * self.s_y - self.s_x * self.s_xy) / denom
        return float(a), float(b)


# --------------------------------------------------------------------------- #
# Target construction and application
# --------------------------------------------------------------------------- #

def get_alignment_target(
    gt: torch.Tensor,
    mapping_space: MappingSpace,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
) -> torch.Tensor:
    """
    Return y target for affine fitting.

    depth:
        y = gt

    inverse_depth:
        y = 1 / gt
    """
    gt = ensure_b1hw(gt.float(), "gt")
    gt_safe = torch.clamp(gt, min=min_depth, max=max_depth)

    if mapping_space == "depth":
        return gt_safe

    if mapping_space == "inverse_depth":
        return 1.0 / torch.clamp(gt_safe, min=min_depth)

    raise ValueError(f"Unknown mapping_space: {mapping_space}")


def apply_affine_mapping(
    pred: torch.Tensor,
    params: CalibrationParams,
    return_unclamped: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Apply affine mapping to prediction.

    Args:
        pred: raw model output, shape (B,1,H,W)
        params: CalibrationParams
        return_unclamped:
            if True, return (depth_clamped, depth_unclamped_or_raw_depth)

    Returns:
        calibrated depth in meters, clamped to [min_depth, max_depth]
    """
    pred = ensure_b1hw(pred.float(), "pred")

    a = float(params.scale)
    b = float(params.shift)
    min_depth = float(params.min_depth)
    max_depth = float(params.max_depth)

    if params.mapping_space == "depth":
        depth_raw = a * pred + b
        depth_clamped = clamp_depth(depth_raw, min_depth=min_depth, max_depth=max_depth)
        if return_unclamped:
            return depth_clamped, depth_raw
        return depth_clamped

    if params.mapping_space == "inverse_depth":
        inv_raw = a * pred + b

        # Valid inverse-depth range corresponding to [min_depth, max_depth].
        # Since depth = 1 / inv:
        #   max depth -> min inverse depth
        #   min depth -> max inverse depth
        inv_min = 1.0 / max_depth
        inv_max = 1.0 / min_depth

        inv_clamped = torch.clamp(inv_raw, min=inv_min, max=inv_max)
        depth_raw = 1.0 / torch.clamp(inv_clamped, min=EPS)
        depth_clamped = clamp_depth(depth_raw, min_depth=min_depth, max_depth=max_depth)

        if return_unclamped:
            # For clipped fraction diagnostics, the raw depth after inverse mapping
            # is not well-defined when inv_raw <= 0, so return inv_raw separately.
            return depth_clamped, depth_raw
        return depth_clamped

    raise ValueError(f"Unknown mapping_space: {params.mapping_space}")


def compute_clipped_fraction_after_mapping(
    pred: torch.Tensor,
    params: CalibrationParams,
    mask: torch.Tensor,
) -> float:
    """
    Estimate fraction of valid pixels clipped by mapping.

    For depth-space:
        raw depth before clamp outside [min_depth, max_depth].

    For inverse-depth-space:
        raw inverse depth outside [1/max_depth, 1/min_depth].
    """
    pred = ensure_b1hw(pred.float(), "pred")
    mask = ensure_b1hw(mask.bool(), "mask")

    valid_count = int(mask.sum().item())
    if valid_count == 0:
        return float("nan")

    a = float(params.scale)
    b = float(params.shift)

    if params.mapping_space == "depth":
        raw = a * pred + b
        clipped = ((raw < params.min_depth) | (raw > params.max_depth)) & mask
        return float(clipped.sum().item() / valid_count)

    if params.mapping_space == "inverse_depth":
        inv_raw = a * pred + b
        inv_min = 1.0 / params.max_depth
        inv_max = 1.0 / params.min_depth
        clipped = ((inv_raw < inv_min) | (inv_raw > inv_max)) & mask
        return float(clipped.sum().item() / valid_count)

    raise ValueError(f"Unknown mapping_space: {params.mapping_space}")


# --------------------------------------------------------------------------- #
# Global validation calibration
# --------------------------------------------------------------------------- #

class GlobalAffineCalibrator:
    """
    Fit one global affine mapping over a validation set.

    Usage:
        cal = GlobalAffineCalibrator(mapping_space="depth")
        for batch:
            cal.update(pred, gt, mask)
        params = cal.solve(source="DA2_pretrained_val")
    """

    def __init__(
        self,
        mapping_space: MappingSpace,
        min_depth: float = MIN_DEPTH_DEFAULT,
        max_depth: float = MAX_DEPTH_DEFAULT,
    ):
        self.mapping_space = mapping_space
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.fit_acc = AffineFitAccumulator()

    def update(self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> None:
        pred = ensure_b1hw(pred.float(), "pred")
        gt = ensure_b1hw(gt.float(), "gt")
        mask = ensure_b1hw(mask.bool(), "mask")

        if pred.shape != gt.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")

        y = get_alignment_target(
            gt=gt,
            mapping_space=self.mapping_space,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
        )

        x_valid = pred[mask]
        y_valid = y[mask]

        self.fit_acc.update_xy(x_valid, y_valid)

    def solve(self, source: str = "") -> CalibrationParams:
        scale, shift = self.fit_acc.solve()
        return CalibrationParams(
            mapping_space=self.mapping_space,
            scale=scale,
            shift=shift,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
            source=source,
            valid_pixels=self.fit_acc.n,
        )


# --------------------------------------------------------------------------- #
# Per-image alignment
# --------------------------------------------------------------------------- #

def fit_affine_single_image(
    pred_i: torch.Tensor,
    gt_i: torch.Tensor,
    mask_i: torch.Tensor,
    mapping_space: MappingSpace,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
    source: str = "",
) -> CalibrationParams:
    """
    Fit affine mapping for one image.

    Args:
        pred_i: shape (1,H,W) or (1,1,H,W)
        gt_i: shape (1,H,W) or (1,1,H,W)
        mask_i: bool mask with same shape
    """
    pred_i = ensure_b1hw(pred_i.float(), "pred_i")
    gt_i = ensure_b1hw(gt_i.float(), "gt_i")
    mask_i = ensure_b1hw(mask_i.bool(), "mask_i")

    fit = AffineFitAccumulator()

    y = get_alignment_target(
        gt=gt_i,
        mapping_space=mapping_space,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    fit.update_xy(pred_i[mask_i], y[mask_i])
    scale, shift = fit.solve()

    params = CalibrationParams(
        mapping_space=mapping_space,
        scale=scale,
        shift=shift,
        min_depth=min_depth,
        max_depth=max_depth,
        source=source,
        valid_pixels=fit.n,
    )

    params.clipped_fraction = compute_clipped_fraction_after_mapping(pred_i, params, mask_i)
    return params


def per_image_align_batch(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    mapping_space: MappingSpace,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
) -> tuple[torch.Tensor, list[CalibrationParams]]:
    """
    Apply per-image affine alignment to a batch.

    Returns:
        aligned_depth: shape (B,1,H,W), depth in meters
        params_list: list of per-image CalibrationParams
    """
    pred = ensure_b1hw(pred.float(), "pred")
    gt = ensure_b1hw(gt.float(), "gt")
    mask = ensure_b1hw(mask.bool(), "mask")

    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")

    aligned = []
    params_list = []

    for i in range(pred.shape[0]):
        params = fit_affine_single_image(
            pred_i=pred[i:i+1],
            gt_i=gt[i:i+1],
            mask_i=mask[i:i+1],
            mapping_space=mapping_space,
            min_depth=min_depth,
            max_depth=max_depth,
            source=f"per_image_{i}",
        )
        depth_i = apply_affine_mapping(pred[i:i+1], params)
        aligned.append(depth_i)
        params_list.append(params)

    aligned_depth = torch.cat(aligned, dim=0)
    return aligned_depth, params_list


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #

def masked_pearson_corr(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """
    Pearson correlation over valid pixels.
    """
    x = ensure_b1hw(x.float(), "x")
    y = ensure_b1hw(y.float(), "y")
    mask = ensure_b1hw(mask.bool(), "mask")

    xv = x[mask].float()
    yv = y[mask].float()

    finite = torch.isfinite(xv) & torch.isfinite(yv)
    xv = xv[finite]
    yv = yv[finite]

    if xv.numel() < 2:
        return float("nan")

    xv = xv - xv.mean()
    yv = yv - yv.mean()

    denom = torch.sqrt(torch.sum(xv * xv) * torch.sum(yv * yv))
    if denom.item() <= EPS:
        return float("nan")

    return float((torch.sum(xv * yv) / denom).item())


def prediction_diagnostics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
) -> dict[str, float]:
    """
    Basic diagnostic stats for raw prediction.
    """
    pred = ensure_b1hw(pred.float(), "pred")
    gt = ensure_b1hw(gt.float(), "gt")
    mask = ensure_b1hw(mask.bool(), "mask")

    pred_v = pred[mask]
    gt_v = gt[mask]
    inv_gt = 1.0 / torch.clamp(gt, min=min_depth, max=max_depth)

    if pred_v.numel() == 0:
        return {
            "valid_pixels": 0,
            "pred_min": float("nan"),
            "pred_max": float("nan"),
            "pred_mean": float("nan"),
            "pred_std": float("nan"),
            "gt_min": float("nan"),
            "gt_max": float("nan"),
            "gt_mean": float("nan"),
            "corr_pred_gt": float("nan"),
            "corr_pred_inv_gt": float("nan"),
        }

    return {
        "valid_pixels": int(pred_v.numel()),
        "pred_min": float(pred_v.min().item()),
        "pred_max": float(pred_v.max().item()),
        "pred_mean": float(pred_v.mean().item()),
        "pred_std": float(pred_v.std().item()) if pred_v.numel() > 1 else 0.0,
        "gt_min": float(gt_v.min().item()),
        "gt_max": float(gt_v.max().item()),
        "gt_mean": float(gt_v.mean().item()),
        "corr_pred_gt": masked_pearson_corr(pred, gt, mask),
        "corr_pred_inv_gt": masked_pearson_corr(pred, inv_gt, mask),
    }
