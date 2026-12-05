
"""
loss.py
-------
Training losses for the revised COMPVIS project.

We use different objectives for the two models:

1. Depth Anything V2 Metric Indoor
   Objective:
       metric depth fine-tuning

   Loss:
       SILog(depth_pred, depth_gt) + lambda_absrel * AbsRel(depth_pred, depth_gt)

2. MiDaS DPT-BEiT-Large-512
   Objective:
       relative inverse-depth adaptation

   Rationale:
       MiDaS raw output is relative inverse-depth / disparity-like, not metric depth.
       Therefore, during training we align MiDaS raw output to inverse ground-truth
       depth using a differentiable per-image affine transform:
           inv_gt ≈ a * pred_raw + b
       Then we convert aligned inverse depth back to depth:
           depth_aligned = 1 / inv_aligned
       Finally we compute depth-space loss against metric ground truth.

Important:
    MiDaS loss below should NOT be described as direct metric-depth fine-tuning.
    It is affine-aligned relative inverse-depth adaptation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


EPS = 1e-6
MIN_DEPTH = 1e-3
MAX_DEPTH = 10.0


# --------------------------------------------------------------------------- #
# Shape / mask helpers
# --------------------------------------------------------------------------- #

def ensure_b1hw(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape (B,1,H,W) or (B,H,W), got {tuple(x.shape)}")
    return x


def resize_like(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Resize pred to target spatial size if needed.
    """
    pred = ensure_b1hw(pred, "pred")
    target = ensure_b1hw(target, "target")

    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)

    return pred


def make_train_mask(
    gt: torch.Tensor,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """
    Training valid mask based only on ground truth depth.
    """
    gt = ensure_b1hw(gt, "gt")
    return torch.isfinite(gt) & (gt > min_depth) & (gt < max_depth)


def safe_depth(x: torch.Tensor, min_depth: float = MIN_DEPTH, max_depth: float = MAX_DEPTH) -> torch.Tensor:
    return torch.clamp(x, min=min_depth, max=max_depth)


# --------------------------------------------------------------------------- #
# Basic depth losses
# --------------------------------------------------------------------------- #

def silog_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    variance_focus: float = 0.85,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """
    Scale-invariant logarithmic loss.

    This is commonly used in monocular depth estimation because it measures
    relative/log-depth errors and is less dominated by absolute distance scale.

    Args:
        pred_depth: predicted metric depth
        gt_depth: ground-truth metric depth
        mask: valid mask
        variance_focus: lambda term from common SILog variants

    Returns:
        scalar loss
    """
    pred_depth = resize_like(pred_depth, gt_depth)
    gt_depth = ensure_b1hw(gt_depth, "gt_depth")

    if mask is None:
        mask = make_train_mask(gt_depth, min_depth=min_depth, max_depth=max_depth)
    else:
        mask = ensure_b1hw(mask.bool(), "mask")

    if mask.sum() == 0:
        return pred_depth.sum() * 0.0

    pred = safe_depth(pred_depth, min_depth=min_depth, max_depth=max_depth)[mask]
    gt = safe_depth(gt_depth, min_depth=min_depth, max_depth=max_depth)[mask]

    d = torch.log(pred + EPS) - torch.log(gt + EPS)

    mse = torch.mean(d ** 2)
    mean = torch.mean(d)

    loss = torch.sqrt(torch.clamp(mse - variance_focus * (mean ** 2), min=EPS))
    return loss


def absrel_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """
    Mean absolute relative error as differentiable training loss.
    """
    pred_depth = resize_like(pred_depth, gt_depth)
    gt_depth = ensure_b1hw(gt_depth, "gt_depth")

    if mask is None:
        mask = make_train_mask(gt_depth, min_depth=min_depth, max_depth=max_depth)
    else:
        mask = ensure_b1hw(mask.bool(), "mask")

    if mask.sum() == 0:
        return pred_depth.sum() * 0.0

    pred = safe_depth(pred_depth, min_depth=min_depth, max_depth=max_depth)[mask]
    gt = safe_depth(gt_depth, min_depth=min_depth, max_depth=max_depth)[mask]

    return torch.mean(torch.abs(pred - gt) / (gt + EPS))


def l1_depth_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """
    Simple metric L1 loss in meters.
    Not used as default but useful for ablation.
    """
    pred_depth = resize_like(pred_depth, gt_depth)
    gt_depth = ensure_b1hw(gt_depth, "gt_depth")

    if mask is None:
        mask = make_train_mask(gt_depth, min_depth=min_depth, max_depth=max_depth)
    else:
        mask = ensure_b1hw(mask.bool(), "mask")

    if mask.sum() == 0:
        return pred_depth.sum() * 0.0

    pred = safe_depth(pred_depth, min_depth=min_depth, max_depth=max_depth)[mask]
    gt = safe_depth(gt_depth, min_depth=min_depth, max_depth=max_depth)[mask]

    return torch.mean(torch.abs(pred - gt))


# --------------------------------------------------------------------------- #
# DA2 metric fine-tuning loss
# --------------------------------------------------------------------------- #

def da2_metric_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    lambda_absrel: float = 0.1,
    variance_focus: float = 0.85,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Metric-depth fine-tuning loss for Depth Anything V2.

    Default:
        SILog + 0.1 * AbsRel
    """
    pred_depth = resize_like(pred_depth, gt_depth)
    gt_depth = ensure_b1hw(gt_depth, "gt_depth")

    if mask is None:
        mask = make_train_mask(gt_depth, min_depth=min_depth, max_depth=max_depth)

    loss_silog = silog_loss(
        pred_depth=pred_depth,
        gt_depth=gt_depth,
        mask=mask,
        variance_focus=variance_focus,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    loss_absrel = absrel_loss(
        pred_depth=pred_depth,
        gt_depth=gt_depth,
        mask=mask,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    loss = loss_silog + lambda_absrel * loss_absrel

    logs = {
        "loss": float(loss.detach().cpu()),
        "silog": float(loss_silog.detach().cpu()),
        "absrel_loss": float(loss_absrel.detach().cpu()),
    }

    return loss, logs


# --------------------------------------------------------------------------- #
# Differentiable affine alignment for MiDaS
# --------------------------------------------------------------------------- #

def differentiable_affine_align_single(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit y ≈ a*x + b for one image using differentiable torch operations.

    Args:
        x: raw prediction, shape (1,H,W)
        y: target, shape (1,H,W)
        mask: bool mask, shape (1,H,W)

    Returns:
        aligned: a*x + b
        a: scalar tensor
        b: scalar tensor
    """
    valid = mask.bool()

    if valid.sum() < 2:
        # Degenerate case: return identity-like transform.
        a = torch.ones((), device=x.device, dtype=x.dtype)
        b = torch.zeros((), device=x.device, dtype=x.dtype)
        return a * x + b, a, b

    xv = x[valid]
    yv = y[valid]

    n = xv.numel()

    sx = torch.sum(xv)
    sy = torch.sum(yv)
    sxx = torch.sum(xv * xv)
    sxy = torch.sum(xv * yv)

    denom = sxx * n - sx * sx

    # Avoid unstable division if prediction is nearly constant.
    denom_safe = torch.where(torch.abs(denom) < eps, torch.sign(denom) * eps + eps, denom)

    a = (sxy * n - sy * sx) / denom_safe
    b = (sxx * sy - sx * sxy) / denom_safe

    aligned = a * x + b
    return aligned, a, b


def differentiable_affine_align_batch(
    pred_raw: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-image differentiable affine alignment for a batch.

    Args:
        pred_raw: shape (B,1,H,W)
        target: shape (B,1,H,W)
        mask: shape (B,1,H,W)

    Returns:
        aligned: shape (B,1,H,W)
        scales: shape (B,)
        shifts: shape (B,)
    """
    pred_raw = ensure_b1hw(pred_raw, "pred_raw")
    target = ensure_b1hw(target, "target")
    mask = ensure_b1hw(mask.bool(), "mask")

    pred_raw = resize_like(pred_raw, target)

    aligned_list = []
    scales = []
    shifts = []

    for i in range(pred_raw.shape[0]):
        aligned_i, a_i, b_i = differentiable_affine_align_single(
            x=pred_raw[i],
            y=target[i],
            mask=mask[i],
        )
        aligned_list.append(aligned_i.unsqueeze(0))
        scales.append(a_i)
        shifts.append(b_i)

    aligned = torch.cat(aligned_list, dim=0)
    scales = torch.stack(scales)
    shifts = torch.stack(shifts)

    return aligned, scales, shifts


# --------------------------------------------------------------------------- #
# MiDaS relative inverse-depth adaptation loss
# --------------------------------------------------------------------------- #

def midas_relative_inverse_loss(
    pred_raw: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    lambda_absrel: float = 0.1,
    variance_focus: float = 0.85,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Relative inverse-depth adaptation loss for MiDaS.

    Steps:
        1. target_inv = 1 / gt_depth
        2. Fit per-image affine transform:
              target_inv ≈ a * pred_raw + b
        3. Convert aligned inverse depth to metric depth:
              pred_depth = 1 / aligned_inv
        4. Compute depth-space SILog + lambda * AbsRel

    This is intentionally scale/shift invariant with respect to MiDaS raw output.
    It trains relative geometry, not direct metric scale.
    """
    pred_raw = ensure_b1hw(pred_raw, "pred_raw")
    gt_depth = ensure_b1hw(gt_depth, "gt_depth")
    pred_raw = resize_like(pred_raw, gt_depth)

    if mask is None:
        mask = make_train_mask(gt_depth, min_depth=min_depth, max_depth=max_depth)
    else:
        mask = ensure_b1hw(mask.bool(), "mask")

    gt_safe = safe_depth(gt_depth, min_depth=min_depth, max_depth=max_depth)
    target_inv = 1.0 / gt_safe

    aligned_inv, scales, shifts = differentiable_affine_align_batch(
        pred_raw=pred_raw,
        target=target_inv,
        mask=mask,
    )

    # Inverse depth range corresponding to valid depth range.
    inv_min = 1.0 / max_depth
    inv_max = 1.0 / min_depth

    aligned_inv = torch.clamp(aligned_inv, min=inv_min, max=inv_max)
    pred_depth_aligned = 1.0 / torch.clamp(aligned_inv, min=EPS)

    loss_silog = silog_loss(
        pred_depth=pred_depth_aligned,
        gt_depth=gt_depth,
        mask=mask,
        variance_focus=variance_focus,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    loss_absrel = absrel_loss(
        pred_depth=pred_depth_aligned,
        gt_depth=gt_depth,
        mask=mask,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    loss = loss_silog + lambda_absrel * loss_absrel

    logs = {
        "loss": float(loss.detach().cpu()),
        "silog": float(loss_silog.detach().cpu()),
        "absrel_loss": float(loss_absrel.detach().cpu()),
        "affine_scale_mean": float(scales.detach().mean().cpu()),
        "affine_shift_mean": float(shifts.detach().mean().cpu()),
    }

    return loss, logs
