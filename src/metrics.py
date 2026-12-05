
"""
metrics.py
----------
Metric utilities for revised NYU Depth V2 evaluation.

Main goals:
1. Compute depth metrics with correct global accumulation.
2. Avoid batch-wise RMSE averaging.
3. Support near-field metrics for obstacle-relevant analysis.
4. Support close-obstacle binary metrics.

Expected tensor shapes:
    pred: (B, 1, H, W), depth in meters or calibrated depth in meters
    gt:   (B, 1, H, W), ground-truth depth in meters
    mask: (B, 1, H, W), boolean valid evaluation mask

Depth metrics:
    AbsRel  lower is better
    RMSE    lower is better
    RMSElog lower is better
    delta1  higher is better
    delta2  higher is better
    delta3  higher is better

Obstacle-relevant metrics:
    Near-field metrics use gt < near_threshold.
    Close-obstacle masks use pred < obstacle_threshold and gt < obstacle_threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import math
import torch


EPS = 1e-6
MIN_DEPTH_DEFAULT = 1e-3
MAX_DEPTH_DEFAULT = 10.0


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #

def ensure_b1hw(x: torch.Tensor, name: str) -> torch.Tensor:
    """
    Ensure tensor shape is (B, 1, H, W).

    Accepts:
        (B, H, W) -> unsqueeze channel
        (B, 1, H, W) -> unchanged
    """
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape (B,1,H,W) or (B,H,W), got {tuple(x.shape)}")
    return x


def clamp_depth(
    pred: torch.Tensor,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
) -> torch.Tensor:
    """
    Clamp prediction to valid metric depth range.

    This should be applied after calibration/alignment, before computing
    log-based metrics or binary close-obstacle masks.
    """
    return torch.clamp(pred, min=min_depth, max=max_depth)


def make_valid_mask(
    gt: torch.Tensor,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
    extra_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Valid ground-truth mask.

    Args:
        gt: ground-truth depth, shape (B,1,H,W)
        min_depth: minimum valid depth
        max_depth: maximum valid depth
        extra_mask: optional boolean mask, e.g. Eigen crop

    Returns:
        bool mask, shape (B,1,H,W)
    """
    gt = ensure_b1hw(gt, "gt")
    mask = torch.isfinite(gt) & (gt > min_depth) & (gt < max_depth)

    if extra_mask is not None:
        extra_mask = ensure_b1hw(extra_mask.bool(), "extra_mask")
        if extra_mask.shape[0] == 1 and gt.shape[0] > 1:
            extra_mask = extra_mask.expand(gt.shape[0], -1, -1, -1)
        if extra_mask.shape != gt.shape:
            raise ValueError(f"extra_mask shape {tuple(extra_mask.shape)} does not match gt {tuple(gt.shape)}")
        mask = mask & extra_mask

    return mask


def compute_clipped_fraction(
    x: torch.Tensor,
    mask: torch.Tensor,
    min_depth: float = MIN_DEPTH_DEFAULT,
    max_depth: float = MAX_DEPTH_DEFAULT,
) -> float:
    """
    Fraction of valid pixels that would be clipped to [min_depth, max_depth].
    """
    x = ensure_b1hw(x, "x")
    mask = ensure_b1hw(mask.bool(), "mask")

    valid_count = int(mask.sum().item())
    if valid_count == 0:
        return float("nan")

    clipped = ((x < min_depth) | (x > max_depth)) & mask
    return float(clipped.sum().item() / valid_count)


# --------------------------------------------------------------------------- #
# Depth metric accumulator
# --------------------------------------------------------------------------- #

@dataclass
class DepthMetricAccumulator:
    """
    Accumulate depth metrics globally over all valid pixels.

    This class stores sums, not per-batch metric averages.
    RMSE is computed as:
        sqrt(total_squared_error / total_valid_pixels)
    """

    min_depth: float = MIN_DEPTH_DEFAULT
    max_depth: float = MAX_DEPTH_DEFAULT

    total_abs_rel: float = 0.0
    total_sq_rel: float = 0.0
    total_sq_error: float = 0.0
    total_log_sq_error: float = 0.0
    total_delta1: int = 0
    total_delta2: int = 0
    total_delta3: int = 0
    total_valid: int = 0

    # Optional diagnostics
    total_clipped_fraction_weighted: float = 0.0

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        already_clamped: bool = False,
        clipped_fraction_source: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Add one batch.

        Args:
            pred: predicted metric depth, shape (B,1,H,W)
            gt: ground-truth metric depth, shape (B,1,H,W)
            mask: valid eval mask, bool, shape (B,1,H,W)
            already_clamped: if False, pred will be clamped before metric computation
            clipped_fraction_source: optional raw/calibrated-before-clamp tensor to
                estimate clipped fraction
        """
        pred = ensure_b1hw(pred.float(), "pred")
        gt = ensure_b1hw(gt.float(), "gt")
        mask = ensure_b1hw(mask.bool(), "mask")

        if pred.shape != gt.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")
        if mask.shape != gt.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} != gt shape {tuple(gt.shape)}")

        valid_count = int(mask.sum().item())
        if valid_count == 0:
            return

        if clipped_fraction_source is not None:
            cf = compute_clipped_fraction(
                clipped_fraction_source,
                mask,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
            )
            if not math.isnan(cf):
                self.total_clipped_fraction_weighted += cf * valid_count

        if not already_clamped:
            pred = clamp_depth(pred, self.min_depth, self.max_depth)

        # Keep only valid pixels
        p = pred[mask]
        g = gt[mask]

        # Numerical safety
        p = torch.clamp(p, min=self.min_depth, max=self.max_depth)
        g = torch.clamp(g, min=self.min_depth, max=self.max_depth)

        abs_err = torch.abs(p - g)
        sq_err = (p - g) ** 2

        log_diff = torch.log(p + EPS) - torch.log(g + EPS)

        ratio = torch.maximum(p / (g + EPS), g / (p + EPS))
        d1 = ratio < 1.25
        d2 = ratio < (1.25 ** 2)
        d3 = ratio < (1.25 ** 3)

        self.total_abs_rel += torch.sum(abs_err / (g + EPS)).item()
        self.total_sq_rel += torch.sum(sq_err / (g + EPS)).item()
        self.total_sq_error += torch.sum(sq_err).item()
        self.total_log_sq_error += torch.sum(log_diff ** 2).item()
        self.total_delta1 += int(d1.sum().item())
        self.total_delta2 += int(d2.sum().item())
        self.total_delta3 += int(d3.sum().item())
        self.total_valid += valid_count

    def compute(self) -> dict[str, float]:
        """
        Return final metrics.
        """
        if self.total_valid == 0:
            return {
                "abs_rel": float("nan"),
                "sq_rel": float("nan"),
                "rmse": float("nan"),
                "rmse_log": float("nan"),
                "delta1": float("nan"),
                "delta2": float("nan"),
                "delta3": float("nan"),
                "valid_pixels": 0,
                "clipped_fraction": float("nan"),
            }

        n = self.total_valid

        return {
            "abs_rel": self.total_abs_rel / n,
            "sq_rel": self.total_sq_rel / n,
            "rmse": math.sqrt(self.total_sq_error / n),
            "rmse_log": math.sqrt(self.total_log_sq_error / n),
            "delta1": self.total_delta1 / n,
            "delta2": self.total_delta2 / n,
            "delta3": self.total_delta3 / n,
            "valid_pixels": int(n),
            "clipped_fraction": self.total_clipped_fraction_weighted / n if self.total_clipped_fraction_weighted > 0 else 0.0,
        }


# --------------------------------------------------------------------------- #
# Near-field accumulator
# --------------------------------------------------------------------------- #

@dataclass
class NearFieldMetricAccumulator:
    """
    Compute depth metrics only on pixels where ground truth depth is below
    a near-field threshold, e.g. gt < 2.0m.

    This strengthens the obstacle-relevant part of the project.
    """

    threshold_m: float = 2.0
    min_depth: float = MIN_DEPTH_DEFAULT
    max_depth: float = MAX_DEPTH_DEFAULT
    base_acc: DepthMetricAccumulator = field(default_factory=DepthMetricAccumulator)

    def __post_init__(self):
        self.base_acc.min_depth = self.min_depth
        self.base_acc.max_depth = self.max_depth

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        already_clamped: bool = False,
        clipped_fraction_source: Optional[torch.Tensor] = None,
    ) -> None:
        pred = ensure_b1hw(pred.float(), "pred")
        gt = ensure_b1hw(gt.float(), "gt")
        mask = ensure_b1hw(mask.bool(), "mask")

        near_mask = mask & (gt < self.threshold_m)
        self.base_acc.update(
            pred=pred,
            gt=gt,
            mask=near_mask,
            already_clamped=already_clamped,
            clipped_fraction_source=clipped_fraction_source,
        )

    def compute(self) -> dict[str, float]:
        out = self.base_acc.compute()
        return {f"near_{self.threshold_m:g}m_{k}": v for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Close-obstacle binary metrics
# --------------------------------------------------------------------------- #

@dataclass
class ObstacleMaskAccumulator:
    """
    Binary close-obstacle metric.

    Ground truth close obstacle:
        gt < threshold_m

    Predicted close obstacle:
        pred < threshold_m

    Metrics:
        precision, recall, f1, iou
    """

    threshold_m: float = 2.0
    min_depth: float = MIN_DEPTH_DEFAULT
    max_depth: float = MAX_DEPTH_DEFAULT

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        already_clamped: bool = False,
    ) -> None:
        pred = ensure_b1hw(pred.float(), "pred")
        gt = ensure_b1hw(gt.float(), "gt")
        mask = ensure_b1hw(mask.bool(), "mask")

        if pred.shape != gt.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")

        if not already_clamped:
            pred = clamp_depth(pred, self.min_depth, self.max_depth)

        pred_close = pred < self.threshold_m
        gt_close = gt < self.threshold_m

        pred_close = pred_close & mask
        gt_close = gt_close & mask
        valid_far = (~gt_close) & mask

        self.tp += int((pred_close & gt_close).sum().item())
        self.fp += int((pred_close & valid_far).sum().item())
        self.fn += int(((~pred_close) & gt_close).sum().item())
        self.tn += int(((~pred_close) & valid_far).sum().item())

    def compute(self) -> dict[str, float]:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn

        precision = tp / (tp + fp + EPS)
        recall = tp / (tp + fn + EPS)
        f1 = 2 * precision * recall / (precision + recall + EPS)
        iou = tp / (tp + fp + fn + EPS)
        accuracy = (tp + tn) / (tp + fp + fn + tn + EPS)

        prefix = f"obstacle_{self.threshold_m:g}m"
        return {
            f"{prefix}_precision": float(precision),
            f"{prefix}_recall": float(recall),
            f"{prefix}_f1": float(f1),
            f"{prefix}_iou": float(iou),
            f"{prefix}_accuracy": float(accuracy),
            f"{prefix}_tp": int(tp),
            f"{prefix}_fp": int(fp),
            f"{prefix}_fn": int(fn),
            f"{prefix}_tn": int(tn),
        }


# --------------------------------------------------------------------------- #
# Combined evaluator accumulator
# --------------------------------------------------------------------------- #

@dataclass
class CombinedMetricAccumulator:
    """
    Convenience wrapper that accumulates:
    - global depth metrics
    - near-field depth metrics
    - close-obstacle binary metrics
    """

    min_depth: float = MIN_DEPTH_DEFAULT
    max_depth: float = MAX_DEPTH_DEFAULT
    near_thresholds: tuple[float, ...] = (2.0,)
    obstacle_thresholds: tuple[float, ...] = (2.0,)

    def __post_init__(self):
        self.global_acc = DepthMetricAccumulator(
            min_depth=self.min_depth,
            max_depth=self.max_depth,
        )
        self.near_accs = [
            NearFieldMetricAccumulator(
                threshold_m=t,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
            )
            for t in self.near_thresholds
        ]
        self.obstacle_accs = [
            ObstacleMaskAccumulator(
                threshold_m=t,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
            )
            for t in self.obstacle_thresholds
        ]

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        already_clamped: bool = False,
        clipped_fraction_source: Optional[torch.Tensor] = None,
    ) -> None:
        self.global_acc.update(
            pred=pred,
            gt=gt,
            mask=mask,
            already_clamped=already_clamped,
            clipped_fraction_source=clipped_fraction_source,
        )

        for acc in self.near_accs:
            acc.update(
                pred=pred,
                gt=gt,
                mask=mask,
                already_clamped=already_clamped,
                clipped_fraction_source=clipped_fraction_source,
            )

        for acc in self.obstacle_accs:
            acc.update(
                pred=pred,
                gt=gt,
                mask=mask,
                already_clamped=already_clamped,
            )

    def compute(self) -> dict[str, float]:
        out = {}
        out.update(self.global_acc.compute())

        for acc in self.near_accs:
            out.update(acc.compute())

        for acc in self.obstacle_accs:
            out.update(acc.compute())

        return out
