
"""
evaluate.py
-----------
Evaluation engine for the revised COMPVIS project.

This module implements three protocols:

1. Raw Metric / Raw Diagnostic
   - No calibration or alignment.
   - Meaningful as metric evaluation for metric-depth models such as DA2.
   - For MiDaS, raw output is relative inverse-depth/disparity-like, so raw
     results are diagnostic only, not comparable metric depth performance.

2. Validation-Calibrated Metric
   - Fit one global affine mapping on validation set.
   - Apply fixed mapping to test set.
   - Does NOT use test ground truth for calibration.
   - This is the fairest deployable-ish metric comparison between DA2 and MiDaS.

3. Per-image Affine-Aligned Relative Depth
   - Fit separate affine mapping for each test image using its ground truth.
   - This is oracle alignment and NOT deployable metric performance.
   - It measures relative scene geometry after removing scale/shift ambiguity.

All evaluation is performed at native NYU resolution, normally 480x640.
Predictions are resized back to native resolution by model wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal, Optional

import json
import math
import gc

import torch
from tqdm.auto import tqdm

from dataset import (
    make_eigen_crop_mask,
    NYU_NATIVE_H,
    NYU_NATIVE_W,
    MIN_DEPTH,
    MAX_DEPTH,
)

from metrics import (
    CombinedMetricAccumulator,
    make_valid_mask,
    clamp_depth,
)

from calibration import (
    CalibrationParams,
    GlobalAffineCalibrator,
    apply_affine_mapping,
    per_image_align_batch,
    prediction_diagnostics,
    compute_clipped_fraction_after_mapping,
)


ProtocolName = Literal["raw", "val_calibrated", "per_image_affine"]
MappingSpace = Literal["depth", "inverse_depth"]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def move_batch_to_device(batch: dict, device: str | torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def get_eval_mask(
    gt: torch.Tensor,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
) -> torch.Tensor:
    """
    Build evaluation mask = valid depth range + optional Eigen crop.
    """
    if gt.ndim != 4 or gt.shape[1] != 1:
        raise ValueError(f"gt must have shape (B,1,H,W), got {tuple(gt.shape)}")

    b, _, h, w = gt.shape

    extra_mask = None
    if use_eigen_crop:
        if (h, w) != (NYU_NATIVE_H, NYU_NATIVE_W):
            raise ValueError(
                f"Eigen crop is currently defined for native NYU resolution "
                f"{(NYU_NATIVE_H, NYU_NATIVE_W)}, got {(h,w)}"
            )
        extra_mask = make_eigen_crop_mask(height=h, width=w).to(gt.device)

    return make_valid_mask(
        gt=gt,
        min_depth=min_depth,
        max_depth=max_depth,
        extra_mask=extra_mask,
    )


def summarize_param_list(params_list: list[CalibrationParams]) -> dict[str, float]:
    """
    Summarize per-image affine parameters.
    """
    if len(params_list) == 0:
        return {}

    scales = torch.tensor([p.scale for p in params_list], dtype=torch.float32)
    shifts = torch.tensor([p.shift for p in params_list], dtype=torch.float32)

    clipped_values = [
        p.clipped_fraction for p in params_list
        if p.clipped_fraction is not None and not math.isnan(p.clipped_fraction)
    ]
    clipped = torch.tensor(clipped_values, dtype=torch.float32) if clipped_values else None

    out = {
        "per_image_scale_mean": float(scales.mean().item()),
        "per_image_scale_std": float(scales.std().item()) if scales.numel() > 1 else 0.0,
        "per_image_scale_min": float(scales.min().item()),
        "per_image_scale_max": float(scales.max().item()),
        "per_image_shift_mean": float(shifts.mean().item()),
        "per_image_shift_std": float(shifts.std().item()) if shifts.numel() > 1 else 0.0,
        "per_image_shift_min": float(shifts.min().item()),
        "per_image_shift_max": float(shifts.max().item()),
    }

    if clipped is not None and clipped.numel() > 0:
        out.update({
            "per_image_clipped_fraction_mean": float(clipped.mean().item()),
            "per_image_clipped_fraction_max": float(clipped.max().item()),
        })

    return out


# --------------------------------------------------------------------------- #
# Diagnostic accumulation
# --------------------------------------------------------------------------- #

@dataclass
class DiagnosticAccumulator:
    """
    Weighted diagnostic aggregator over batches.

    Correlations are averaged weighted by valid pixel count.
    This is sufficient for diagnostic reporting, not used as final metric.
    """

    total_valid: int = 0
    weighted: dict = None

    def __post_init__(self):
        if self.weighted is None:
            self.weighted = {}

    def update(self, diag: dict[str, float]) -> None:
        n = int(diag.get("valid_pixels", 0))
        if n <= 0:
            return

        self.total_valid += n

        for k, v in diag.items():
            if k == "valid_pixels":
                continue
            if v is None:
                continue
            if isinstance(v, float) and math.isnan(v):
                continue
            self.weighted[k] = self.weighted.get(k, 0.0) + float(v) * n

    def compute(self) -> dict[str, float]:
        if self.total_valid == 0:
            return {"valid_pixels": 0}

        out = {"valid_pixels": int(self.total_valid)}
        for k, v in self.weighted.items():
            out[k] = v / self.total_valid
        return out


@torch.no_grad()
def collect_raw_diagnostics(
    model,
    loader,
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    max_batches: Optional[int] = None,
    desc: str = "diagnostics",
) -> dict[str, float]:
    """
    Collect raw prediction diagnostics on a loader.
    Usually run on validation loader.
    """
    model.eval()
    acc = DiagnosticAccumulator()

    for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        x = batch["image"]
        gt = batch["depth"]

        pred_raw = model.predict_native(x)
        mask = get_eval_mask(gt, min_depth=min_depth, max_depth=max_depth, use_eigen_crop=use_eigen_crop)

        diag = prediction_diagnostics(
            pred=pred_raw,
            gt=gt,
            mask=mask,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        acc.update(diag)

    return acc.compute()


# --------------------------------------------------------------------------- #
# Raw evaluation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_raw(
    model,
    loader,
    model_name: str,
    stage: str,
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    near_thresholds: tuple[float, ...] = (2.0,),
    obstacle_thresholds: tuple[float, ...] = (2.0,),
    max_batches: Optional[int] = None,
    desc: str = "raw",
) -> dict[str, float | str | int]:
    """
    Raw protocol.

    For DA2:
        interpretable as raw metric evaluation.

    For MiDaS:
        diagnostic only because raw output is not metric depth.
    """
    model.eval()

    acc = CombinedMetricAccumulator(
        min_depth=min_depth,
        max_depth=max_depth,
        near_thresholds=near_thresholds,
        obstacle_thresholds=obstacle_thresholds,
    )

    raw_diag_acc = DiagnosticAccumulator()

    for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        x = batch["image"]
        gt = batch["depth"]

        pred_raw = model.predict_native(x)
        mask = get_eval_mask(gt, min_depth=min_depth, max_depth=max_depth, use_eigen_crop=use_eigen_crop)

        diag = prediction_diagnostics(
            pred=pred_raw,
            gt=gt,
            mask=mask,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        raw_diag_acc.update(diag)

        # For raw protocol we treat pred_raw as depth only to obtain a diagnostic.
        # CombinedMetricAccumulator clamps internally.
        acc.update(
            pred=pred_raw,
            gt=gt,
            mask=mask,
            already_clamped=False,
            clipped_fraction_source=pred_raw,
        )

    metrics = acc.compute()
    diagnostics = raw_diag_acc.compute()

    out = {
        "model": model_name,
        "stage": stage,
        "protocol": "raw",
        "mapping_space": "none",
        "note": "metric for DA2; diagnostic-only for MiDaS raw output",
    }
    out.update(metrics)

    # Add diagnostic prefix to avoid collisions
    for k, v in diagnostics.items():
        out[f"rawdiag_{k}"] = v

    return out


# --------------------------------------------------------------------------- #
# Global validation calibration
# --------------------------------------------------------------------------- #

@torch.no_grad()
def fit_global_calibration(
    model,
    loader,
    mapping_space: MappingSpace,
    source: str,
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    max_batches: Optional[int] = None,
    desc: str = "fit calibration",
) -> CalibrationParams:
    """
    Fit one global affine calibration on validation set.
    """
    model.eval()
    calibrator = GlobalAffineCalibrator(
        mapping_space=mapping_space,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        x = batch["image"]
        gt = batch["depth"]

        pred_raw = model.predict_native(x)
        mask = get_eval_mask(gt, min_depth=min_depth, max_depth=max_depth, use_eigen_crop=use_eigen_crop)

        calibrator.update(pred_raw, gt, mask)

    params = calibrator.solve(source=source)
    return params


@torch.no_grad()
def evaluate_with_global_calibration(
    model,
    loader,
    params: CalibrationParams,
    model_name: str,
    stage: str,
    split_name: str,
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    near_thresholds: tuple[float, ...] = (2.0,),
    obstacle_thresholds: tuple[float, ...] = (2.0,),
    max_batches: Optional[int] = None,
    desc: str = "val-calibrated",
) -> dict[str, float | str | int]:
    """
    Evaluate with fixed global calibration params.
    """
    model.eval()

    acc = CombinedMetricAccumulator(
        min_depth=min_depth,
        max_depth=max_depth,
        near_thresholds=near_thresholds,
        obstacle_thresholds=obstacle_thresholds,
    )

    total_clip_weighted = 0.0
    total_valid = 0

    for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        x = batch["image"]
        gt = batch["depth"]

        pred_raw = model.predict_native(x)
        mask = get_eval_mask(gt, min_depth=min_depth, max_depth=max_depth, use_eigen_crop=use_eigen_crop)

        pred_cal = apply_affine_mapping(pred_raw, params)
        clip_frac = compute_clipped_fraction_after_mapping(pred_raw, params, mask)

        valid_count = int(mask.sum().item())
        if valid_count > 0 and not math.isnan(clip_frac):
            total_clip_weighted += clip_frac * valid_count
            total_valid += valid_count

        acc.update(
            pred=pred_cal,
            gt=gt,
            mask=mask,
            already_clamped=True,
            clipped_fraction_source=None,
        )

    metrics = acc.compute()
    if total_valid > 0:
        metrics["clipped_fraction"] = total_clip_weighted / total_valid

    out = {
        "model": model_name,
        "stage": stage,
        "protocol": "val_calibrated",
        "split": split_name,
        "mapping_space": params.mapping_space,
        "scale": params.scale,
        "shift": params.shift,
        "calibration_source": params.source,
        "note": "global affine calibration fitted on validation set",
    }
    out.update(metrics)
    return out


@torch.no_grad()
def select_best_global_calibration(
    model,
    val_loader,
    model_name: str,
    stage: str,
    candidate_spaces: tuple[MappingSpace, ...],
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    primary_metric: str = "abs_rel",
    max_batches: Optional[int] = None,
) -> tuple[CalibrationParams, dict[str, dict]]:
    """
    Fit and evaluate candidate calibration spaces on validation set.

    Selection is based on lowest primary_metric, default AbsRel.
    """
    candidate_results = {}

    for space in candidate_spaces:
        source = f"{model_name}_{stage}_validation_{space}"
        params = fit_global_calibration(
            model=model,
            loader=val_loader,
            mapping_space=space,
            source=source,
            device=device,
            min_depth=min_depth,
            max_depth=max_depth,
            use_eigen_crop=use_eigen_crop,
            max_batches=max_batches,
            desc=f"fit {model_name}-{stage} {space}",
        )

        val_result = evaluate_with_global_calibration(
            model=model,
            loader=val_loader,
            params=params,
            model_name=model_name,
            stage=stage,
            split_name="validation",
            device=device,
            min_depth=min_depth,
            max_depth=max_depth,
            use_eigen_crop=use_eigen_crop,
            max_batches=max_batches,
            desc=f"val eval {model_name}-{stage} {space}",
        )

        params.val_abs_rel = float(val_result.get("abs_rel", float("nan")))
        params.val_rmse = float(val_result.get("rmse", float("nan")))

        candidate_results[space] = {
            "params": params.to_dict(),
            "validation_metrics": val_result,
        }

    # Choose best candidate by primary metric, tie-breaker RMSE.
    def sort_key(space):
        r = candidate_results[space]["validation_metrics"]
        return (
            float(r.get(primary_metric, float("inf"))),
            float(r.get("rmse", float("inf"))),
        )

    best_space = sorted(candidate_spaces, key=sort_key)[0]
    best_params_dict = candidate_results[best_space]["params"]

    best_params = CalibrationParams(
        mapping_space=best_params_dict["mapping_space"],
        scale=best_params_dict["scale"],
        shift=best_params_dict["shift"],
        min_depth=best_params_dict["min_depth"],
        max_depth=best_params_dict["max_depth"],
        source=best_params_dict["source"],
        valid_pixels=best_params_dict["valid_pixels"],
        clipped_fraction=best_params_dict.get("clipped_fraction"),
        val_abs_rel=best_params_dict.get("val_abs_rel"),
        val_rmse=best_params_dict.get("val_rmse"),
    )

    return best_params, candidate_results


# --------------------------------------------------------------------------- #
# Per-image affine aligned evaluation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_per_image_affine(
    model,
    loader,
    model_name: str,
    stage: str,
    mapping_space: MappingSpace,
    device: str | torch.device = "cuda",
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
    use_eigen_crop: bool = True,
    near_thresholds: tuple[float, ...] = (2.0,),
    obstacle_thresholds: tuple[float, ...] = (2.0,),
    max_batches: Optional[int] = None,
    desc: str = "per-image affine",
) -> dict[str, float | str | int]:
    """
    Per-image oracle affine alignment.

    Uses test ground truth for alignment. Not deployable metric performance.
    """
    model.eval()

    acc = CombinedMetricAccumulator(
        min_depth=min_depth,
        max_depth=max_depth,
        near_thresholds=near_thresholds,
        obstacle_thresholds=obstacle_thresholds,
    )

    all_params = []

    for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        x = batch["image"]
        gt = batch["depth"]

        pred_raw = model.predict_native(x)
        mask = get_eval_mask(gt, min_depth=min_depth, max_depth=max_depth, use_eigen_crop=use_eigen_crop)

        pred_aligned, params_list = per_image_align_batch(
            pred=pred_raw,
            gt=gt,
            mask=mask,
            mapping_space=mapping_space,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        all_params.extend(params_list)

        acc.update(
            pred=pred_aligned,
            gt=gt,
            mask=mask,
            already_clamped=True,
            clipped_fraction_source=None,
        )

    metrics = acc.compute()
    param_summary = summarize_param_list(all_params)

    out = {
        "model": model_name,
        "stage": stage,
        "protocol": "per_image_affine",
        "mapping_space": mapping_space,
        "note": "oracle per-image alignment using ground-truth depth; relative-geometry analysis only",
    }
    out.update(metrics)
    out.update(param_summary)
    return out


# --------------------------------------------------------------------------- #
# Save helpers
# --------------------------------------------------------------------------- #

def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if hasattr(o, "to_dict"):
            return o.to_dict()
        if hasattr(o, "__dict__"):
            return o.__dict__
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
