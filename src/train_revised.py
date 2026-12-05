
"""
train.py
--------
Revised training utilities for the COMPVIS project.

Training design:

1. DA2 revised metric fine-tuning
   - Objective: metric depth prediction
   - Loss: SILog + lambda_absrel * AbsRel
   - Checkpoint selection: native-resolution validation raw AbsRel

2. MiDaS revised relative inverse-depth adaptation
   - Objective: relative inverse-depth structure
   - Loss: differentiable per-image affine alignment to inverse ground truth,
           then depth-space SILog + AbsRel
   - Checkpoint selection: native-resolution validation per-image affine
     inverse_depth AbsRel

Important:
    MiDaS revised training should not be described as direct metric-depth
    fine-tuning. It is affine-aligned relative inverse-depth adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal, Optional
import json
import time
import math
import gc

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm
import pandas as pd

import loss as loss_lib
import evaluate
import models


TrainTarget = Literal["da2_metric", "midas_relative_inverse"]


@dataclass
class TrainConfig:
    model_key: str
    train_target: TrainTarget

    epochs: int = 15
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lambda_absrel: float = 0.1
    variance_focus: float = 0.85

    use_amp: bool = True
    amp_dtype: str = "bfloat16"  # recommended on A100

    grad_clip_norm: Optional[float] = 1.0

    max_train_batches: Optional[int] = None
    max_val_batches: Optional[int] = None

    checkpoint_path: str = ""
    history_csv_path: str = ""
    history_json_path: str = ""

    selection_metric: str = "abs_rel"
    selection_mode: str = "min"

    min_depth: float = 1e-3
    max_depth: float = 10.0


def _get_amp_dtype(dtype_name: str):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {dtype_name}")


def _autocast_context(device, enabled: bool, dtype_name: str):
    if not enabled or str(device) == "cpu":
        return torch.amp.autocast(device_type="cpu", enabled=False)

    return torch.amp.autocast(
        device_type="cuda",
        dtype=_get_amp_dtype(dtype_name),
        enabled=True,
    )


def get_trainable_parameters(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    params = get_trainable_parameters(model)
    if len(params) == 0:
        raise ValueError("No trainable parameters found. Did you freeze everything?")
    return AdamW(params, lr=lr, weight_decay=weight_decay)


def keep_frozen_backbone_eval(model: nn.Module) -> None:
    """
    If the wrapper has a frozen backbone at model.model.pretrained,
    keep that backbone in eval mode during training.

    This prevents train-time stochastic behavior in frozen encoders.
    Decoder/head layers remain in train mode.
    """
    inner = getattr(model, "model", None)
    backbone = getattr(inner, "pretrained", None)

    if backbone is None:
        return

    params = list(backbone.parameters())
    if len(params) == 0:
        return

    if all(not p.requires_grad for p in params):
        backbone.eval()


def compute_training_loss(
    model: nn.Module,
    batch: dict,
    train_target: TrainTarget,
    config: TrainConfig,
    device,
):
    images = batch["image"].to(device, non_blocking=True)
    gt = batch["depth"].to(device, non_blocking=True)

    mask = loss_lib.make_train_mask(
        gt,
        min_depth=config.min_depth,
        max_depth=config.max_depth,
    )

    pred = model(images)

    if train_target == "da2_metric":
        return loss_lib.da2_metric_loss(
            pred_depth=pred,
            gt_depth=gt,
            mask=mask,
            lambda_absrel=config.lambda_absrel,
            variance_focus=config.variance_focus,
            min_depth=config.min_depth,
            max_depth=config.max_depth,
        )

    if train_target == "midas_relative_inverse":
        return loss_lib.midas_relative_inverse_loss(
            pred_raw=pred,
            gt_depth=gt,
            mask=mask,
            lambda_absrel=config.lambda_absrel,
            variance_focus=config.variance_focus,
            min_depth=config.min_depth,
            max_depth=config.max_depth,
        )

    raise ValueError(f"Unknown train_target: {train_target}")


def train_one_epoch(
    model: nn.Module,
    train_loader,
    optimizer,
    scheduler,
    config: TrainConfig,
    device,
    epoch: int,
):
    model.train()
    keep_frozen_backbone_eval(model)

    running = {}
    n_steps = 0

    pbar = tqdm(train_loader, desc=f"train epoch {epoch:02d}")

    for batch_idx, batch in enumerate(pbar):
        if config.max_train_batches is not None and batch_idx >= config.max_train_batches:
            break

        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, enabled=config.use_amp, dtype_name=config.amp_dtype):
            train_loss, logs = compute_training_loss(
                model=model,
                batch=batch,
                train_target=config.train_target,
                config=config,
                device=device,
            )

        if not torch.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {batch_idx}: {train_loss}")

        train_loss.backward()

        if config.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                get_trainable_parameters(model),
                max_norm=config.grad_clip_norm,
            )

        optimizer.step()

        n_steps += 1

        for k, v in logs.items():
            running[k] = running.get(k, 0.0) + float(v)

        avg_loss = running.get("loss", 0.0) / max(n_steps, 1)
        pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

    if scheduler is not None:
        scheduler.step()

    if n_steps == 0:
        raise RuntimeError("No training steps were run.")

    averaged = {f"train_{k}": v / n_steps for k, v in running.items()}
    averaged["train_steps"] = n_steps
    averaged["lr"] = optimizer.param_groups[0]["lr"]

    return averaged


@torch.no_grad()
def run_validation_for_checkpoint(
    model: nn.Module,
    val_eval_loader,
    config: TrainConfig,
    device,
):
    """
    Native-resolution validation used for checkpoint selection.

    DA2:
        raw metric AbsRel

    MiDaS:
        per-image affine inverse_depth AbsRel
    """
    model.eval()

    if config.train_target == "da2_metric":
        val_result = evaluate.evaluate_raw(
            model=model,
            loader=val_eval_loader,
            model_name="DA2",
            stage=config.model_key,
            device=device,
            min_depth=config.min_depth,
            max_depth=config.max_depth,
            max_batches=config.max_val_batches,
            desc=f"val raw {config.model_key}",
        )
        val_result["validation_selection_protocol"] = "raw_metric"

    elif config.train_target == "midas_relative_inverse":
        val_result = evaluate.evaluate_per_image_affine(
            model=model,
            loader=val_eval_loader,
            model_name="MiDaS",
            stage=config.model_key,
            mapping_space="inverse_depth",
            device=device,
            min_depth=config.min_depth,
            max_depth=config.max_depth,
            max_batches=config.max_val_batches,
            desc=f"val per-image inverse {config.model_key}",
        )
        val_result["validation_selection_protocol"] = "per_image_affine_inverse_depth"

    else:
        raise ValueError(f"Unknown train_target: {config.train_target}")

    return val_result


def is_better(value: float, best: Optional[float], mode: str = "min") -> bool:
    if best is None:
        return True
    if mode == "min":
        return value < best
    if mode == "max":
        return value > best
    raise ValueError(f"Unknown selection mode: {mode}")


def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    config: TrainConfig,
    epoch: int,
    best_metric: float,
    val_result: dict,
    path: str | Path,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "selection_metric": config.selection_metric,
        "selection_mode": config.selection_mode,
        "val_result": val_result,
        "config": asdict(config),
    }

    torch.save(payload, path)


def train_model(
    model: nn.Module,
    train_loader,
    val_eval_loader,
    config: TrainConfig,
    device: str | torch.device = "cuda",
):
    """
    Full training loop.

    Returns:
        history_df
    """
    device = torch.device(device)
    model = model.to(device)

    optimizer = build_optimizer(
        model=model,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(config.epochs, 1),
        eta_min=config.lr * 0.05,
    )

    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total_m = sum(p.numel() for p in model.parameters()) / 1e6

    print("=" * 100)
    print(f"Training {config.model_key}")
    print(f"Target: {config.train_target}")
    print(f"Total params: {total_m:.3f}M | Trainable params: {trainable_m:.3f}M")
    print(f"Epochs: {config.epochs} | LR: {config.lr} | WD: {config.weight_decay}")
    print(f"Checkpoint path: {config.checkpoint_path}")
    print("=" * 100)

    history = []
    best_metric = None
    best_epoch = None

    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.time()

        train_logs = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=device,
            epoch=epoch,
        )

        val_result = run_validation_for_checkpoint(
            model=model,
            val_eval_loader=val_eval_loader,
            config=config,
            device=device,
        )

        metric_value = float(val_result[config.selection_metric])

        improved = is_better(
            value=metric_value,
            best=best_metric,
            mode=config.selection_mode,
        )

        if improved:
            best_metric = metric_value
            best_epoch = epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                epoch=epoch,
                best_metric=best_metric,
                val_result=val_result,
                path=config.checkpoint_path,
            )

        row = {
            "epoch": epoch,
            "model_key": config.model_key,
            "train_target": config.train_target,
            "selection_metric": config.selection_metric,
            "selection_value": metric_value,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "improved": improved,
            "epoch_time_sec": time.time() - epoch_start,
        }

        row.update(train_logs)

        # Include core validation metrics
        for k in [
            "abs_rel",
            "rmse",
            "rmse_log",
            "delta1",
            "delta2",
            "delta3",
            "near_2m_abs_rel",
            "near_2m_rmse",
            "obstacle_2m_f1",
            "obstacle_2m_iou",
            "clipped_fraction",
        ]:
            if k in val_result:
                row[f"val_{k}"] = val_result[k]

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_logs.get('train_loss', float('nan')):.4f} | "
            f"val_{config.selection_metric}={metric_value:.4f} | "
            f"best={best_metric:.4f} @ epoch {best_epoch} | "
            f"improved={improved}"
        )

        # Save history after every epoch
        if config.history_csv_path:
            Path(config.history_csv_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(config.history_csv_path, index=False)

        if config.history_json_path:
            Path(config.history_json_path).parent.mkdir(parents=True, exist_ok=True)
            with open(config.history_json_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time_min = (time.time() - start_time) / 60
    print(f"Training finished in {total_time_min:.2f} minutes.")
    print(f"Best {config.selection_metric}: {best_metric:.6f} at epoch {best_epoch}")
    print(f"Best checkpoint saved to: {config.checkpoint_path}")

    return pd.DataFrame(history)
