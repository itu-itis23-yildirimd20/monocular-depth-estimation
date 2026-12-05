
"""
models.py
---------
Model wrappers for the revised COMPVIS project.

Supported models:
1. Depth Anything V2 Metric Indoor, ViT-L
   - Pretrained checkpoint format:
       underlying model state_dict with keys like "pretrained..."
   - Fine-tuned checkpoint format:
       wrapper state_dict with keys like "mean", "std", "model.pretrained..."

2. MiDaS DPT-BEiT-Large-512
   - Pretrained checkpoint format:
       underlying model state_dict with keys like "pretrained.model..."
   - Fine-tuned checkpoint format:
       wrapper state_dict with keys like "mean_in", "std_in", "mean_m", "std_m",
       "model.pretrained.model..."

Native-resolution inference design:
    input:
        RGB image tensor in [0,1], shape (B,3,H,W), normally H=480,W=640.

    internal resize:
        DA2   -> 518x518
        MiDaS -> 512x512

    output:
        raw prediction resized back to native input resolution,
        shape (B,1,H,W).

Important interpretation:
    DA2 Metric Indoor output can be interpreted as metric depth-like output.
    MiDaS output is relative inverse-depth / disparity-like raw output and
    should not be interpreted as meters before calibration/alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import gc
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


ModelName = Literal["da2", "midas"]
ModelStage = Literal["pretrained", "finetuned"]


# --------------------------------------------------------------------------- #
# Utility helpers
# --------------------------------------------------------------------------- #

def _to_path_or_none(x) -> Optional[Path]:
    if x is None:
        return None
    return Path(x)


def _extract_state_dict(raw):
    """
    Accept common checkpoint formats:
        raw state_dict
        {"state_dict": ...}
        {"model": ...}
    """
    if isinstance(raw, dict) and "state_dict" in raw:
        return raw["state_dict"]
    if isinstance(raw, dict) and "model" in raw:
        return raw["model"]
    return raw


def _ensure_b1hw(y: torch.Tensor) -> torch.Tensor:
    """
    Convert model output to shape (B,1,H,W).

    Accepts:
        (B,H,W)
        (B,1,H,W)
    """
    if y.ndim == 3:
        y = y.unsqueeze(1)
    if y.ndim != 4 or y.shape[1] != 1:
        raise ValueError(f"Expected output shape (B,H,W) or (B,1,H,W), got {tuple(y.shape)}")
    return y


def _resize_image(
    x: torch.Tensor,
    size: tuple[int, int],
    mode: str = "bilinear",
) -> torch.Tensor:
    """
    Resize image-like tensor (B,C,H,W).
    """
    return F.interpolate(
        x,
        size=size,
        mode=mode,
        align_corners=False if mode in {"bilinear", "bicubic"} else None,
    )


def _resize_prediction_to(
    pred: torch.Tensor,
    size: tuple[int, int],
) -> torch.Tensor:
    """
    Resize prediction to requested spatial size.
    """
    pred = _ensure_b1hw(pred)
    return F.interpolate(pred, size=size, mode="bilinear", align_corners=False)


def _load_torch_checkpoint(path: Path, map_location="cpu"):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def _freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def count_parameters(model: nn.Module) -> dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_m": total / 1e6,
        "trainable_m": trainable / 1e6,
    }


# --------------------------------------------------------------------------- #
# Depth Anything V2 wrapper
# --------------------------------------------------------------------------- #

class DepthAnythingV2MetricWrapper(nn.Module):
    """
    Wrapper for Depth Anything V2 Metric Indoor ViT-L.

    Input conventions:
        - forward_model_input(x_norm):
            x_norm is already ImageNet-normalized and resized to 518x518.

        - predict_native(x01):
            x01 is RGB in [0,1] at native resolution.
            This method resizes + normalizes internally.
    """

    model_input_size = (518, 518)

    def __init__(
        self,
        da2_metric_repo_path: str | Path,
        pretrained_ckpt_path: str | Path | None = None,
        finetuned_ckpt_path: str | Path | None = None,
        max_depth: float = 20.0,
        freeze_backbone: bool = False,
        strict: bool = True,
    ):
        super().__init__()

        da2_metric_repo_path = Path(da2_metric_repo_path)
        if not da2_metric_repo_path.exists():
            raise FileNotFoundError(f"DA2 metric repo path not found: {da2_metric_repo_path}")

        # Avoid importing a wrong non-metric depth_anything_v2 module.
        for key in list(sys.modules.keys()):
            if "depth_anything_v2" in key:
                del sys.modules[key]

        if str(da2_metric_repo_path) not in sys.path:
            sys.path.insert(0, str(da2_metric_repo_path))

        from depth_anything_v2.dpt import DepthAnythingV2

        cfg = {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
            "use_bn": False,
            "use_clstoken": False,
            "max_depth": float(max_depth),
        }

        self.model = DepthAnythingV2(**cfg)

        # Buffers are included so original fine-tuned wrapper checkpoints
        # can be loaded strictly.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        pretrained_ckpt_path = _to_path_or_none(pretrained_ckpt_path)
        finetuned_ckpt_path = _to_path_or_none(finetuned_ckpt_path)

        if pretrained_ckpt_path is not None and finetuned_ckpt_path is not None:
            raise ValueError("Provide either pretrained_ckpt_path or finetuned_ckpt_path, not both.")

        self.stage = None

        if finetuned_ckpt_path is not None:
            raw = _load_torch_checkpoint(finetuned_ckpt_path, map_location="cpu")
            state = _extract_state_dict(raw)
            result = self.load_state_dict(state, strict=strict)
            self.stage = "finetuned"
            self.load_result = result

        elif pretrained_ckpt_path is not None:
            raw = _load_torch_checkpoint(pretrained_ckpt_path, map_location="cpu")
            state = _extract_state_dict(raw)
            result = self.model.load_state_dict(state, strict=strict)
            self.stage = "pretrained"
            self.load_result = result

        else:
            raise ValueError("Provide either pretrained_ckpt_path or finetuned_ckpt_path.")

        if freeze_backbone and hasattr(self.model, "pretrained"):
            _freeze_module(self.model.pretrained)

    def normalize_01(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01 - self.mean.to(x01.device, x01.dtype)) / self.std.to(x01.device, x01.dtype)

    def forward_model_input(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Forward already-normalized 518x518 input.
        """
        y = self.model(x_norm)
        return _ensure_b1hw(y)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Default forward expects ImageNet-normalized model-resolution input.
        This keeps training code explicit and avoids double-normalization.
        """
        return self.forward_model_input(x_norm)

    @torch.no_grad()
    def predict_native(self, x01: torch.Tensor) -> torch.Tensor:
        """
        Native-resolution inference.

        Args:
            x01: RGB in [0,1], shape (B,3,H,W)

        Returns:
            pred_native: raw DA2 prediction resized back to (H,W),
                         shape (B,1,H,W)
        """
        if x01.ndim != 4 or x01.shape[1] != 3:
            raise ValueError(f"x01 must have shape (B,3,H,W), got {tuple(x01.shape)}")

        native_size = tuple(x01.shape[-2:])

        x = _resize_image(x01, self.model_input_size, mode="bilinear")
        x = self.normalize_01(x)

        pred = self.forward_model_input(x)
        pred_native = _resize_prediction_to(pred, native_size)
        return pred_native


# --------------------------------------------------------------------------- #
# MiDaS wrapper
# --------------------------------------------------------------------------- #

class MiDaSDPTBEiTLarge512Wrapper(nn.Module):
    """
    Wrapper for MiDaS DPT-BEiT-Large-512.

    Interpretation:
        Raw output is relative inverse-depth / disparity-like, not metric meters.

    Input conventions:
        - forward_midas_input(x_midas):
            x_midas is already normalized with mean=0.5/std=0.5 and resized to 512x512.

        - forward_from_imagenet_normalized(x_norm):
            x_norm is ImageNet-normalized RGB; first unnormalized back to [0,1],
            then converted to MiDaS normalization.

        - predict_native(x01):
            x01 is RGB in [0,1] at native resolution.
    """

    model_input_size = (512, 512)

    def __init__(
        self,
        midas_repo_path: str | Path,
        pretrained_ckpt_path: str | Path | None = None,
        finetuned_ckpt_path: str | Path | None = None,
        freeze_backbone: bool = False,
        strict: bool = True,
    ):
        super().__init__()

        midas_repo_path = Path(midas_repo_path)
        if not midas_repo_path.exists():
            raise FileNotFoundError(f"MiDaS repo path not found: {midas_repo_path}")

        # Instantiate from local repo with pretrained=False to avoid internet/cache dependency.
        self.model = torch.hub.load(
            str(midas_repo_path),
            "DPT_BEiT_L_512",
            source="local",
            pretrained=False,
            trust_repo=True,
        )

        # Buffers match original fine-tuned wrapper checkpoint.
        # mean_in/std_in: ImageNet normalization used by our training dataset.
        # mean_m/std_m: MiDaS normalization for RGB in [0,1].
        self.register_buffer("mean_in", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std_in", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("mean_m", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("std_m", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

        pretrained_ckpt_path = _to_path_or_none(pretrained_ckpt_path)
        finetuned_ckpt_path = _to_path_or_none(finetuned_ckpt_path)

        if pretrained_ckpt_path is not None and finetuned_ckpt_path is not None:
            raise ValueError("Provide either pretrained_ckpt_path or finetuned_ckpt_path, not both.")

        self.stage = None

        if finetuned_ckpt_path is not None:
            raw = _load_torch_checkpoint(finetuned_ckpt_path, map_location="cpu")
            state = _extract_state_dict(raw)
            result = self.load_state_dict(state, strict=strict)
            self.stage = "finetuned"
            self.load_result = result

        elif pretrained_ckpt_path is not None:
            raw = _load_torch_checkpoint(pretrained_ckpt_path, map_location="cpu")
            state = _extract_state_dict(raw)
            result = self.model.load_state_dict(state, strict=strict)
            self.stage = "pretrained"
            self.load_result = result

        else:
            raise ValueError("Provide either pretrained_ckpt_path or finetuned_ckpt_path.")

        if freeze_backbone and hasattr(self.model, "pretrained"):
            _freeze_module(self.model.pretrained)

    def normalize_midas_01(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01 - self.mean_m.to(x01.device, x01.dtype)) / self.std_m.to(x01.device, x01.dtype)

    def unnormalize_imagenet(self, x_norm: torch.Tensor) -> torch.Tensor:
        x01 = x_norm * self.std_in.to(x_norm.device, x_norm.dtype) + self.mean_in.to(x_norm.device, x_norm.dtype)
        return torch.clamp(x01, 0.0, 1.0)

    def forward_midas_input(self, x_midas: torch.Tensor) -> torch.Tensor:
        """
        Forward already-MiDaS-normalized 512x512 input.
        """
        y = self.model(x_midas)
        return _ensure_b1hw(y)

    def forward_from_imagenet_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        For compatibility with training datasets that return ImageNet-normalized images.
        """
        x01 = self.unnormalize_imagenet(x_norm)
        x = _resize_image(x01, self.model_input_size, mode="bilinear")
        x = self.normalize_midas_01(x)
        return self.forward_midas_input(x)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Default forward expects ImageNet-normalized RGB input and converts it to
        MiDaS input normalization internally.
        """
        return self.forward_from_imagenet_normalized(x_norm)

    @torch.no_grad()
    def predict_native(self, x01: torch.Tensor) -> torch.Tensor:
        """
        Native-resolution inference.

        Args:
            x01: RGB in [0,1], shape (B,3,H,W)

        Returns:
            pred_native: raw MiDaS prediction resized back to (H,W),
                         shape (B,1,H,W)
        """
        if x01.ndim != 4 or x01.shape[1] != 3:
            raise ValueError(f"x01 must have shape (B,3,H,W), got {tuple(x01.shape)}")

        native_size = tuple(x01.shape[-2:])

        x = _resize_image(x01, self.model_input_size, mode="bilinear")
        x = self.normalize_midas_01(x)

        pred = self.forward_midas_input(x)
        pred_native = _resize_prediction_to(pred, native_size)
        return pred_native


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

@dataclass
class ModelSpec:
    name: ModelName
    stage: ModelStage
    checkpoint_path: str
    repo_path: str
    output_type: str


def load_depth_model(
    name: ModelName,
    stage: ModelStage,
    repo_path: str | Path,
    checkpoint_path: str | Path,
    freeze_backbone: bool = False,
    device: str | torch.device = "cuda",
    strict: bool = True,
) -> nn.Module:
    """
    Load one of the supported models.

    Args:
        name:
            "da2" or "midas"
        stage:
            "pretrained" or "finetuned"
        repo_path:
            DA2 metric repo path for DA2, local MiDaS repo path for MiDaS.
        checkpoint_path:
            pretrained raw checkpoint or fine-tuned wrapper checkpoint.
        freeze_backbone:
            useful for training; not needed for evaluation.
        device:
            target device.
        strict:
            strict checkpoint loading.

    Returns:
        model wrapper on device, eval mode by default.
    """
    name = name.lower()
    stage = stage.lower()

    if name == "da2":
        if stage == "pretrained":
            model = DepthAnythingV2MetricWrapper(
                da2_metric_repo_path=repo_path,
                pretrained_ckpt_path=checkpoint_path,
                finetuned_ckpt_path=None,
                freeze_backbone=freeze_backbone,
                strict=strict,
            )
        elif stage == "finetuned":
            model = DepthAnythingV2MetricWrapper(
                da2_metric_repo_path=repo_path,
                pretrained_ckpt_path=None,
                finetuned_ckpt_path=checkpoint_path,
                freeze_backbone=freeze_backbone,
                strict=strict,
            )
        else:
            raise ValueError(f"Unknown DA2 stage: {stage}")

    elif name == "midas":
        if stage == "pretrained":
            model = MiDaSDPTBEiTLarge512Wrapper(
                midas_repo_path=repo_path,
                pretrained_ckpt_path=checkpoint_path,
                finetuned_ckpt_path=None,
                freeze_backbone=freeze_backbone,
                strict=strict,
            )
        elif stage == "finetuned":
            model = MiDaSDPTBEiTLarge512Wrapper(
                midas_repo_path=repo_path,
                pretrained_ckpt_path=None,
                finetuned_ckpt_path=checkpoint_path,
                freeze_backbone=freeze_backbone,
                strict=strict,
            )
        else:
            raise ValueError(f"Unknown MiDaS stage: {stage}")

    else:
        raise ValueError(f"Unknown model name: {name}")

    model = model.to(device)
    model.eval()
    return model


def clear_model(model: Optional[nn.Module] = None) -> None:
    """
    Helper to free GPU memory between model tests/evaluations.
    """
    if model is not None:
        model.cpu()
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
