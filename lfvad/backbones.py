"""Frozen image backbones that return a pooled spatial grid of patch features."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (timm model id, kind)
BACKBONES = {
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", "vit"),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", "vit"),
    "clip_b16": ("vit_base_patch16_clip_224.openai", "vit"),
    "resnet50": ("resnet50.a1_in1k", "cnn"),
    "debug": ("vit_tiny_patch16_224", "vit"),  # random weights, for smoke tests only
}
IMG_SIZE = 224


class FrozenBackbone(nn.Module):
    def __init__(self, name: str, grid: int = 8):
        super().__init__()
        import timm
        model_id, kind = BACKBONES[name]
        kw = {"pretrained": name != "debug", "num_classes": 0}
        if kind == "vit":
            kw["img_size"] = IMG_SIZE
        self.model = timm.create_model(model_id, **kw).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = getattr(self.model, "pretrained_cfg", {}) or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.kind, self.grid, self.name = kind, grid, name

    @property
    def dim(self) -> int:
        return self.model.num_features

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """x: [B,3,224,224] uint8 RGB -> [B, grid*grid, D] float."""
        x = (x_uint8.float() / 255.0 - self.mean) / self.std
        f = self.model.forward_features(x)
        if self.kind == "vit":
            f = f[:, getattr(self.model, "num_prefix_tokens", 1):]
            b, n, d = f.shape
            h = int(math.isqrt(n))
            f = f.transpose(1, 2).reshape(b, d, h, h)
        f = F.adaptive_avg_pool2d(f.float(), self.grid)
        return f.flatten(2).transpose(1, 2)
