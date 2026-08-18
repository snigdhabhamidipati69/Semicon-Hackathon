"""
model.py — baseline residual CNN + PixelShuffle architecture.

Explicitly a conservative baseline (per spec), not a claimed optimum:
  * No GAN / diffusion / perceptual objective anywhere in this file.
  * Global skip connection via bilinear-upsampled input, so the network only
    has to learn a *correction* (denoise + missing high-freq detail) on top
    of a safe interpolation, rather than hallucinating the image from
    scratch. This is the main mechanism that keeps weak defects intact.
  * Lightweight channel attention (squeeze-and-excite) is optional and off
    by default; enable via `use_attention=True` if val metrics show it helps
    without smoothing out weak anomalies.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Lightweight squeeze-and-excite block."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.PReLU(hidden),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.pool(x))
        return x * w


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, use_attention: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act1 = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.attn = ChannelAttention(channels) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act1(self.conv1(x))
        out = self.conv2(out)
        out = self.attn(out)
        return residual + out


class DenoiseSRNet(nn.Module):
    """
    Blind denoising + 2x super-resolution network.

    Pipeline:
      1. Shallow feature extractor (PReLU).
      2. N residual blocks (the "denoising branch") predicting correction
         features at input resolution.
      3. PixelShuffle x2 reconstruction head producing a residual detail map
         at 2x resolution.
      4. Output = bilinear-upsampled(input) + residual detail map.
         The global skip keeps a safe, non-hallucinated baseline; the
         network only needs to learn the delta.

    Input:  (B, 1, H, W) float32 in [0, 1]
    Output: (B, 1, 2H, 2W) float32, NOT yet clipped (caller clips before save)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        num_blocks: int = 12,
        use_attention: bool = False,
        scale: int = 2,
    ):
        super().__init__()
        self.scale = scale

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.PReLU(base_channels),
        )

        self.body = nn.Sequential(
            *[
                ResidualBlock(base_channels, use_attention=use_attention)
                for _ in range(num_blocks)
            ]
        )
        # Fuse body output back with stem features (long skip within the
        # feature extractor, standard residual-in-residual pattern).
        self.body_fuse = nn.Conv2d(base_channels, base_channels, 3, padding=1)

        upsample_channels = in_channels * (scale ** 2)
        self.recon_head = nn.Sequential(
            nn.Conv2d(base_channels, upsample_channels, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        body_out = self.body(feat)
        body_out = self.body_fuse(body_out) + feat  # residual-in-residual

        detail = self.recon_head(body_out)

        base = F.interpolate(
            x, scale_factor=self.scale, mode="bilinear", align_corners=False
        )
        return base + detail

    @torch.no_grad()
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: dict) -> DenoiseSRNet:
    """Construct a model from a config dict (see train.py / infer.py)."""
    return DenoiseSRNet(
        in_channels=config.get("in_channels", 1),
        base_channels=config.get("base_channels", 64),
        num_blocks=config.get("num_blocks", 12),
        use_attention=config.get("use_attention", False),
        scale=config.get("scale", 2),
    )


DEFAULT_CONFIG = {
    "in_channels": 1,
    "base_channels": 64,
    "num_blocks": 12,
    "use_attention": False,
    "scale": 2,
    "arch_version": "residual_cnn_pixelshuffle_v1",
}
