"""
losses.py — Charbonnier + SSIM + Sobel gradient loss.

No GAN, diffusion, or perceptual-network losses anywhere here — those are
explicitly excluded per the architecture decision, since they can invent
plausible-looking wafer structure that was never in the input.

The gradient loss is intentionally given a small default weight: it exists
to discourage the network from washing out line breaks and micro-bridges,
not to sharpen edges aggressively (aggressive edge sharpening on noisy
input can amplify noise into fake structure, which is exactly what we're
trying to avoid).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Smooth L1-like loss, more robust to outliers than plain L1/L2."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps2))


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.outer(g)
    return window_2d.unsqueeze(0).unsqueeze(0)  # 1x1xKxK


class SSIMLoss(nn.Module):
    """1 - SSIM, computed on single-channel images in [0, 1]."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.register_buffer("window", torch.empty(0), persistent=False)

    def _get_window(self, device, dtype) -> torch.Tensor:
        if self.window.numel() == 0 or self.window.device != device:
            self.window = _gaussian_window(self.window_size, self.sigma, device, dtype)
        return self.window

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        window = self._get_window(pred.device, pred.dtype)
        pad = self.window_size // 2

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2

        mu_p = F.conv2d(pred, window, padding=pad)
        mu_t = F.conv2d(target, window, padding=pad)

        mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

        sigma_p2 = F.conv2d(pred * pred, window, padding=pad) - mu_p2
        sigma_t2 = F.conv2d(target * target, window, padding=pad) - mu_t2
        sigma_pt = F.conv2d(pred * target, window, padding=pad) - mu_pt

        ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / (
            (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
        )
        return 1.0 - ssim_map.mean()


class SobelGradientLoss(nn.Module):
    """L1 loss between Sobel gradient magnitudes of pred and target."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("kx", kx, persistent=False)
        self.register_buffer("ky", ky, persistent=False)

    def _gradient_mag(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.kx.to(x.dtype), padding=1)
        gy = F.conv2d(x, self.ky.to(x.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._gradient_mag(pred), self._gradient_mag(target))


class CombinedLoss(nn.Module):
    """
    Weighted sum: Charbonnier + SSIM + (small) gradient loss.

    Default weights are conservative: gradient loss is capped low so it
    cannot amplify noise into fake sharpened structure. Tune via config,
    but keep grad_weight small relative to recon_weight unless validation
    (Phase 3) shows defect edges are being lost.
    """

    def __init__(
        self,
        recon_weight: float = 1.0,
        ssim_weight: float = 0.2,
        grad_weight: float = 0.05,
    ):
        super().__init__()
        self.recon_weight = recon_weight
        self.ssim_weight = ssim_weight
        self.grad_weight = grad_weight
        self.recon = CharbonnierLoss()
        self.ssim = SSIMLoss()
        self.grad = SobelGradientLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        l_recon = self.recon(pred, target)
        l_ssim = self.ssim(pred, target)
        l_grad = self.grad(pred, target)
        total = (
            self.recon_weight * l_recon
            + self.ssim_weight * l_ssim
            + self.grad_weight * l_grad
        )
        return {
            "total": total,
            "recon": l_recon.detach(),
            "ssim": l_ssim.detach(),
            "grad": l_grad.detach(),
        }
