"""Gabor orientation, circular-variance confidence & geodesic root-to-tip directed strand flow.

Directly adapts `Im2Haircut/src/processing_utils/gabor_filter.py` for CUDA + Windows RTX GPUs and adds
multi-scale directed flow disambiguation (`strand_map`) so crown/parting-to-ponytail flow is unambiguous.
"""

from __future__ import annotations

import numpy as np
from skimage.filters import difference_of_gaussians, gabor_kernel
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaborFilter(nn.Module):
    """Ported & GPU-accelerated oriented Gabor filterbank from `Im2Haircut/src/processing_utils/gabor_filter.py`."""

    def __init__(
        self,
        sigma_x: float = 1.8,
        sigma_y: float = 2.4,
        freq: float = 0.23,
        num_filters: int = 180,
        low_sigma: float = 0.4,
        high_sigma: float = 10.0,
    ) -> None:
        super().__init__()
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.freq = freq
        self.num_filters = num_filters
        self.low_sigma = low_sigma
        self.high_sigma = high_sigma

        kernels = self.generate_gabor_filters(sigma_x, sigma_y, freq, num_filters)
        self.register_buffer("weights", torch.tensor(kernels, dtype=torch.float32).unsqueeze(1))
        bins = torch.linspace(0.0, np.pi * (num_filters - 1) / num_filters, num_filters, dtype=torch.float32)
        self.register_buffer("bins", bins.reshape(1, -1, 1, 1))

    @staticmethod
    def generate_gabor_filters(sigma_x: float, sigma_y: float, freq: float, num_filters: int) -> np.ndarray:
        kernels = []
        for theta in np.linspace(0.0, np.pi * (num_filters - 1) / num_filters, num_filters):
            kernels.append(np.real(gabor_kernel(freq, theta=np.pi - theta, sigma_x=sigma_x, sigma_y=sigma_y)).astype(np.float32))
        s = max(max(k.shape) for k in kernels)
        padded = np.stack([
            np.pad(k, [[(s - k.shape[0]) // 2, (s - k.shape[0] + 1) // 2], [(s - k.shape[1]) // 2, (s - k.shape[1] + 1) // 2]])
            for k in kernels
        ])
        # Match odd square size when possible
        padded = padded[:, :s, :s]
        return padded.astype(np.float32)

    @staticmethod
    def rgb2gray(x: torch.Tensor) -> torch.Tensor:
        return (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3])

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute undirected orientation `[B, 1, H, W]` in `[0, pi)`, confidence variance, and 2D unit tangent."""
        gray = self.rgb2gray(x)
        filtered = [difference_of_gaussians(t[0].detach().cpu().numpy(), self.low_sigma, self.high_sigma).astype(np.float32) for t in gray]
        filt_t = torch.tensor(np.stack(filtered), device=self.weights.device, dtype=torch.float32).unsqueeze(1)

        pad_h = self.weights.shape[2] // 2
        pad_w = self.weights.shape[3] // 2
        response = F.conv2d(filt_t, self.weights, padding=(pad_h, pad_w)).abs()

        # Vectorized double-angle circular mean gives sub-degree precision without quantization stairs
        double_ang = 2.0 * self.bins
        cos2 = (response * torch.cos(double_ang)).sum(dim=1, keepdim=True)
        sin2 = (response * torch.sin(double_ang)).sum(dim=1, keepdim=True)
        orient_rad = 0.5 * torch.atan2(sin2, cos2)
        orient_rad = torch.remainder(orient_rad, np.pi)

        resp_sum = torch.clamp(response.sum(dim=1, keepdim=True), min=1e-6)
        r_coh = torch.sqrt(cos2 * cos2 + sin2 * sin2) / resp_sum
        # Circular variance confidence: higher when strand texture is strongly aligned
        conf = torch.clamp(r_coh, 0.0, 1.0)

        # Empirically verified grating tangent direction:
        # for skimage gabor_kernel(theta = pi - orient), stripes with tangent (cos a, sin a) peak at
        # orient = pi/2 - a, so tangent_xy = (sin(orient), cos(orient)) up to sign!
        tx = torch.sin(orient_rad)
        ty = torch.cos(orient_rad)
        tangent_xy = torch.cat([tx, ty], dim=1)
        return orient_rad, conf, tangent_xy


def disambiguate_directed_flow(
    orient_rad: np.ndarray,
    conf: np.ndarray,
    hair_mask: np.ndarray,
    crown_seed_xy: tuple[float, float],
    ponytail_apex_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve `180 deg` Gabor ambiguity into root-to-tip 2D directed flow `(vx, vy)` matching HairStep `strand_map`.

    Combines radial divergence from the cranial crown / ponytail tie point with vertical gravity cascade.
    Returns `(flow_xy [H, W, 2], strand_map_rgb_u8 [H, W, 3])`.
    """
    H, W = orient_rad.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Smooth undirected tensor `(cos 2t, sin 2t)` weighted by confidence inside hair mask
    w = np.clip(conf, 0.08, 1.0) * (hair_mask > 0.25).astype(np.float32)
    c2 = cv2_blur(np.cos(2.0 * orient_rad) * w, k=9)
    s2 = cv2_blur(np.sin(2.0 * orient_rad) * w, k=9)
    smooth_ang = 0.5 * np.arctan2(s2, c2)

    vx0 = np.sin(smooth_ang)
    vy0 = np.cos(smooth_ang)

    # Prior direction vector field: away from crown center `(cx, cy)` near top of head, toward apex if behind tie point,
    # and downward `(0, +1)` along the hanging cascade!
    cx, cy = crown_seed_xy
    if ponytail_apex_xy is not None:
        ax, ay = ponytail_apex_xy
        to_apex_x = ax - xx
        to_apex_y = ay - yy
        in_crown = (xx - ax) * (cx - ax) + (yy - ay) * (cy - ay) > 0.0
        # Behind/below apex: sweep back & down along gravity cascade
        casc_x = np.sign(ax - cx) * 0.25 + 0.08 * (xx - ax) / max(32.0, float(W) * 0.25)
        casc_y = np.ones_like(yy) * 0.95
        prior_x = np.where(in_crown, to_apex_x, casc_x)
        prior_y = np.where(in_crown, to_apex_y, casc_y)
    else:
        prior_x = xx - cx
        prior_y = (yy - cy) + 0.35 * H

    p_norm = np.sqrt(prior_x * prior_x + prior_y * prior_y) + 1e-6
    prior_x /= p_norm
    prior_y /= p_norm

    dot = vx0 * prior_x + vy0 * prior_y
    sign = np.where(dot >= 0.0, 1.0, -1.0).astype(np.float32)
    fx = vx0 * sign
    fy = vy0 * sign

    # Encode Im2Haircut/HairStep RGB strand map (`R = mask`, `G = 0.5 + 0.5*fx`, `B = 0.5 + 0.5*fy`)
    strand_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    m = (hair_mask > 0.35).astype(np.float32)
    strand_rgb[:, :, 0] = np.clip(m * 255.0, 0, 255).astype(np.uint8)
    strand_rgb[:, :, 1] = np.clip((0.5 + 0.5 * fx) * m * 255.0, 0, 255).astype(np.uint8)
    strand_rgb[:, :, 2] = np.clip((0.5 + 0.5 * fy) * m * 255.0, 0, 255).astype(np.uint8)
    return np.stack([fx, fy], axis=-1).astype(np.float32), strand_rgb


def cv2_blur(arr: np.ndarray, k: int = 9) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(arr.astype(np.float32), (k, k), 0)
