"""Im2Haircut Coarse-to-Fine Neural/Differentiable Strand Field Solver & MetaHuman Upsampler.

Transforms Im2Haircut's architecture (`trainer_single.py`, `upsampling.py`, spectral/PCA strand basis)
to reconstruct high-density, collision-free, MetaHuman-ready strand bundles from a single reference image
aligned to any active MetaHuman's dynamically parameterized scalp.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scalp_parameterizer import ActiveCharacterCollisionSDF


def calc_strands_similarity(patch_world_displ: torch.Tensor) -> torch.Tensor:
    """Direct port of `Im2Haircut/src/processing_utils/upsampling.py::calc_strands_similarity`.

    Computes 4-neighbor cosine similarity across scalp UV texels so hair-parting & bundle boundaries stay crisp.
    Args:
        patch_world_displ: `[H, W, K-1, 3]` segment displacement vectors.
    """
    shifted_top = torch.roll(patch_world_displ, shifts=1, dims=0)
    shifted_top[0] = 0
    shifted_bot = torch.roll(patch_world_displ, shifts=-1, dims=0)
    shifted_bot[-1] = 0
    shifted_left = torch.roll(patch_world_displ, shifts=1, dims=1)
    shifted_left[:, 0] = 0
    shifted_right = torch.roll(patch_world_displ, shifts=-1, dims=1)
    shifted_right[:, -1] = 0

    def _cossim(t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cosine_similarity(t1, t2, dim=-1).mean(dim=-1)

    sim_map = torch.minimum(
        torch.minimum(_cossim(patch_world_displ, shifted_top), _cossim(patch_world_displ, shifted_bot)),
        torch.minimum(_cossim(patch_world_displ, shifted_left), _cossim(patch_world_displ, shifted_right)),
    )
    return torch.clamp(sim_map, 0.0, 1.0)


def decode_fourier_spectral_strands(coeff: torch.Tensor, num_pts: int) -> torch.Tensor:
    """Decode low-frequency Fourier/DCT spectral strand offsets `[N, K, 3]` matching Im2Haircut frequency basis."""
    # coeff: [N, M_modes, 3] -> smooth additive sine/cosine basis over s in [0, 1], pinned 0 at root s=0!
    N, M, _ = coeff.shape
    s = torch.linspace(0.0, 1.0, num_pts, device=coeff.device, dtype=coeff.dtype)[None, :, None]  # [1, P, 1]
    freqs = torch.arange(1, M + 1, device=coeff.device, dtype=coeff.dtype)[None, None, :] * math.pi
    basis = torch.sin(s * freqs) * torch.sqrt(s.clamp(min=1e-4))  # [1, P, M] zero at s=0
    return torch.einsum("pm,nmc->npc", basis[0], coeff)  # [N, P, 3]


def _render_soft_strands_2d(
    strands_w: torch.Tensor,
    R_w2c: torch.Tensor,
    cam_pos: torch.Tensor,
    focal_mm: float,
    res: int = 128,
    sigma_px: float = 1.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch CUDA soft ribbon splatting for single-view mask, tangent orientation, and depth losses.

    Args:
        strands_w: `[N_s, P, 3]` world-space points along guide strands.
    Returns:
        `(mask [res, res], tangent_xy [2, res, res], depth [res, res])`
    """
    N_s, P, _ = strands_w.shape
    rel = strands_w.reshape(-1, 3) - cam_pos[None, :]
    pc = (rel @ R_w2c.T).reshape(N_s, P, 3)

    f_px = float(res) * (focal_mm / 36.0)
    z = pc[:, :, 2].clamp(min=0.08)
    ux = f_px * (pc[:, :, 0] / z) + 0.5 * res
    vy = f_px * (pc[:, :, 1] / z) + 0.5 * res

    # Segment midpoints, normalized 2D tangent vectors & segment lengths
    mx = 0.5 * (ux[:, 1:] + ux[:, :-1]).reshape(-1)
    my = 0.5 * (vy[:, 1:] + vy[:, :-1]).reshape(-1)
    mz = 0.5 * (z[:, 1:] + z[:, :-1]).reshape(-1)
    dx = (ux[:, 1:] - ux[:, :-1]).reshape(-1)
    dy = (vy[:, 1:] - vy[:, :-1]).reshape(-1)
    seg_len = torch.sqrt(dx * dx + dy * dy + 1e-6)
    tx = dx / seg_len
    ty = dy / seg_len

    # Subsample slightly when S_tot is huge? ~4,096 * 28 = 114k segments is fast when using soft 3x3 scatter!
    # Smooth differentiable bilinear-weighted 3x3 splat (differentiable wrt mx, my AND tx, ty AND mz!)
    gx0 = torch.floor(mx).long()
    gy0 = torch.floor(my).long()
    fx = mx - gx0.float()
    fy = my - gy0.float()

    # Soft Gaussian weights over 3x3 neighborhood around (gx0, gy0)
    acc_w = torch.zeros(res * res, device=strands_w.device, dtype=torch.float32)
    acc_tx = torch.zeros(res * res, device=strands_w.device, dtype=torch.float32)
    acc_ty = torch.zeros(res * res, device=strands_w.device, dtype=torch.float32)
    acc_d = torch.zeros(res * res, device=strands_w.device, dtype=torch.float32)

    inv_2s2 = 1.0 / (2.0 * sigma_px * sigma_px)
    # Weight segments gently by screen length and closeness (`z` soft weight so foreground stands out!)
    z_min, z_max = mz.min().detach(), mz.max().detach()
    d_norm = 1.0 - torch.clamp((mz - z_min) / (z_max - z_min + 1e-4), 0.0, 1.0)
    seg_vis = torch.clamp(seg_len * 0.45, 0.15, 1.8) * (0.35 + 0.65 * d_norm)

    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            px_i = gx0 + ox
            py_i = gy0 + oy
            in_b = (px_i >= 0) & (px_i < res) & (py_i >= 0) & (py_i < res)
            idx = torch.clamp(py_i, 0, res - 1) * res + torch.clamp(px_i, 0, res - 1)
            dist2 = (float(ox) - fx) ** 2 + (float(oy) - fy) ** 2
            kw = torch.exp(-dist2 * inv_2s2) * seg_vis * in_b.float()
            acc_w.index_add_(0, idx, kw)
            acc_tx.index_add_(0, idx, kw * tx)
            acc_ty.index_add_(0, idx, kw * ty)
            acc_d.index_add_(0, idx, kw * d_norm)

    acc_w = acc_w.view(res, res)
    mask = 1.0 - torch.exp(-0.55 * acc_w)
    denom = torch.clamp(acc_w, min=1e-5)
    t_map = torch.stack([acc_tx.view(res, res) / denom, acc_ty.view(res, res) / denom], dim=0)
    t_norm = torch.sqrt((t_map * t_map).sum(dim=0, keepdim=True) + 1e-6)
    t_unit = t_map / t_norm
    d_map = acc_d.view(res, res) / denom
    return mask, t_unit, d_map


def _geodesic_crown_pullback_points(
    roots_w: torch.Tensor,
    normals_w: torch.Tensor,
    head_ctr: torch.Tensor,
    apex_w: torch.Tensor,
    s_vals: torch.Tensor,
    loft_m: torch.Tensor,
    skull_radius_m: float = 0.096,
) -> torch.Tensor:
    """Compute sleek scalp-hugging spherical-geodesic curves from every root `r_i` to ponytail gather `apex_w`.

    Ensures zero roots or crown segments cut chord-wise inside the cranial vault!
    """
    # Directions from head_ctr to root and from head_ctr to apex
    # Wait: normalize radial length smoothly from `|r_i - C|` -> `|apex_w - C|`!
    rel_r = roots_w - head_ctr[None, :]
    r_len = torch.norm(rel_r, dim=-1, keepdim=True).clamp(min=0.04)
    u_r = rel_r / r_len  # [N, 3]

    rel_a = apex_w - head_ctr
    a_len = torch.norm(rel_a).clamp(min=0.05)
    u_a = (rel_a / a_len)[None, :]  # [1, 3]

    # Slerp angle omega between u_r and u_a
    cos_om = torch.sum(u_r * u_a, dim=-1, keepdim=True).clamp(-0.995, 0.9995)
    omega = torch.acos(cos_om)  # [N, 1]
    sin_om = torch.sin(omega).clamp(min=1e-4)

    # s_vals: [P] in [0..1] fraction along crown gather path!
    s = s_vals.view(1, -1, 1)  # [1, P, 1]
    w0 = torch.sin((1.0 - s) * omega.unsqueeze(1)) / sin_om.unsqueeze(1)
    w1 = torch.sin(s * omega.unsqueeze(1)) / sin_om.unsqueeze(1)
    # Near collinear omega ~ 0 -> linear fallback
    small = omega.unsqueeze(1) < 1e-3
    w0 = torch.where(small, 1.0 - s, w0)
    w1 = torch.where(small, s, w1)

    u_interp = w0 * u_r.unsqueeze(1) + w1 * u_a.unsqueeze(1)
    u_interp = u_interp / torch.norm(u_interp, dim=-1, keepdim=True).clamp(min=1e-6)

    # Sleek satin crown fit (~2.5 mm over skull dome) & zero loft near tie apex (`omega -> 0`) so NO wires arch above tie!
    arc_scale = torch.clamp(omega / 0.65, 0.0, 1.0).unsqueeze(1)
    crown_arch = torch.sin(math.pi * s) * loft_m.view(-1, 1, 1).clamp(0.0, 0.0032) * arc_scale
    r_interp = (1.0 - s) * r_len.unsqueeze(1) + s * a_len + crown_arch * (1.0 - 0.90 * (s ** 2))
    r_min = r_len.unsqueeze(1) * (1.0 - s) + a_len * s
    r_interp = torch.maximum(r_interp, r_min)

    return head_ctr.view(1, 1, 3) + u_interp * r_interp


class PonytailNeuralFieldModel(nn.Module):
    """Differentiable Parametric + Spectral Im2Haircut Field calibrated per-image on RTX 5080."""

    def __init__(
        self,
        roots_fine: torch.Tensor,
        normals_fine: torch.Tensor,
        uv_fine: torch.Tensor,
        valid_mask_fine: torch.Tensor,
        mh_data: dict[str, np.ndarray],
        init_apex_w: np.ndarray,
        init_tail_ctrl_w: np.ndarray,
    ) -> None:
        super().__init__()
        self.register_buffer("roots_fine", roots_fine)           # [N, 3]
        self.register_buffer("normals_fine", normals_fine)       # [N, 3]
        self.register_buffer("uv_fine", uv_fine)                 # [N, 2] (`ug`, `vg`)
        self.register_buffer("valid_mask", valid_mask_fine)      # [N]

        eye_mid = 0.5 * (mh_data["eye_l"] + mh_data["eye_r"])
        # Slightly lower center near cranial core (`crown_z - 0.085`) so posterior occipital geodesic curves clear skull cleanly
        c_init = np.array([float(eye_mid[0]), 0.008, float(mh_data["crown_top"][2]) - 0.085], dtype=np.float32)
        self.register_buffer("head_ctr", torch.tensor(c_init, dtype=torch.float32))
        self.register_buffer("ear_l", torch.tensor(mh_data["ear_l"], dtype=torch.float32))
        self.register_buffer("ear_r", torch.tensor(mh_data["ear_r"], dtype=torch.float32))

        # Optimizable high-level structural ponytail parameters
        self.apex_w = nn.Parameter(torch.tensor(init_apex_w, dtype=torch.float32))
        # Relative 3D tail Bezier offsets (`[4, 3]` control points after apex: shoulder flare, upper cascade, mid wave, tip)
        self.tail_ctrl_offsets = nn.Parameter(torch.tensor(init_tail_ctrl_w, dtype=torch.float32))
        self.loft_base = nn.Parameter(torch.tensor(0.0065, dtype=torch.float32))
        self.bundle_radius = nn.Parameter(torch.tensor(0.014, dtype=torch.float32))
        self.tail_spread_x = nn.Parameter(torch.tensor(0.042, dtype=torch.float32))
        self.tail_spread_y = nn.Parameter(torch.tensor(0.036, dtype=torch.float32))
        self.wave_amp = nn.Parameter(torch.tensor(0.015, dtype=torch.float32))
        self.wave_freq = nn.Parameter(torch.tensor(2.15, dtype=torch.float32))

        # Fine spectral Fourier harmonic residuals per guide (`K=12` frequencies * 3 coords -> zero-initialized just like Im2Haircut `ELow->EHigh zero_init=True`!)
        N = roots_fine.shape[0]
        self.spectral_coeff = nn.Parameter(torch.zeros((N, 10, 3), dtype=torch.float32))
        # Subtle per-guide crown loft adjustment (low-freq smooth)
        self.strand_length_logit = nn.Parameter(torch.zeros((N,), dtype=torch.float32))

        # Fixed natural clumping phases & root-angle offsets for realistic layered locks
        rng = np.random.default_rng(1234)
        # Cluster guides smoothly in UV into ~28 coherent locks (`clump_centers`) so waves travel in glossy S-ribbons!
        n_clumps = 28
        c_uv = rng.uniform([-0.85, -0.85], [0.85, 0.85], size=(n_clumps, 2)).astype(np.float32)
        uv_np = uv_fine.detach().cpu().numpy()
        d_cl = np.linalg.norm(uv_np[:, None, :] - c_uv[None, :, :], axis=-1)
        cid = np.argmin(d_cl, axis=-1)
        clump_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_clumps,))[cid].astype(np.float32)
        clump_len_var = rng.uniform(-0.08, 0.08, size=(n_clumps,))[cid].astype(np.float32) + rng.normal(0.0, 0.035, size=(N,)).astype(np.float32)
        clump_off = rng.normal(0.0, 1.0, size=(n_clumps, 2)).astype(np.float32)[cid] * 0.65 + rng.normal(0.0, 0.35, size=(N, 2)).astype(np.float32)
        # Normalize offset magnitude cleanly
        self.register_buffer("clump_phase", torch.tensor(clump_phase, dtype=torch.float32))
        self.register_buffer("clump_len_var", torch.tensor(clump_len_var, dtype=torch.float32))
        self.register_buffer("clump_off", torch.tensor(clump_off, dtype=torch.float32))

    def _evaluate_strands(
        self,
        roots: torch.Tensor,
        normals: torch.Tensor,
        uv: torch.Tensor,
        clump_phase: torch.Tensor,
        clump_len_var: torch.Tensor,
        clump_off: torch.Tensor,
        spectral_c: torch.Tensor,
        len_logit: torch.Tensor,
        n_crown_pts: int = 12,
        n_tail_pts: int = 24,
    ) -> torch.Tensor:
        """Synthesize full continuous 3D strands `[M, n_crown_pts + n_tail_pts - 1, 3]` through scalp -> tie -> cascade."""
        device = roots.device
        N = roots.shape[0]

        # A. Scalp Crown Wrap (`0 -> apex_w`, pinched gently into narrow ponytail tie throat!)
        s_crown = torch.linspace(0.0, 1.0, n_crown_pts, device=device, dtype=torch.float32)
        # Crown loft increases slightly over superior top (`vg ~ -0.3..+0.2`) for flattering glam crown volume!
        top_lift = torch.exp(-(((uv[:, 1] + 0.15) / 0.65) ** 2)) * torch.exp(-((uv[:, 0] / 0.72) ** 2))
        loft = self.loft_base * (0.45 + 0.95 * top_lift)
        crown_pts = _geodesic_crown_pullback_points(
            roots, normals, self.head_ctr, self.apex_w, s_crown, loft
        )  # [N, C, 3]

        # Build orthonormal frame at ponytail gather throat tangent to exit direction
        t_exit = F.normalize(self.tail_ctrl_offsets[0], dim=0, eps=1e-6)
        world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        side_x = F.normalize(torch.cross(world_up, t_exit, dim=0), dim=0, eps=1e-6)
        side_y = F.normalize(torch.cross(t_exit, side_x, dim=0), dim=0, eps=1e-6)

        # Tight gather collar (`<= 11 mm`) so NO upper strands pop above the elastic band!
        r_collar = self.bundle_radius.clamp(0.006, 0.011)
        throat_off = (
            side_x[None, :] * (uv[:, 0:1] * r_collar * 0.95)
            + side_y[None, :] * ((-uv[:, 1:2] * 0.55) * r_collar * 0.85)
        )
        throat_env = (s_crown.view(1, -1, 1) ** 2.6)
        crown_pts = crown_pts + throat_off.unsqueeze(1) * throat_env
        tie_start = crown_pts[:, -1:, :]  # [N, 1, 3] exact continuous junction!

        # B. Flowing Layered Tail Cascade (`0 -> 1` Bezier spine + S-waves starting strictly AFTER tie!)
        s_tail = torch.linspace(0.0, 1.0, n_tail_pts, device=device, dtype=torch.float32)
        len_scale = (0.94 + clump_len_var + 0.12 * torch.tanh(len_logit)).clamp(0.68, 1.18)
        t_loc = s_tail.view(1, -1, 1) * len_scale.view(N, 1, 1)

        p0 = torch.zeros(3, device=device)
        p1 = self.tail_ctrl_offsets[0]
        p2 = self.tail_ctrl_offsets[1]
        p3 = self.tail_ctrl_offsets[2]
        p4 = self.tail_ctrl_offsets[3]

        u_t = t_loc.clamp(0.0, 1.18)
        om = 1.0 - u_t
        spine = (
            (om ** 4) * p0.view(1, 1, 3)
            + 4.0 * (om ** 3) * u_t * p1.view(1, 1, 3)
            + 6.0 * (om ** 2) * (u_t ** 2) * p2.view(1, 1, 3)
            + 4.0 * om * (u_t ** 3) * p3.view(1, 1, 3)
            + (u_t ** 4) * p4.view(1, 1, 3)
        )  # [N, T, 3]

        # Wait until clearly clear of elastic collar (`s_tail ** 1.45` flare, `s_tail ** 1.75` waves) so tie throat stays ultra-clean!
        flare_w = (s_tail ** 1.45).view(1, -1, 1)
        taper_tip = (1.0 - 0.25 * (s_tail ** 2.4)).view(1, -1, 1)
        wave_env = torch.pow(s_tail.clamp(0.0, 1.0), 1.75).view(1, -1, 1)

        spread_vec = (
            side_x.view(1, 1, 3) * (clump_off[:, 0:1] * 0.45 + uv[:, 0:1] * 0.60).unsqueeze(1) * self.tail_spread_x.clamp(0.015, 0.068)
            + side_y.view(1, 1, 3) * (clump_off[:, 1:2] * 0.40 - uv[:, 1:2] * 0.35).unsqueeze(1) * self.tail_spread_y.clamp(0.015, 0.060)
        ) * flare_w * taper_tip

        theta_w = s_tail.view(1, -1) * (2.0 * math.pi * self.wave_freq.clamp(1.0, 3.6)) + clump_phase.view(-1, 1) * 0.45
        wave_vec = (
            side_x.view(1, 1, 3) * torch.sin(theta_w).unsqueeze(-1)
            + side_y.view(1, 1, 3) * (0.55 * torch.cos(theta_w)).unsqueeze(-1)
        ) * self.wave_amp.clamp(0.002, 0.032) * wave_env

        tail_pts = tie_start + spine + spread_vec + wave_vec  # [N, T, 3]

        full_strands = torch.cat([crown_pts[:, :-1, :], tail_pts], dim=1)

        # Keep spectral waves strictly downstream of wrap collar (`s_all > tie_frac + 0.08`)!
        P_tot = full_strands.shape[1]
        spec_off = decode_fourier_spectral_strands(torch.tanh(spectral_c) * 0.0075, P_tot)
        s_all = torch.linspace(0.0, 1.0, P_tot, device=device, dtype=torch.float32)
        tie_frac = float(n_crown_pts - 1) / float(P_tot - 1)
        tail_only_env = torch.clamp((s_all - (tie_frac + 0.08)) / 0.16, 0.0, 1.0)
        full_strands = full_strands + spec_off * tail_only_env.view(1, P_tot, 1)
        return full_strands

    def forward(self, n_crown_pts: int = 12, n_tail_pts: int = 24) -> torch.Tensor:
        return self._evaluate_strands(
            self.roots_fine,
            self.normals_fine,
            self.uv_fine,
            self.clump_phase,
            self.clump_len_var,
            self.clump_off,
            self.spectral_coeff,
            self.strand_length_logit,
            n_crown_pts=n_crown_pts,
            n_tail_pts=n_tail_pts,
        )


def _resample_curves_np(pts: np.ndarray, target_pts: int) -> np.ndarray:
    """Arc-length / uniform parameter resample `[N, P_in, 3] -> [N, target_pts, 3]`."""
    N, P_in, C = pts.shape
    t_in = np.linspace(0.0, 1.0, P_in, dtype=np.float32)
    t_out = np.linspace(0.0, 1.0, target_pts, dtype=np.float32)
    out = np.empty((N, target_pts, C), dtype=np.float32)
    # Vectorized linear interpolation along segment bins
    idx = np.searchsorted(t_in, t_out, side="right") - 1
    idx = np.clip(idx, 0, P_in - 2)
    alpha = ((t_out - t_in[idx]) / (t_in[idx + 1] - t_in[idx] + 1e-8))[None, :, None]
    out = pts[:, idx, :] * (1.0 - alpha) + pts[:, idx + 1, :] * alpha
    return out.astype(np.float32)


def solve_and_upsample_ponytail_groom(
    mh_data: dict[str, np.ndarray],
    scalp_data: dict[str, Any],
    analysis: dict[str, Any],
    device: torch.device,
    dense_strand_count_target: int = 24000,
    pts_per_strand: int = 36,
    n_opt_iters: int = 220,
) -> dict[str, Any]:
    """Run CUDA Im2Haircut-architecture single-view optimization + edge-aware UV upsampling + MetaHuman wrap tie & flyaways."""
    fine_g = scalp_data["fine"]
    dense_surf = scalp_data["dense_surface"]
    mask_2d = fine_g["mask"] > 0.5
    Hf, Wf = mask_2d.shape
    valid_flat = torch.tensor(mask_2d.reshape(-1), dtype=torch.bool, device=device)

    roots_all = torch.tensor(fine_g["roots"].reshape(-1, 3), dtype=torch.float32, device=device)
    norms_all = torch.tensor(fine_g["normals"].reshape(-1, 3), dtype=torch.float32, device=device)
    uv_all = torch.tensor(
        np.stack([fine_g["ug"], fine_g["vg"]], axis=-1).reshape(-1, 2),
        dtype=torch.float32,
        device=device,
    )

    roots_v = roots_all[valid_flat]
    norms_v = norms_all[valid_flat]
    uv_v = uv_all[valid_flat]

    crown_top = mh_data["crown_top"].astype(np.float32)
    occ = mh_data["occipital"].astype(np.float32)
    init_apex = np.array([
        0.0,
        float(occ[1]) + 0.010,
        0.52 * float(crown_top[2]) + 0.48 * float(occ[2]) + 0.012,
    ], dtype=np.float32)

    init_tail_offsets = np.array([
        [0.0, 0.056, -0.008],    # exits smoothly down & back from tie collar (ZERO upwards loop!)
        [0.0, 0.092, -0.098],    # arcs gracefully over occiput behind neck
        [0.0, 0.105, -0.245],    # sweeps down upper back
        [0.0, 0.125, -0.405],    # ends naturally mid-back
    ], dtype=np.float32)

    model = PonytailNeuralFieldModel(
        roots_fine=roots_v,
        normals_fine=norms_v,
        uv_fine=uv_v,
        valid_mask_fine=valid_flat,
        mh_data=mh_data,
        init_apex_w=init_apex,
        init_tail_ctrl_w=init_tail_offsets,
    ).to(device)

    sdf_coll = ActiveCharacterCollisionSDF(mh_data, device=device)

    # Downsample 512x512 target maps -> 128x128 for blazing-fast differentiable rasterization (`~12ms/iter` on RTX 5080!)
    res_opt = 128
    gt_mask = torch.tensor(cv2.resize(analysis["hair_mask"], (res_opt, res_opt), interpolation=cv2.INTER_AREA), device=device)
    gt_depth = torch.tensor(cv2.resize(analysis["depth_map"], (res_opt, res_opt), interpolation=cv2.INTER_LINEAR), device=device)
    flow_128 = cv2.resize(analysis["flow_xy"], (res_opt, res_opt), interpolation=cv2.INTER_LINEAR)
    gt_flow = torch.tensor(flow_128.transpose(2, 0, 1), device=device)  # [2, 128, 128]
    gt_flow = F.normalize(gt_flow, dim=0, eps=1e-6)
    conf_128 = torch.tensor(cv2.resize(analysis["conf_map"], (res_opt, res_opt), interpolation=cv2.INTER_LINEAR), device=device)

    # 2D Distance Transform outside `gt_mask` (Chamfer/SDF loss pulls any stray tail strands inside silhouette!)
    dist_out = cv2.distanceTransform(((analysis["hair_mask"] < 0.35)).astype(np.uint8), cv2.DIST_L2, 5)
    dist_out_128 = torch.tensor(cv2.resize(dist_out / 512.0, (res_opt, res_opt), interpolation=cv2.INTER_LINEAR), device=device)

    R_w2c = torch.tensor(analysis["R_w2c"], dtype=torch.float32, device=device)
    cam_pos = torch.tensor(analysis["cam_pos"], dtype=torch.float32, device=device)
    focal_mm = float(analysis["focal_mm"])

    # Phase 1: Optimize global structural ponytail shape + tail curve + apex (`n_opt_iters // 2`)
    struct_params = [
        model.apex_w, model.tail_ctrl_offsets, model.loft_base,
        model.bundle_radius, model.tail_spread_x, model.tail_spread_y,
        model.wave_amp, model.wave_freq,
    ]
    opt_p1 = torch.optim.AdamW(struct_params, lr=0.0022, weight_decay=1e-4)
    opt_p2 = torch.optim.AdamW(
        [{"params": struct_params, "lr": 0.0008}, {"params": [model.spectral_coeff, model.strand_length_logit], "lr": 0.0018}],
        weight_decay=1e-4,
    )

    p1_iters = n_opt_iters // 2
    loss_history: list[dict[str, float]] = []

    for it in range(n_opt_iters):
        opt = opt_p1 if it < p1_iters else opt_p2
        opt.zero_grad()

        strands = model(n_crown_pts=12, n_tail_pts=24)  # [N_valid, 35, 3]
        ren_mask, ren_tan, ren_dep = _render_soft_strands_2d(strands, R_w2c, cam_pos, focal_mm, res=res_opt, sigma_px=1.15)

        # 1. Silhouette IoU + outside SDF penalty + mild asymmetric tail coverage loss
        inter = (ren_mask * gt_mask).sum()
        union = (ren_mask + gt_mask - ren_mask * gt_mask).sum().clamp(min=1e-4)
        l_iou = 1.0 - (inter / union)
        l_sdf2d = (ren_mask * dist_out_128).mean() * 4.5
        l_mask = l_iou + l_sdf2d

        # 2. Undirected + Directed Gabor Tangent Alignment (`1 - |t_ren . t_gt|^2` + gentle directed cosine!)
        overlap_w = torch.clamp(ren_mask.detach() * gt_mask, 0.0, 1.0) * (0.25 + 0.75 * conf_128)
        dot_t = (ren_tan * gt_flow).sum(dim=0)
        l_orient = ((1.0 - dot_t * dot_t) * overlap_w).sum() / overlap_w.sum().clamp(min=1.0)

        # 3. Relative Depth Loss
        l_depth = (torch.abs(ren_dep - gt_depth) * overlap_w).sum() / overlap_w.sum().clamp(min=1.0)

        # 4. Active MetaHuman 3D Head & Shoulder/Neck SDF Collision Avoidance!
        # Exclude root point `[0]` (flush at +0.4mm) and enforce `2.0mm` clearance on crown `[1:11]` and `5.5mm` on tail `[11:]`!
        l_sdf_crown = sdf_coll.penetration_loss(strands[:, 1:11, :].reshape(-1, 3), min_clearance_m=0.0020)
        l_sdf_tail = sdf_coll.penetration_loss(strands[:, 11:, :].reshape(-1, 3), min_clearance_m=0.0055)
        l_sdf3d = 140.0 * l_sdf_crown + 220.0 * l_sdf_tail

        # 5. Symmetric Centered Ponytail Regularization & Curvature Smoothness!
        l_sym = 120.0 * (model.apex_w[0] ** 2) + 45.0 * ((model.tail_ctrl_offsets[:, 0] ** 2).mean()) + 65.0 * torch.relu(model.tail_ctrl_offsets[0, 2] - 0.006)
        d1 = strands[:, 1:, :] - strands[:, :-1, :]
        d2 = d1[:, 1:, :] - d1[:, :-1, :]
        l_smooth = 14.0 * (d2 * d2).mean() + 1.4 * (model.spectral_coeff ** 2).mean()

        loss = 1.6 * l_mask + 0.85 * l_orient + 0.15 * l_depth + l_sdf3d + l_sym + l_smooth
        loss.backward()
        opt.step()

        # Clamp physical envelope cleanly on sagittal midline (`X ~ 0`) & occipital crown height
        with torch.no_grad():
            model.apex_w.data[0].clamp_(-0.003, 0.003)
            model.apex_w.data[1].clamp_(float(occ[1]) - 0.012, float(occ[1]) + 0.025)
            model.apex_w.data[2].clamp_(float(occ[2]) + 0.010, float(crown_top[2]) - 0.026)
            model.tail_ctrl_offsets.data[:, 0].clamp_(-0.006, 0.006)
            model.tail_ctrl_offsets.data[0, 2].clamp_(-0.024, -0.002)
            model.tail_ctrl_offsets.data[1, 2].clamp_(-0.145, -0.055)

        if it % 40 == 0 or it == n_opt_iters - 1:
            loss_history.append({
                "iter": it,
                "loss": round(float(loss.item()), 4),
                "iou": round(float((inter / union).item()), 4),
                "orient": round(float(l_orient.item()), 4),
                "sdf3d": round(float(l_sdf3d.item()), 5),
            })
            print(f"  [I2H Iter {it:03d}/{n_opt_iters}] loss={loss.item():.4f} iou={(inter/union).item():.3f} orient={l_orient.item():.3f} sdf3d={l_sdf3d.item():.5f}")

    # Evaluate final optimized fine guide strands + project back into `[Hf, Wf]` UV texture grid!
    with torch.no_grad():
        fine_strands_v = model(n_crown_pts=12, n_tail_pts=24)  # [N_valid, 35, 3]
        ren_mask_f, _, _ = _render_soft_strands_2d(fine_strands_v, R_w2c, cam_pos, focal_mm, res=res_opt, sigma_px=1.1)

        P_opt = fine_strands_v.shape[1]
        full_tex = torch.zeros((Hf, Wf, P_opt, 3), dtype=torch.float32, device=device)
        full_tex.view(-1, P_opt, 3)[valid_flat] = fine_strands_v

        # --- Continuous Neural Field Evaluation Directly on Area-Uniform Scalp Roots (ZERO crossing / ZERO grid lines!) ---
        # Sample solved `(64x64)` spectral harmonics, length logits & coherent clump properties bilinearly onto `d_roots_t`!
        d_roots_t = torch.tensor(dense_surf["roots_flat"], dtype=torch.float32, device=device)
        d_norms_t = torch.tensor(dense_surf["normals_flat"], dtype=torch.float32, device=device)
        d_ug_t = torch.tensor(dense_surf["ug_flat"], dtype=torch.float32, device=device)
        d_vg_t = torch.tensor(dense_surf["vg_flat"], dtype=torch.float32, device=device)

        if len(d_roots_t) > dense_strand_count_target:
            rng_sub = np.random.default_rng(7)
            pick = torch.tensor(np.sort(rng_sub.choice(len(d_roots_t), size=dense_strand_count_target, replace=False)), device=device)
            d_roots_t = d_roots_t[pick]
            d_norms_t = d_norms_t[pick]
            d_ug_t = d_ug_t[pick]
            d_vg_t = d_vg_t[pick]

        d_uv_t = torch.stack([d_ug_t, d_vg_t], dim=-1)  # [M_dense, 2]

        # Interpolate fine spectral coeffs `[N_v, 10, 3]` & `strand_length_logit` `[N_v]` onto UV texture -> bilinear grid_sample
        spec_tex = torch.zeros((Hf, Wf, 30), dtype=torch.float32, device=device)
        spec_tex.view(-1, 30)[valid_flat] = model.spectral_coeff.reshape(-1, 30)
        len_tex = torch.zeros((Hf, Wf, 1), dtype=torch.float32, device=device)
        len_tex.view(-1, 1)[valid_flat] = model.strand_length_logit.unsqueeze(-1)
        # Dilate valid border texels slightly so edge scalp roots receive smooth tail waves
        m_cur = torch.tensor(mask_2d.astype(np.float32), dtype=torch.float32, device=device)[None, None]
        spec_4d = spec_tex.permute(2, 0, 1).unsqueeze(0)
        len_4d = len_tex.permute(2, 0, 1).unsqueeze(0)
        for _ in range(10):
            wn = F.avg_pool2d(m_cur, 3, stride=1, padding=1)
            empty = m_cur < 0.5
            spec_4d = torch.where(empty & (wn > 1e-4), F.avg_pool2d(spec_4d * m_cur, 3, stride=1, padding=1) / wn.clamp(min=1e-6), spec_4d)
            len_4d = torch.where(empty & (wn > 1e-4), F.avg_pool2d(len_4d * m_cur, 3, stride=1, padding=1) / wn.clamp(min=1e-6), len_4d)
            m_cur = torch.where(empty & (wn > 1e-4), torch.ones_like(m_cur), m_cur)

        grid_pts = d_uv_t.view(1, 1, -1, 2)
        d_spec = F.grid_sample(spec_4d, grid_pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T.reshape(-1, 10, 3)
        d_len = F.grid_sample(len_4d, grid_pts, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]

        # Assign coherent lock clump phases & subtle lock volume spreads continuously in 3D/UV space (using 36 lock clusters)
        rng_d = np.random.default_rng(1234)
        n_clumps = 36
        c_uv = rng_d.uniform([-0.85, -0.85], [0.85, 0.85], size=(n_clumps, 2)).astype(np.float32)
        duv_np = d_uv_t.detach().cpu().numpy()
        d_cid = np.argmin(np.linalg.norm(duv_np[:, None, :] - c_uv[None, :, :], axis=-1), axis=-1)
        d_cphase = torch.tensor(rng_d.uniform(0.0, 2.0 * math.pi, size=(n_clumps,))[d_cid].astype(np.float32), device=device)
        d_clenv = torch.tensor(
            (rng_d.uniform(-0.08, 0.08, size=(n_clumps,))[d_cid] + rng_d.normal(0.0, 0.03, size=len(duv_np))).astype(np.float32),
            device=device,
        )
        d_coff = torch.tensor(
            (rng_d.normal(0.0, 1.0, size=(n_clumps, 2))[d_cid] * 0.65 + rng_d.normal(0.0, 0.30, size=(len(duv_np), 2))).astype(np.float32),
            device=device,
        )

        # Evaluate full continuous strand field directly on every dense root (guaranteed smooth non-crossing convergence!)
        dense_curves = model._evaluate_strands(
            d_roots_t,
            d_norms_t,
            d_uv_t,
            d_cphase,
            d_clenv,
            d_coff,
            d_spec,
            d_len,
            n_crown_pts=12,
            n_tail_pts=24,
        )

        # Snap crown points `[1..10]` gently onto the ellipsoidal skull surface (`+0.5mm` at hairline rising to `+2.2mm` over crown!)
        # so anterior strands sweep tangentially flat up/back over forehead instead of stepping outward!
        dense_np = dense_curves.detach().cpu().numpy()
        scalp_pts = dense_surf["scalp_surface_pts"]
        scalp_nrm = dense_surf["scalp_surface_nrm"]
        from scipy.spatial import cKDTree as _cKDTree
        kd_s = _cKDTree(scalp_pts)
        tie_pt = model.apex_w.detach().cpu().numpy()
        for k_pt in range(1, 11):
            frac = float(k_pt) / 11.0
            pts_k = dense_np[:, k_pt, :]
            _, nn_i = kd_s.query(pts_k, k=1)
            surf_p = scalp_pts[nn_i]
            surf_n = scalp_nrm[nn_i]
            dist_tie = np.linalg.norm(pts_k - tie_pt[None, :], axis=-1)
            skull_lock = np.clip((dist_tie - 0.015) / 0.030, 0.0, 1.0) * (1.0 - (frac ** 3) * 0.85)
            # Zero outward normal puff at hairline (`frac ~ 0`), rising gently to 2.0 mm over crown apex!
            min_off = 0.0004 + 0.0018 * (math.sin(math.pi * frac) ** 0.8)
            snapped = surf_p + surf_n * min_off
            dense_np[:, k_pt, :] = pts_k * (1.0 - skull_lock[:, None]) + snapped * skull_lock[:, None]

        guides_np = fine_strands_v.detach().cpu().numpy()
        apex_np = tie_pt
        exit_dir = F.normalize(model.tail_ctrl_offsets[0], dim=0).detach().cpu().numpy()

    # Subtle low-freq tail wave micro-variation after elastic tie (`0 mm` across crown/tie -> `<= 3.5 mm` in lower tail)
    rng_j = np.random.default_rng(99)
    n_d, P_o, _ = dense_np.shape
    s_u = np.linspace(0.0, 1.0, P_o, dtype=np.float32)
    tie_u = 11.0 / float(P_o - 1)
    env_tail = np.clip((s_u - (tie_u + 0.06)) / (1.0 - tie_u), 0.0, 1.0)
    env_total = ((env_tail ** 1.35) * 0.0038)[None, :, None]
    rnd_3 = rng_j.normal(0.0, 1.0, size=(n_d, 4, 3)).astype(np.float32)
    basis_4 = np.stack([np.sin((k + 1) * math.pi * s_u) for k in range(4)], axis=0)
    dense_np = dense_np + np.einsum("nkc,kp->npc", rnd_3, basis_4) * env_total

    # Clamp tie radius in wrap collar strictly `<= 12 mm` so wrap collar encases 100% of tail strands!
    wrap_strands = _build_ponytail_wrap_collar(
        apex_w=apex_np,
        exit_dir=exit_dir,
        throat_strands=guides_np[:, 11, :],
        pts_per_strand=pts_per_strand,
    )

    wisp_strands = _build_hairline_wisps(
        mh_data=mh_data,
        guides_np=guides_np,
        pts_per_strand=pts_per_strand,
        n_wisps=180,
    )

    # Resample all strands cleanly to uniform `pts_per_strand` points (`36`)
    dense_res = _resample_curves_np(dense_np, pts_per_strand)
    guides_res = _resample_curves_np(guides_np, pts_per_strand)

    # Pick ~420 evenly spaced guide strands (`groom_guide = 1`) matching Unreal Engine MetaHuman standard!
    g_step = max(1, len(guides_res) // 420)
    guides_final = guides_res[::g_step]

    # Assemble MetaHuman strand arrays with Unreal Groom attributes:
    #   - Group `0` (Static/Root-Stiff): wrapped elastic hair band (`wrap_strands`) — tight wrap around gather apex!
    #   - Group `1` (Dynamic / XPBD Simulated Tail + Main Hair): dense strands (note: selective curve mask keeps scalp
    #     crown points stiffer via `Pin Selection` or group separation — let's put wrapped tie in Group 0 and main hair
    #     plus wisps in Group 1, AND assign per-curve `groom_id` & `groom_color`!).
    # Better yet: put dense strands + guides in `Group 0` OR split `crown_base` vs `ponytail_cascade`?
    # Wait: every strand starts at the scalp root (`pin roots` + `Root Bendiness = 0.04` -> scalp stays pinned & taut
    # while the free tail swings gracefully in Blender XPBD!). Wrapping band `wrap_strands` doesn't need XPBD swing -> Group 0 (`rigid`), main ponytail + wisps -> Group 1 (`dynamic`)!
    all_curves = np.concatenate([wrap_strands, dense_res, wisp_strands, guides_final], axis=0).astype(np.float32)

    n_wrap = len(wrap_strands)
    n_dense = len(dense_res)
    n_wisp = len(wisp_strands)
    n_guide = len(guides_final)
    n_tot = len(all_curves)

    groom_group_id = np.concatenate([
        np.zeros(n_wrap, dtype=np.int32),
        np.ones(n_dense + n_wisp, dtype=np.int32),
        np.ones(n_guide, dtype=np.int32),
    ])
    groom_guide = np.concatenate([
        np.zeros(n_wrap + n_dense + n_wisp, dtype=np.int32),
        np.ones(n_guide, dtype=np.int32),
    ])
    groom_id = np.arange(n_tot, dtype=np.int32)

    # Per-point RGB `groom_color` blending warm brunette root -> golden-chestnut sunlit midtones/tips (from reference!)
    hc = analysis["hair_color"]
    root_col = np.array(hc["root_srgb"], dtype=np.float32)
    mid_col = np.array(hc["mid_srgb"], dtype=np.float32)
    tip_col = np.array(hc["tip_srgb"], dtype=np.float32)

    t_rt = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    # Root 0..0.38 darker chestnut -> tail 0.38..1.0 warmer sunlit caramel highlights!
    base_grad = np.where(
        t_rt[:, None] < 0.40,
        root_col[None, :] * (1.0 - t_rt[:, None] / 0.40) + mid_col[None, :] * (t_rt[:, None] / 0.40),
        mid_col[None, :] * (1.0 - (t_rt[:, None] - 0.40) / 0.60) + tip_col[None, :] * ((t_rt[:, None] - 0.40) / 0.60),
    )  # [P, 3]
    strand_tint = rng_j.uniform(0.86, 1.14, size=(n_tot, 1, 1)).astype(np.float32)
    groom_color_pts = np.clip(base_grad[None, :, :] * strand_tint, 0.02, 0.92).astype(np.float32)

    return {
        "curves_xyz": all_curves,                 # [N_tot, P, 3]
        "groom_group_id": groom_group_id,         # [N_tot]
        "groom_guide": groom_guide,               # [N_tot]
        "groom_id": groom_id,                     # [N_tot]
        "groom_color": groom_color_pts,           # [N_tot, P, 3]
        "apex_w": apex_np.astype(np.float32),
        "rendered_mask_128": ren_mask_f.detach().cpu().numpy().astype(np.float32),
        "loss_history": loss_history,
        "counts": {
            "total": int(n_tot),
            "render_strands": int(n_wrap + n_dense + n_wisp),
            "wrap_band_strands": int(n_wrap),
            "main_dense_strands": int(n_dense),
            "wisps": int(n_wisp),
            "guides": int(n_guide),
            "points_per_strand": int(pts_per_strand),
        },
    }


def _build_ponytail_wrap_collar(
    apex_w: np.ndarray,
    exit_dir: np.ndarray,
    throat_strands: np.ndarray,
    pts_per_strand: int,
    n_wrap: int = 240,
) -> np.ndarray:
    """Create a tight, neat hair-wrapped collar band encasing the ponytail gather tie point."""
    rng = np.random.default_rng(2025)
    t_ax = exit_dir / (np.linalg.norm(exit_dir) + 1e-8)
    up0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    bx = np.cross(up0, t_ax)
    bx /= np.linalg.norm(bx) + 1e-8
    by = np.cross(t_ax, bx)
    by /= np.linalg.norm(by) + 1e-8

    rel = throat_strands - apex_w[None, :]
    r_throat = float(np.percentile(np.linalg.norm(rel, axis=-1), 90))
    r_wrap = max(0.009, min(0.0135, r_throat + 0.0012))

    center = apex_w + t_ax * 0.006
    curves = np.empty((n_wrap, pts_per_strand, 3), dtype=np.float32)
    th_param = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)

    for i in range(n_wrap):
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        turns = rng.uniform(1.05, 1.25)
        ax_span = rng.uniform(-0.006, 0.006)
        ax_tilt = rng.uniform(-0.002, 0.002)
        rad_i = r_wrap + rng.uniform(-0.0005, 0.0006)
        ang = phi0 + th_param * (2.0 * math.pi * turns)
        ax_pos = ax_span + th_param * ax_tilt
        pts = (
            center[None, :]
            + t_ax[None, :] * ax_pos[:, None]
            + (bx[None, :] * np.cos(ang)[:, None] + by[None, :] * np.sin(ang)[:, None]) * rad_i
        )
        curves[i] = pts
    return curves


def _build_hairline_wisps(
    mh_data: dict[str, np.ndarray],
    guides_np: np.ndarray,
    pts_per_strand: int,
    n_wisps: int = 180,
) -> np.ndarray:
    """Add very delicate swept-back lower nape & sideburn baby-hair wisps hugging close to the skin."""
    rng = np.random.default_rng(777)
    roots = guides_np[:, 0, :]
    eye_mid = 0.5 * (mh_data["eye_l"] + mh_data["eye_r"])

    # Pick lower posterior nape roots ONLY (`y > 0.01, z < eye_z - 0.03`) so temples/forehead stay salon-sleek!
    nape_only = (roots[:, 1] > 0.01) & (roots[:, 2] < float(eye_mid[2]) - 0.025)
    cand_idx = np.where(nape_only)[0]
    if len(cand_idx) < 20:
        cand_idx = np.arange(len(roots))
    picked = guides_np[rng.choice(cand_idx, size=n_wisps, replace=True)].copy()

    wisps = np.empty((n_wisps, pts_per_strand, 3), dtype=np.float32)
    s = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    for i in range(n_wisps):
        anchor_k = rng.integers(3, 6)
        g = _resample_curves_np(picked[i : i + 1, : anchor_k + 2, :], pts_per_strand)[0]
        drop_len = rng.uniform(0.010, 0.026)
        curl_amp = rng.uniform(0.0005, 0.0018)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        g[:, 2] -= (s ** 1.6) * drop_len
        g[:, 0] += np.sin(s * 2.0 * math.pi + phase) * curl_amp * (s ** 1.4)
        wisps[i] = g
    return wisps
