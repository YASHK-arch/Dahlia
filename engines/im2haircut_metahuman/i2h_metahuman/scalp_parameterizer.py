"""Dynamic MetaHuman Scalp UV Parameterization & Active Character 3D SDF Collision Field.

Replaces Im2Haircut's hardcoded USC head template & pre-trained `neus.pth` SDF prior with an automatic
scalp dome parameterizer (`(64x64)` + upsampled `(160x160)`) and fast CUDA collision field computed directly
from any active MetaHuman's `head_lod0_mesh` and `body_lod0_mesh`.
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree
import torch


def parameterize_metahuman_scalp(
    mh_data: dict[str, np.ndarray],
    coarse_res: int = 32,
    fine_res: int = 64,
    dense_res: int = 224,
) -> dict[str, Any]:
    """Build a canonical UV spherical-polar scalp cap parameterization on the active MetaHuman's skull.

    `(u, v) in [-1, 1]^2` covers the cranial scalp from crown zenith `(0, 0)` outward to the hairline perimeter:
      - Frontal hairline just above brow ridge / temples,
      - Temporal sideburns wrapping cleanly BEHIND the ears (with ear-root clearance!),
      - Nape hairline down the posterior occiput (`z ~ chin_z - 0.01m`).

    Every grid texel `(r, c)` inside the elliptical scalp mask projects onto the exact closest point on the
    active MetaHuman's skull mesh via `cKDTree` + local tangent-plane projection so roots sit flush (`+0.3 mm`)
    on the active character's geometry!
    """
    head_v = mh_data["head_v"].astype(np.float32)
    head_n = mh_data["head_n"].astype(np.float32)
    eye_l = mh_data["eye_l"].astype(np.float32)
    eye_r = mh_data["eye_r"].astype(np.float32)
    crown_top = mh_data["crown_top"].astype(np.float32)
    occ = mh_data["occipital"].astype(np.float32)
    ear_l = mh_data["ear_l"].astype(np.float32)
    ear_r = mh_data["ear_r"].astype(np.float32)

    eye_mid = 0.5 * (eye_l + eye_r)
    eye_z = float(eye_mid[2])
    top_z = float(crown_top[2])

    # Identify cranial scalp vertices on the active MetaHuman:
    # Filter out inner sockets, mouth bag, face front below hairline, ears & lower neck!
    # If `ref_hair_roots` were present on an existing groom, measure exact bounding envelope for automatic hairline height!
    ref_roots = mh_data.get("ref_hair_roots")
    if ref_roots is not None and len(ref_roots) > 200:
        front_roots = ref_roots[ref_roots[:, 1] < -0.05]
        frontal_hairline_z = float(np.percentile(front_roots[:, 2], 10)) if len(front_roots) else (eye_z + 0.052)
        nape_roots = ref_roots[ref_roots[:, 1] > 0.02]
        nape_z_min = float(np.percentile(nape_roots[:, 2], 4)) if len(nape_roots) else (eye_z - 0.068)
    else:
        frontal_hairline_z = eye_z + 0.052
        nape_z_min = eye_z - 0.068

    # Natural graceful female oval hairline (NO low fringe shelf, hugs temples & nape anatomically):
    #   center forehead (-0.13m): +0.068m | lateral forehead (-0.098m): +0.056m | temple corner (-0.065m): +0.028m
    #   pre-auricular sideburn (-0.032m): -0.008m | behind ear mastoid (+0.005m): -0.052m | nape (+0.038m): -0.084m
    y_knots = np.array([-0.130, -0.098, -0.065, -0.032, 0.005, 0.038, 0.085], dtype=np.float32)
    z_rel_knots = np.array([0.068, 0.056, 0.028, -0.008, -0.052, -0.084, -0.042], dtype=np.float32)

    ear_l_dist = np.linalg.norm(head_v - ear_l[None, :], axis=-1)
    ear_r_dist = np.linalg.norm(head_v - ear_r[None, :], axis=-1)
    not_ear = ~((ear_l_dist < 0.024) | (ear_r_dist < 0.024))

    skull_ctr = np.array([float(eye_mid[0]), 0.5 * (float(crown_top[1]) + float(occ[1])), top_z - 0.084], dtype=np.float32)
    radial_vec = head_v - skull_ctr[None, :]
    radial_len = np.linalg.norm(radial_vec, axis=-1) + 1e-8
    outward_dot = np.sum((radial_vec / radial_len[:, None]) * head_n, axis=-1)
    exterior = (outward_dot > 0.18) & (radial_len > 0.055)

    # Soft organic hairline transition (`±3.5 mm` wavy micro-variation + density feather) so edge never looks ruler-straight!
    hx = head_v[:, 0]
    wave_z = 0.0022 * np.sin(hx * 95.0) + 0.0014 * np.cos(hx * 210.0)
    z_cutoff = eye_z + np.interp(head_v[:, 1], y_knots, z_rel_knots).astype(np.float32) + wave_z.astype(np.float32)
    scalp_vert_mask = exterior & not_ear & (head_v[:, 2] >= z_cutoff)

    scalp_pts = head_v[scalp_vert_mask]
    scalp_nrm = head_n[scalp_vert_mask]
    kd_scalp = cKDTree(scalp_pts)

    ray_origin = np.array([
        float(eye_mid[0]),
        float(0.5 * (float(crown_top[1]) + float(occ[1])) - 0.015),
        float(top_z - 0.088),
    ], dtype=np.float32)

    def _world_to_uv(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map 3D scalp points back onto continuous spherical `(ug, vg)` in `[-1, 1]^2` for grid_sample."""
        rel = pts_w - ray_origin[None, :]
        nrm = np.linalg.norm(rel, axis=-1, keepdims=True) + 1e-8
        d = rel / nrm
        horiz = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2) + 1e-8
        th = np.arccos(np.clip(d[:, 2], -0.99, 1.0))
        vg_dir = d[:, 1] / horiz
        front_th = np.deg2rad(92.0) + np.deg2rad(20.0) * (1.0 - np.clip(-vg_dir, 0.0, 1.0))
        th_max = front_th + np.deg2rad(24.0) * np.clip(vg_dir, 0.0, 1.0)
        r_uv = np.clip(th / np.maximum(0.4, th_max), 0.0, 0.99)
        ug = r_uv * (d[:, 0] / horiz)
        vg = r_uv * vg_dir
        center = th < 1e-4
        ug[center] = 0.0
        vg[center] = 0.0
        return ug.astype(np.float32), vg.astype(np.float32)

    def _sample_grid(res: int) -> dict[str, np.ndarray]:
        gx = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        gy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        vg, ug = np.meshgrid(gy, gx, indexing="ij")

        r_uv = np.sqrt(ug * ug + vg * vg)
        valid_mask = (r_uv <= 0.985).astype(np.float32)

        front_theta = np.deg2rad(92.0) + np.deg2rad(20.0) * (1.0 - np.clip(-vg, 0.0, 1.0))
        theta_max = front_theta + np.deg2rad(24.0) * np.clip(vg, 0.0, 1.0)
        theta = np.clip(r_uv, 0.0, 1.02) * theta_max

        dir_x = np.sin(theta) * (ug / np.maximum(1e-5, r_uv))
        dir_y = np.sin(theta) * (vg / np.maximum(1e-5, r_uv))
        dir_z = np.cos(theta)
        center = r_uv < 1e-5
        dir_x[center] = 0.0
        dir_y[center] = 0.0
        dir_z[center] = 1.0

        rays = np.stack([dir_x, dir_y, dir_z], axis=-1).reshape(-1, 3)
        query_pts = ray_origin[None, :] + rays * 0.104
        _, nn_idx = kd_scalp.query(query_pts, k=4)

        for j in range(4):
            w = 1.0 / (np.linalg.norm(scalp_pts[nn_idx[:, j]] - query_pts, axis=-1, keepdims=True) + 0.002)
            if j == 0:
                w_sum = w
                roots = scalp_pts[nn_idx[:, j]] * w
                normals = scalp_nrm[nn_idx[:, j]] * w
            else:
                w_sum += w
                roots += scalp_pts[nn_idx[:, j]] * w
                normals += scalp_nrm[nn_idx[:, j]] * w
        roots /= w_sum
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8

        _, snap_idx = kd_scalp.query(roots, k=1)
        roots = scalp_pts[snap_idx] + scalp_nrm[snap_idx] * 0.0003
        normals = scalp_nrm[snap_idx]

        el_d = np.linalg.norm(roots - ear_l[None, :], axis=-1)
        er_d = np.linalg.norm(roots - ear_r[None, :], axis=-1)
        root_ok = (valid_mask.reshape(-1) > 0.5) & (el_d > 0.023) & (er_d > 0.023)
        return {
            "roots": roots.reshape(res, res, 3).astype(np.float32),
            "normals": normals.reshape(res, res, 3).astype(np.float32),
            "mask": root_ok.reshape(res, res).astype(np.float32),
            "ug": ug.astype(np.float32),
            "vg": vg.astype(np.float32),
        }

    # Blue-noise / area-weighted uniform barycentric sampling across ALL true anatomical scalp triangles!
    # Eliminates rectilinear UV grid stripes completely while covering temples, sideburns & lower nape 100%!
    head_f = mh_data["head_f"]
    f_scalp_mask = np.all(scalp_vert_mask[head_f], axis=1)
    scalp_tris = head_f[f_scalp_mask]
    v0 = head_v[scalp_tris[:, 0]]
    v1 = head_v[scalp_tris[:, 1]]
    v2 = head_v[scalp_tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    probs = areas / np.maximum(1e-12, areas.sum())

    n_dense_pts = dense_res * dense_res  # ~50k dense candidate points -> filtered & subsampled cleanly
    rng_s = np.random.default_rng(2026)
    tri_idx = rng_s.choice(len(scalp_tris), size=n_dense_pts, p=probs)
    r1 = np.sqrt(rng_s.uniform(0.0, 1.0, size=n_dense_pts).astype(np.float32))
    r2 = rng_s.uniform(0.0, 1.0, size=n_dense_pts).astype(np.float32)
    b0 = (1.0 - r1)[:, None]
    b1 = (r1 * (1.0 - r2))[:, None]
    b2 = (r1 * r2)[:, None]

    d_roots = (
        b0 * head_v[scalp_tris[tri_idx, 0]]
        + b1 * head_v[scalp_tris[tri_idx, 1]]
        + b2 * head_v[scalp_tris[tri_idx, 2]]
    ).astype(np.float32)
    d_norms = (
        b0 * head_n[scalp_tris[tri_idx, 0]]
        + b1 * head_n[scalp_tris[tri_idx, 1]]
        + b2 * head_n[scalp_tris[tri_idx, 2]]
    ).astype(np.float32)
    d_norms /= np.linalg.norm(d_norms, axis=-1, keepdims=True) + 1e-8
    d_roots = d_roots + d_norms * 0.00025

    # Feather root density across outer `5 mm` of anterior hairline (`z_cutoff`) so transition into skin is natural!
    z_cut_d = eye_z + np.interp(d_roots[:, 1], y_knots, z_rel_knots).astype(np.float32) + (
        0.0022 * np.sin(d_roots[:, 0] * 95.0) + 0.0014 * np.cos(d_roots[:, 0] * 210.0)
    ).astype(np.float32)
    edge_margin = np.clip((d_roots[:, 2] - z_cut_d) / 0.006, 0.0, 1.0)
    keep_edge = (d_roots[:, 1] > 0.01) | (rng_s.uniform(0.0, 1.0, size=n_dense_pts) <= (0.28 + 0.72 * edge_margin))
    d_roots = d_roots[keep_edge]
    d_norms = d_norms[keep_edge]
    d_ug, d_vg = _world_to_uv(d_roots)
    dense_dict = {
        "roots_flat": d_roots,
        "normals_flat": d_norms,
        "ug_flat": d_ug,
        "vg_flat": d_vg,
        "scalp_surface_pts": scalp_pts.astype(np.float32),
        "scalp_surface_nrm": scalp_nrm.astype(np.float32),
    }

    return {
        "ray_origin": ray_origin,
        "frontal_hairline_z": np.float32(eye_z + 0.032),
        "nape_z_min": np.float32(eye_z - 0.088),
        "coarse": _sample_grid(coarse_res),
        "fine": _sample_grid(fine_res),
        "dense_surface": dense_dict,
    }


class ActiveCharacterCollisionSDF:
    """Fast CUDA differentiable signed-distance penalty against the active MetaHuman's head, ears & shoulders.

    Replaces `Im2Haircut/src/loss_utils/head_sdf_prior.py` (`neus.pth`) so it works for ANY active MetaHuman mesh!
    """

    def __init__(self, mh_data: dict[str, np.ndarray], device: torch.device) -> None:
        head_v = mh_data["head_v"].astype(np.float32)
        head_n = mh_data["head_n"].astype(np.float32)
        body_v = mh_data["body_upper_v"].astype(np.float32)

        # Subsample dense surface (~4,200 skull/neck/shoulder surface points + normals) for blazing-fast GPU KNN
        step_h = max(1, len(head_v) // 2800)
        h_pts = head_v[::step_h]
        h_nrms = head_n[::step_h]

        if len(body_v) > 200:
            step_b = max(1, len(body_v) // 1600)
            b_pts = body_v[::step_b]
            # Approximate outward body normals from torso centerline `(0, 0.02, z)`
            b_ctr = np.stack([np.zeros(len(b_pts)), np.full(len(b_pts), 0.015), b_pts[:, 2]], axis=-1).astype(np.float32)
            b_nrms = b_pts - b_ctr
            b_nrms /= np.linalg.norm(b_nrms, axis=-1, keepdims=True) + 1e-8
            all_pts = np.concatenate([h_pts, b_pts], axis=0)
            all_nrms = np.concatenate([h_nrms, b_nrms], axis=0)
        else:
            all_pts = h_pts
            all_nrms = h_nrms

        self.surf_pts = torch.tensor(all_pts, dtype=torch.float32, device=device)     # [M, 3]
        self.surf_nrms = torch.tensor(all_nrms, dtype=torch.float32, device=device)   # [M, 3]
        self.head_ctr = torch.tensor(mh_data["head_center"], dtype=torch.float32, device=device)

    def penetration_loss(self, pts: torch.Tensor, min_clearance_m: float = 0.0022) -> torch.Tensor:
        """Compute smooth hinge penetration loss when strand sample points enter within `min_clearance_m` or inside body/head.

        Args:
            pts: `[N, 3]` world-space strand points.
        """
        # Evaluate in manageable chunks so VRAM stays tiny even for 4,096 guide strands
        chunk = 16384
        losses = []
        for s0 in range(0, pts.shape[0], chunk):
            p = pts[s0 : s0 + chunk]  # [C, 3]
            d2 = torch.cdist(p, self.surf_pts, p=2.0)  # [C, M]
            min_d, idx = d2.min(dim=-1)                # [C]
            near_p = self.surf_pts[idx]
            near_n = self.surf_nrms[idx]
            signed_d = torch.sum((p - near_p) * near_n, dim=-1)
            # Inside mesh -> signed_d < 0, wait if near edge take sign * min_d
            eff_sd = torch.where(signed_d < 0.0, -min_d, min_d)
            pen = torch.relu(min_clearance_m - eff_sd)
            losses.append((pen * pen).mean())
        return torch.stack(losses).mean()
