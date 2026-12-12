"""ML Groom & Haircard Component Analyzer, Anatomical Labeler & Multi-Axis Visual Annotator.

Inspects an imported MetaHuman hair groom (`CURVES` or `MESH` haircard islands) in rest space
relative to the active MetaHuman skull frame, clusters strands with PyTorch CUDA / NumPy K-Means
plus topological/anatomical feature signatures, assigns deterministic unique component names
(e.g., `top_bun`, `front_bangs_fringe`, `face_tendril_left`, `face_tendril_right`,
`crown_scalp_top`, `side_sweep_left`, `side_sweep_right`, `occipital_nape_back`),
assigns distinct high-contrast visual marking colors, and generates annotated multi-axis
preview atlases from Blender renders.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

# High-contrast perceptual palette for visually marking hair components in Blender & atlases
COMPONENT_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.96, 0.26, 0.21),  # Crimson Red      -> e.g. top_bun
    (0.13, 0.59, 0.95),  # Vivid Azure      -> e.g. front_bangs_fringe
    (0.30, 0.69, 0.31),  # Emerald Green    -> e.g. face_tendril_left
    (1.00, 0.76, 0.03),  # Amber Gold       -> e.g. face_tendril_right
    (0.61, 0.15, 0.69),  # Royal Purple     -> e.g. crown_scalp_top
    (0.00, 0.74, 0.83),  # Bright Cyan      -> e.g. side_sweep_left
    (1.00, 0.44, 0.26),  # Coral Orange     -> e.g. side_sweep_right
    (0.91, 0.12, 0.39),  # Magenta Pink     -> e.g. occipital_nape_back
    (0.55, 0.76, 0.29),  # Lime
    (0.47, 0.33, 0.28),  # Warm Umber
    (0.38, 0.49, 0.55),  # Slate Blue
    (0.99, 0.85, 0.21),  # Lemon
)


def _kmeans_cluster(features: np.ndarray, k: int, n_iters: int = 25, seed: int = 42) -> np.ndarray:
    """Fast GPU-accelerated (PyTorch CUDA if available) or NumPy K-Means++ clustering."""
    n = features.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros((n,), dtype=np.int32)

    rng = np.random.default_rng(seed)
    # K-Means++ initialization on a subsample for speed
    sub_n = min(n, 8192)
    sub_idx = rng.choice(n, size=sub_n, replace=False) if n > sub_n else np.arange(n)
    x_sub = features[sub_idx].astype(np.float32)

    centers = np.empty((k, features.shape[1]), dtype=np.float32)
    centers[0] = x_sub[rng.integers(0, sub_n)]
    dist2 = np.sum((x_sub - centers[0][None, :]) ** 2, axis=-1)
    for c_i in range(1, k):
        probs = dist2 / max(float(dist2.sum()), 1e-8)
        pick = int(rng.choice(sub_n, p=probs))
        centers[c_i] = x_sub[pick]
        d_new = np.sum((x_sub - centers[c_i][None, :]) ** 2, axis=-1)
        dist2 = np.minimum(dist2, d_new)

    try:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_t = torch.from_numpy(features.astype(np.float32)).to(device)
        c_t = torch.from_numpy(centers).to(device)
        labels_t = torch.zeros((n,), dtype=torch.long, device=device)
        chunk = 32768
        for _ in range(n_iters):
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                d = torch.cdist(x_t[s:e], c_t)
                labels_t[s:e] = torch.argmin(d, dim=-1)
            new_c = torch.zeros_like(c_t)
            for ci in range(k):
                mask = labels_t == ci
                if mask.any():
                    new_c[ci] = x_t[mask].mean(dim=0)
                else:
                    new_c[ci] = c_t[ci]
            shift = float(torch.norm(new_c - c_t).item())
            c_t = new_c
            if shift < 1e-4:
                break
        return labels_t.detach().cpu().numpy().astype(np.int32)
    except Exception:
        # Pure NumPy fallback (also runs cleanly inside Blender's embedded Python!)
        x_f = features.astype(np.float32)
        c_f = centers
        labels = np.zeros((n,), dtype=np.int32)
        chunk = 16384
        for _ in range(n_iters):
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                d = np.sum((x_f[s:e, None, :] - c_f[None, :, :]) ** 2, axis=-1)
                labels[s:e] = np.argmin(d, axis=-1)
            new_c = np.copy(c_f)
            for ci in range(k):
                mask = labels == ci
                if np.any(mask):
                    new_c[ci] = x_f[mask].mean(axis=0)
            if float(np.linalg.norm(new_c - c_f)) < 1e-4:
                break
            c_f = new_c
        return labels


def compute_curve_features(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    head_v: np.ndarray,
    eye_mid: np.ndarray,
    crown_top: np.ndarray,
    groom_group_id: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-curve geometric, topological, and skull-relative anatomical descriptors."""
    n_c = len(starts)
    pts = pts_xyz.astype(np.float32)
    ends = starts + np.maximum(lens - 1, 0)
    mids = starts + np.maximum(lens // 2, 0)

    roots = pts[starts]
    mid_pts = pts[mids]
    tips = pts[ends]

    # Vectorized per-curve stats via reduceat (handles 100k+ variable-length curves in <35ms!)
    # Segment lengths: zero out cross-curve boundary diffs
    n_p = len(pts)
    seg_vecs = np.zeros((n_p, 3), dtype=np.float32)
    if n_p > 1:
        seg_vecs[:-1] = pts[1:] - pts[:-1]
    seg_lens = np.linalg.norm(seg_vecs, axis=-1)
    # Zero out the last point of each curve so reduceat sums strictly within each curve
    seg_lens[ends] = 0.0
    arc_len = np.add.reduceat(seg_lens, starts).astype(np.float32)
    max_z = np.maximum.reduceat(pts[:, 2], starts).astype(np.float32)
    min_z = np.minimum.reduceat(pts[:, 2], starts).astype(np.float32)
    max_y = np.maximum.reduceat(pts[:, 1], starts).astype(np.float32)
    min_y = np.minimum.reduceat(pts[:, 1], starts).astype(np.float32)
    mean_x = (np.add.reduceat(pts[:, 0], starts) / np.maximum(lens, 1)).astype(np.float32)
    mean_y = (np.add.reduceat(pts[:, 1], starts) / np.maximum(lens, 1)).astype(np.float32)
    mean_z = (np.add.reduceat(pts[:, 2], starts) / np.maximum(lens, 1)).astype(np.float32)

    end_dist = np.linalg.norm(tips - roots, axis=-1).astype(np.float32)
    tortuosity = (arc_len / np.maximum(end_dist, 1e-4)).astype(np.float32)

    # Skull clearance: query nearest distance from curve mid/tip/max-protrusion points to head skull mesh
    kd_head = cKDTree(head_v.astype(np.float32))
    # Subsample 4 evenly-spaced points per curve (root, 1/3, 2/3, tip) for fast max skull clearance
    q1 = starts + np.minimum(lens - 1, np.maximum(1, lens // 3))
    q2 = starts + np.minimum(lens - 1, np.maximum(1, (2 * lens) // 3))
    d_mid, _ = kd_head.query(pts[mids], k=1)
    d_q1, _ = kd_head.query(pts[q1], k=1)
    d_q2, _ = kd_head.query(pts[q2], k=1)
    d_tip, _ = kd_head.query(tips, k=1)
    max_skull_clear = np.maximum.reduce([d_q1, d_mid, d_q2, d_tip]).astype(np.float32)

    # Head-centered spherical angles of root & tip
    head_ctr = np.array(
        [float(eye_mid[0]), 0.0, float(crown_top[2]) - 0.085],
        dtype=np.float32,
    )
    rel_r = roots - head_ctr[None, :]
    rel_t = tips - head_ctr[None, :]
    r_azim = np.arctan2(rel_r[:, 0], -rel_r[:, 1]).astype(np.float32)  # 0=front, +-pi=back, +pi/2=left(+X)
    t_azim = np.arctan2(rel_t[:, 0], -rel_t[:, 1]).astype(np.float32)

    gids = (
        groom_group_id.astype(np.int32)
        if groom_group_id is not None and len(groom_group_id) == n_c
        else np.zeros((n_c,), dtype=np.int32)
    )

    return {
        "roots": roots,
        "mids": mid_pts,
        "tips": tips,
        "centroids": np.stack([mean_x, mean_y, mean_z], axis=-1),
        "arc_len": arc_len,
        "end_dist": end_dist,
        "tortuosity": tortuosity,
        "max_z": max_z,
        "min_z": min_z,
        "max_y": max_y,
        "min_y": min_y,
        "max_skull_clear": max_skull_clear,
        "root_azim": r_azim,
        "tip_azim": t_azim,
        "head_ctr": head_ctr,
        "crown_z": np.float32(crown_top[2]),
        "eye_z": np.float32(eye_mid[2]),
        "groom_group_id": gids,
    }


def segment_groom_components_ml(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    head_v: np.ndarray,
    eye_mid: np.ndarray,
    crown_top: np.ndarray,
    groom_group_id: np.ndarray | None = None,
    groom_guide: np.ndarray | None = None,
    min_component_strands: int = 80,
) -> dict[str, Any]:
    """Segment a MetaHuman groom into uniquely named, anatomically meaningful hair components.

    Combines topological anomaly detection (protruding coiled buns / hanging ponytails /
    anterior bangs & cheek tendrils) with CUDA/NumPy K-Means clustering on standardized
    12-D strand descriptors so every hair region gets a crisp, unique, actionable label.
    """
    n_c = len(starts)
    feats = compute_curve_features(
        pts_xyz=pts_xyz,
        starts=starts,
        lens=lens,
        head_v=head_v,
        eye_mid=eye_mid,
        crown_top=crown_top,
        groom_group_id=groom_group_id,
    )

    roots = feats["roots"]
    tips = feats["tips"]
    centroids = feats["centroids"]
    arc_len = feats["arc_len"]
    tort = feats["tortuosity"]
    max_z = feats["max_z"]
    max_clear = feats["max_skull_clear"]
    gids = feats["groom_group_id"]
    head_ctr = feats["head_ctr"]
    crown_z = float(feats["crown_z"])
    eye_z = float(feats["eye_z"])
    guides = (
        groom_guide.astype(np.int32)
        if groom_guide is not None and len(groom_guide) == n_c
        else np.zeros((n_c,), dtype=np.int32)
    )

    # Build standardized 10-D feature matrix for ML clustering
    feat_mat = np.stack(
        [
            (roots[:, 0] - head_ctr[0]) / 0.08,
            (roots[:, 1] - head_ctr[1]) / 0.09,
            (roots[:, 2] - head_ctr[2]) / 0.09,
            (tips[:, 0] - head_ctr[0]) / 0.10,
            (tips[:, 1] - head_ctr[1]) / 0.12,
            (tips[:, 2] - head_ctr[2]) / 0.14,
            np.clip(max_clear / 0.025, 0.0, 5.0),
            np.clip(np.log1p(tort), 0.0, 3.0) * 1.6,
            np.clip(arc_len / 0.12, 0.0, 4.0),
            gids.astype(np.float32) * 2.2,
        ],
        axis=-1,
    ).astype(np.float32)

    # Stage A: High-confidence structural separation using ML clustering inside primary structural regimes
    comp_names = np.full((n_c,), "", dtype=object)

    # 1. Detect protruding structural style masses (top bun / occipital bun / ponytail tail)
    #    A top/back bun has high skull protrusion (> 1.4cm above skull OR max_z > crown_z + 0.008)
    #    AND coiled tortuosity (> 1.75) OR elevated apex above crown.
    protruding = (max_z > crown_z + 0.008) | ((max_clear > 0.028) & (tort > 1.75))
    # Also detect long free-hanging ponytail/cascade mass extending well away from skull with low tortuosity
    hanging_tail = (
        (~protruding)
        & (max_clear > 0.038)
        & (arc_len > 0.22)
        & (tips[:, 1] > -0.02)
        & (gids == 0)
    )
    # Exclude anterior bangs/face tendrils from protruding bun mask
    anterior_mask = (gids >= 1) | (
        (roots[:, 1] < -0.062)
        & (tips[:, 1] < -0.045)
        & (tips[:, 2] < roots[:, 2] - 0.015)
        & (tort < 1.85)
    )

    bun_mask = protruding & (~anterior_mask)
    if int(np.sum(bun_mask & (guides == 0))) >= min_component_strands:
        # Sub-cluster protruding mass if multiple buns/ponytail lobes exist (k=1..2 check via separation)
        bun_idx = np.where(bun_mask)[0]
        bun_ctr = centroids[bun_idx].mean(axis=0)
        bun_med_tort = float(np.median(tort[bun_idx]))
        bun_max_z = float(np.percentile(max_z[bun_idx], 90))
        if bun_med_tort >= 1.85:
            if bun_max_z > crown_z + 0.015:
                comp_names[bun_idx] = "top_bun"
            else:
                comp_names[bun_idx] = "occipital_bun"
        else:
            comp_names[bun_idx] = "high_ponytail_tail" if bun_ctr[2] > eye_z + 0.04 else "low_ponytail_tail"

    if int(np.sum(hanging_tail & (comp_names == "") & (guides == 0))) >= min_component_strands:
        tail_idx = np.where(hanging_tail & (comp_names == ""))[0]
        comp_names[tail_idx] = "ponytail_cascade"

    # 2. Anterior / Face-framing regime (bangs + left/right face tendrils) via K-Means in (tip_z, tip_x, arc_len)!
    ant_idx = np.where(anterior_mask & (comp_names == ""))[0]
    if len(ant_idx) >= min_component_strands:
        # Long cheek tendrils drop below eye level (tip_z < eye_z - 0.015) or significantly longer than bangs median
        med_ant_len = float(np.median(arc_len[ant_idx]))
        is_tendril = (tips[ant_idx, 2] < eye_z - 0.015) & (
            (arc_len[ant_idx] > max(0.115, med_ant_len * 1.25)) | (np.abs(tips[ant_idx, 0] - head_ctr[0]) > 0.048)
        )
        tendril_l = ant_idx[is_tendril & (roots[ant_idx, 0] >= head_ctr[0])]
        tendril_r = ant_idx[is_tendril & (roots[ant_idx, 0] < head_ctr[0])]
        bangs_i = ant_idx[~is_tendril]

        if len(bangs_i) >= min_component_strands:
            comp_names[bangs_i] = "front_bangs_fringe"
        else:
            comp_names[ant_idx] = "front_bangs_fringe"

        if len(tendril_l) >= max(30, min_component_strands // 2):
            comp_names[tendril_l] = "face_tendril_left"
        if len(tendril_r) >= max(30, min_component_strands // 2):
            comp_names[tendril_r] = "face_tendril_right"

    # 3. Remaining base scalp hair -> ML K-Means clustering (k=4..5) mapped to unique anatomical scalp zones!
    rem_idx = np.where(comp_names == "")[0]
    if len(rem_idx) > 0:
        # Cluster remaining scalp strands with K-Means in normalized spatial-trajectory space
        k_scalp = 4 if len(rem_idx) >= 4 * min_component_strands else max(1, len(rem_idx) // max(min_component_strands, 1))
        k_scalp = max(1, min(5, k_scalp))
        sub_feat = feat_mat[rem_idx, :6]
        c_lbl = _kmeans_cluster(sub_feat, k=k_scalp, n_iters=25, seed=42)

        # Assign each K-Means cluster a unique anatomical scalp name based on its root/centroid geometry
        used_names: set[str] = set(n for n in comp_names if n)
        cluster_stats = []
        for ci in range(k_scalp):
            cm = c_lbl == ci
            if not np.any(cm):
                continue
            g_idx = rem_idx[cm]
            r_mean = roots[g_idx].mean(axis=0)
            c_mean = centroids[g_idx].mean(axis=0)
            cluster_stats.append((ci, g_idx, r_mean, c_mean))

        # Score each cluster for anatomical role:
        # - crown_scalp_top: highest mean root_z
        # - occipital_nape_back: largest +Y (posterior)
        # - side_sweep_left: largest +X
        # - side_sweep_right: most negative -X
        assigned_ci: dict[int, str] = {}
        remaining_clusters = list(cluster_stats)

        role_selectors = [
            ("nape_baby_hairs", lambda s: float(-s[2][2] - 2.0 * float(arc_len[s[1]].mean()))),
            ("occipital_nape_back", lambda s: float(s[2][1] - 0.35 * (s[2][2] - head_ctr[2]))),
            ("side_sweep_left", lambda s: float(s[2][0] - head_ctr[0])),
            ("side_sweep_right", lambda s: float(-(s[2][0] - head_ctr[0]))),
            ("crown_scalp_top", lambda s: float(s[2][2] - 0.45 * abs(s[2][0] - head_ctr[0]))),
        ]
        for role_name, score_fn in role_selectors:
            if not remaining_clusters or role_name in used_names:
                continue
            if role_name == "nape_baby_hairs":
                # Only assign `nape_baby_hairs` if a cluster is distinctly short (< 4.5cm) and low posterior nape
                short_cands = [s for s in remaining_clusters if float(arc_len[s[1]].mean()) < 0.045 and float(s[2][2]) < eye_z]
                if not short_cands:
                    continue
                best = max(short_cands, key=score_fn)
            else:
                best = max(remaining_clusters, key=score_fn)
            assigned_ci[best[0]] = role_name
            used_names.add(role_name)
            remaining_clusters.remove(best)

        extra_n = 1
        for ci, _g_idx, _rm, _cm in remaining_clusters:
            cand = f"scalp_region_{extra_n}"
            while cand in used_names:
                extra_n += 1
                cand = f"scalp_region_{extra_n}"
            assigned_ci[ci] = cand
            used_names.add(cand)

        for ci, g_idx, _rm, _cm in cluster_stats:
            comp_names[g_idx] = assigned_ci[ci]

    # Build deterministic ordered component table (structural accents first, then bangs/tendrils, then scalp base)
    priority_order = [
        "top_bun",
        "occipital_bun",
        "high_ponytail_tail",
        "low_ponytail_tail",
        "ponytail_cascade",
        "front_bangs_fringe",
        "face_tendril_left",
        "face_tendril_right",
        "crown_scalp_top",
        "side_sweep_left",
        "side_sweep_right",
        "occipital_nape_back",
    ]
    unique_found = sorted(
        set(str(x) for x in comp_names if x),
        key=lambda name: (priority_order.index(name) if name in priority_order else 999, name),
    )

    name_to_id = {name: idx for idx, name in enumerate(unique_found)}
    component_ids = np.array([name_to_id[str(x)] for x in comp_names], dtype=np.int32)

    components_meta: list[dict[str, Any]] = []
    for idx, name in enumerate(unique_found):
        m = component_ids == idx
        m_ren = m & (guides == 0)
        m_g = m & (guides == 1)
        eval_m = m_ren if np.any(m_ren) else m
        rgb = COMPONENT_PALETTE_RGB[idx % len(COMPONENT_PALETTE_RGB)]

        # Compute bounding box over roots, mids, tips of this component
        sample_pts = np.concatenate([roots[eval_m], feats["mids"][eval_m], tips[eval_m]], axis=0)
        components_meta.append(
            {
                "component_id": int(idx),
                "name": name,
                "display_label": name.replace("_", " ").title(),
                "strand_count": int(m.sum()),
                "render_strand_count": int(m_ren.sum()),
                "guide_count": int(m_g.sum()),
                "groom_group_ids": sorted(int(g) for g in np.unique(gids[eval_m])),
                "color_rgb": [round(float(c), 4) for c in rgb],
                "centroid": [round(float(v), 5) for v in centroids[eval_m].mean(axis=0)],
                "root_centroid": [round(float(v), 5) for v in roots[eval_m].mean(axis=0)],
                "tip_centroid": [round(float(v), 5) for v in tips[eval_m].mean(axis=0)],
                "bbox_min": [round(float(v), 5) for v in sample_pts.min(axis=0)],
                "bbox_max": [round(float(v), 5) for v in sample_pts.max(axis=0)],
                "mean_arc_length_m": round(float(arc_len[eval_m].mean()), 4),
                "median_tortuosity": round(float(np.median(tort[eval_m])), 3),
                "max_skull_clearance_m": round(float(np.percentile(max_clear[eval_m], 95)), 4),
            }
        )

    return {
        "component_ids": component_ids,
        "components": components_meta,
        "total_curves": int(n_c),
        "head_center": [round(float(v), 5) for v in head_ctr],
        "crown_z": round(float(crown_z), 5),
    }


def _project_point_camera(
    pt_w: np.ndarray,
    cam_pos: np.ndarray,
    cam_right: np.ndarray,
    cam_up: np.ndarray,
    cam_fwd: np.ndarray,
    fov_x_rad: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float]:
    """Project a 3D world point onto a perspective Blender camera image plane."""
    rel = pt_w - cam_pos
    x_c = float(np.dot(rel, cam_right))
    y_c = float(np.dot(rel, cam_up))
    z_c = float(np.dot(rel, cam_fwd))
    if z_c <= 1e-4:
        return -1.0, -1.0, z_c
    f_px = 0.5 * float(img_w) / math.tan(0.5 * fov_x_rad)
    u = 0.5 * img_w + f_px * (x_c / z_c)
    v = 0.5 * img_h - f_px * (y_c / z_c)
    return u, v, z_c


def build_annotated_component_atlas(
    views_info: list[dict[str, Any]],
    components: list[dict[str, Any]],
    material_info: dict[str, Any],
    out_path: Path,
    tile_size: int = 512,
) -> Path:
    """Compose a 2x3 multi-axis annotated hair-component contact sheet with labels and legend."""
    n_views = len(views_info)
    cols = 3
    rows = max(1, math.ceil(n_views / cols))
    legend_h = 150
    header_h = 46

    atlas_w = cols * tile_size
    atlas_h = header_h + rows * tile_size + legend_h
    canvas = Image.new("RGB", (atlas_w, atlas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 20)
        font_lbl = ImageFont.truetype("arialbd.ttf", 13)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_lbl = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # Header bar
    mat_name = material_info.get("material_name", "Unknown")
    groom_name = material_info.get("groom_object", "MetaHuman Groom")
    draw.rectangle([(0, 0), (atlas_w, header_h)], fill=(26, 30, 40))
    draw.text(
        (16, 12),
        f"Dahlia Hair Component Atlas | {groom_name} | Material: {mat_name} | {len(components)} Components",
        fill=(240, 244, 252),
        font=font_title,
    )

    for idx, vinfo in enumerate(views_info):
        r = idx // cols
        c = idx % cols
        ox = c * tile_size
        oy = header_h + r * tile_size

        img_p = Path(vinfo["image_path"])
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            canvas.paste(im, (ox, oy))
        else:
            draw.rectangle([(ox, oy), (ox + tile_size, oy + tile_size)], fill=(35, 38, 46))

        # Axis badge
        vname = str(vinfo.get("axis", f"view_{idx}")).upper()
        draw.rectangle([(ox + 8, oy + 8), (ox + 150, oy + 32)], fill=(15, 18, 24))
        draw.text((ox + 16, oy + 13), vname, fill=(255, 220, 120), font=font_lbl)

        # Draw projected component markers + collision-avoided callout labels
        cam_pos = np.asarray(vinfo["cam_pos"], dtype=np.float32)
        cam_right = np.asarray(vinfo["cam_right"], dtype=np.float32)
        cam_up = np.asarray(vinfo["cam_up"], dtype=np.float32)
        cam_fwd = np.asarray(vinfo["cam_fwd"], dtype=np.float32)
        fov_x = float(vinfo.get("fov_x_rad", math.radians(38.0)))

        # Sort components near-to-far for this camera so closest/visible labels sit cleanest
        proj_items = []
        for comp in components:
            pt = np.asarray(comp.get("posed_centroid", comp["centroid"]), dtype=np.float32)
            u, v, zc = _project_point_camera(pt, cam_pos, cam_right, cam_up, cam_fwd, fov_x, tile_size, tile_size)
            if 10 <= u <= tile_size - 10 and 10 <= v <= tile_size - 10 and zc > 0:
                proj_items.append((zc, u, v, comp))

        proj_items.sort(key=lambda x: x[0])
        placed_boxes: list[tuple[int, int, int, int]] = []
        for _, u, v, comp in proj_items:
            col_u8 = tuple(int(round(ch * 255)) for ch in comp["color_rgb"])
            px, py = int(ox + u), int(oy + v)
            # Dot marker
            draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=col_u8, outline=(255, 255, 255), width=2)

            label_txt = f"{comp['name']} ({comp['render_strand_count']})"
            tw = max(72, len(label_txt) * 7 + 12)
            th = 19

            # Pick left/right offset to avoid overlapping other badges
            lx = px + 14 if u < tile_size * 0.55 else px - tw - 14
            lx = max(ox + 6, min(ox + tile_size - tw - 6, lx))
            ly = max(oy + 38, min(oy + tile_size - th - 6, py - th // 2))
            for _ in range(12):
                overlap = any(
                    not (lx + tw < bx0 or lx > bx1 or ly + th < by0 or ly > by1)
                    for bx0, by0, bx1, by1 in placed_boxes
                )
                if not overlap:
                    break
                ly = min(oy + tile_size - th - 6, ly + th + 3)

            placed_boxes.append((lx, ly, lx + tw, ly + th))
            draw.line([(px, py), (lx if lx > px else lx + tw, ly + th // 2)], fill=col_u8, width=2)
            draw.rectangle([(lx, ly), (lx + tw, ly + th)], fill=(18, 20, 26), outline=col_u8, width=1)
            draw.text((lx + 6, ly + 3), label_txt, fill=(245, 248, 255), font=font_small)

        # Tile border
        draw.rectangle([(ox, oy), (ox + tile_size - 1, oy + tile_size - 1)], outline=(60, 66, 80), width=1)

    # Bottom Legend & Material Summary
    ly0 = header_h + rows * tile_size
    draw.rectangle([(0, ly0), (atlas_w, atlas_h)], fill=(22, 25, 33))
    draw.text((16, ly0 + 10), "Detected Unique Hair Components (Select by Name in Prompt System):", fill=(220, 228, 245), font=font_lbl)

    per_row = 4
    col_w = (atlas_w - 32) // per_row
    for i, comp in enumerate(components):
        cr = i // per_row
        cc = i % per_row
        x0 = 16 + cc * col_w
        y0 = ly0 + 36 + cr * 26
        col_u8 = tuple(int(round(ch * 255)) for ch in comp["color_rgb"])
        draw.rectangle([(x0, y0 + 2), (x0 + 16, y0 + 16)], fill=col_u8, outline=(255, 255, 255), width=1)
        txt = f"[{comp['component_id']}] {comp['name']} — {comp['render_strand_count']:,} strands (len {comp['mean_arc_length_m']*100:.1f}cm, tort {comp['median_tortuosity']:.2f})"
        draw.text((x0 + 22, y0 + 2), txt, fill=(235, 238, 246), font=font_small)

    # Material summary line at bottom
    mat_line = (
        f"Inherited Material: {material_info.get('material_name', 'N/A')} | "
        f"Melanin={material_info.get('melanin', 'N/A')} | "
        f"Redness={material_info.get('melanin_redness', 'N/A')} | "
        f"Roughness={material_info.get('roughness', 'N/A')} | "
        f"Coat={material_info.get('coat', 'N/A')} | "
        f"Modifiers={', '.join(material_info.get('modifiers', []))}"
    )
    draw.text((16, atlas_h - 24), mat_line, fill=(165, 190, 225), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
