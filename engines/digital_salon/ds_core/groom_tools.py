"""Digital Salon Interactive Hair Grooming Operators (Unbun, Tie, Perm, Cut/Layer, Comb, Frizz).

Every operator produces physically valid strand geometry & rest-shape targets fed directly into
`DigitalSalonPhysicsSolver` (implicit Edge/Bend/Torsion/GravityK + Volumetric SDF + FLIP/PIC),
preserving 100% of original MetaHuman scalp roots (`top_bun`) and untouched hair components.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass
class DigitalSalonGroomParams:
    """Stylist fine-control parameters exposed to both the Blender UI and Tony Sensei Copilot."""

    # Tie & Gather Geometry (relative to original `top_bun` root centroid in POSED world space)
    tie_offset_x_m: float = -0.012
    tie_offset_y_m: float = 0.028
    tie_offset_z_m: float = 0.008
    tie_radius_m: float = 0.0112
    wrap_collar_strands: int = 240
    wrap_collar_pts: int = 12

    # Natural Physical Elastica Arch & Drape Direction
    exit_pitch_deg: float = 40.0    # Upward angle out of hair tie (+Z vs +Y) before gravity arches it down
    exit_yaw_deg: float = -24.0     # Gentle sweep angle toward character-right (-X)
    arch_radius_m: float = 0.068    # Natural smooth semicircular fountain arch radius behind tie
    sweep_x_m: float = -0.068       # Lateral shoulder drape target (-X = character right / viewer left)
    posterior_depth_m: float = 0.106
    tail_length_m: float = 0.365    # Physical arc length of longest center locks from tie to tip (accounts for arch + S-wave)
    fullness_x_m: float = 0.044
    fullness_y_m: float = 0.038

    # Digital Salon `Perm` & `HairGen.cpp` 3D Spiral / Wave Curvature Controls
    perm_wave_amp_m: float = 0.0175
    perm_wave_freq: float = 2.85        # 2.8-3.3 organic multi-crest S-wave ripples matching reference
    perm_spiral_ratio: float = 0.72
    perm_phase_coherence: float = 0.48  # Balanced diversity so adjacent wavy ribbons weave & catch light!
    spiral_rad: float = 0.0055          # Digital Salon `HairGen::SpiralRad` per-strand helical ribbon curl (m)
    freq_mult: float = 0.85             # Digital Salon `HairGen::FreqMult` per-segment spiral phase step
    spiral_impact: float = 0.42         # Digital Salon `HairGen::SpiralImpact` blend [0..1]

    # Digital Salon `HairGen.cpp` Strand Spacing, Volume, Parting & Pair Interpolation Controls
    primary_locks: int = 42             # Airy separated ribbon locks (replaces fat opaque blobs!)
    secondary_locks: int = 148
    clump_coherence: float = 0.54       # Moderate coherence so light penetrates BETWEEN wavy strands!
    ribbon_aspect: float = 1.95         # Flat brushed ribbon cross-section (wide laterally, thin radially)
    lock_spacing: float = 1.32          # Inter-lock air spacing multiplier for translucent dimensional depth
    interpolate_ratio: float = 0.24     # Digital Salon `HairGen::InterpolateHair` pair-bridged airy fibers!
    parting_impact: float = 0.28        # Digital Salon `HairGen::PartingImpact` directional lock splitting
    layer_feather: float = 0.42         # Dramatic staggered outer-vs-inner feathered V-tip layering
    tip_taper: float = 0.72             # Soft airy V-tip convergence (never airtight clay ropes!)

    # Digital Salon `HairGen.cpp` `DirNoise` + Cumulative `GravNoise` Frizz & Backlit Wisp Style
    dir_noise: float = 0.085            # Digital Salon `HairGen::DirNoise` initial launch dispersion
    grav_noise: float = 0.0018          # Digital Salon `HairGen::GravNoise` cumulative per-segment strand wander (m)
    micro_frizz_mm: float = 0.68
    sub_clump_spread_mm: float = 2.15   # Airier intra-lock fiber separation so Cycles lights every wavy ridge!
    flyaway_ratio: float = 0.085        # 8.5% graceful wavy backlit strands peeling off outer wave crests
    flyaway_amp_mm: float = 9.2
    frizz_frequency: float = 4.2
    crown_wisp_strands: int = 160
    hair_thickness_scale: float = 0.92  # Digital Salon `HairGen::HairThickness` multiplier for fine airy fibers

    # MetaHuman Render-Budget Optimization (11,000 x 22 pts -> ~1.09M total pts, smooth 3-crest waves!)
    dense_strands: int = 11000
    pts_per_strand: int = 22
    guide_strands: int = 180
    seed: int = 2026

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DigitalSalonGroomParams":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def compute_tie_frame(
    root_ctr_posed: np.ndarray,
    g: DigitalSalonGroomParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute physical ponytail elastic tie center & orthonormal exit frame `(center, axis, u_vec, v_vec)`."""
    tie_center = root_ctr_posed.astype(np.float32) + np.array(
        [g.tie_offset_x_m, g.tie_offset_y_m, g.tie_offset_z_m], dtype=np.float32
    )
    pitch = math.radians(float(np.clip(g.exit_pitch_deg, 5.0, 78.0)))
    yaw = math.radians(float(np.clip(g.exit_yaw_deg, -75.0, 75.0)))

    # Exit direction: primarily posterior (+Y), pitched upward (+Z), gently yawed toward sweep side (-X)
    horiz = math.cos(pitch)
    axis = np.array(
        [
            math.sin(yaw) * horiz,
            math.cos(yaw) * horiz,
            math.sin(pitch),
        ],
        dtype=np.float32,
    )
    axis /= np.linalg.norm(axis) + 1e-8

    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(axis, ref_up))) > 0.92:
        ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u_vec = np.cross(ref_up, axis)
    u_vec /= np.linalg.norm(u_vec) + 1e-8
    v_vec = np.cross(axis, u_vec)
    v_vec /= np.linalg.norm(v_vec) + 1e-8
    return tie_center, axis, u_vec, v_vec


def build_strand_hierarchy(
    roots_posed: np.ndarray,
    root_ctr_posed: np.ndarray,
    g: DigitalSalonGroomParams,
) -> dict[str, np.ndarray]:
    """Sample dense strands strictly from original MetaHuman `top_bun` scalp roots + build 2-tier lock hierarchy."""
    rng = np.random.default_rng(int(g.seed))
    N = int(g.dense_strands)
    n_src = len(roots_posed)
    pick = rng.choice(n_src, size=N, replace=(N > n_src))
    roots = roots_posed[pick].copy().astype(np.float32)
    if N > n_src:
        roots[:, 0] += rng.normal(0.0, 0.0010, size=N).astype(np.float32)
        roots[:, 1] += rng.normal(0.0, 0.0010, size=N).astype(np.float32)

    r_std = np.maximum(roots_posed.std(axis=0), 0.012)
    uv = np.stack(
        [
            np.clip((roots[:, 0] - root_ctr_posed[0]) / (1.8 * r_std[0]), -1.0, 1.0),
            np.clip((roots[:, 1] - root_ctr_posed[1]) / (1.8 * r_std[1]), -1.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    r_rad = np.linalg.norm(uv, axis=-1)

    n_prim = max(6, int(g.primary_locks))
    n_sec = max(n_prim * 2, int(g.secondary_locks))
    coh = float(np.clip(g.clump_coherence, 0.2, 0.95))

    # Primary wave streams distributed smoothly across circular tie cross-section
    ang_p = np.linspace(0.0, 2.0 * math.pi, n_prim, endpoint=False, dtype=np.float32)
    rad_p = np.sqrt(np.linspace(0.06, 0.94, n_prim, dtype=np.float32))
    rng.shuffle(rad_p)
    p_uv = np.stack([rad_p * np.cos(ang_p), rad_p * np.sin(ang_p)], axis=-1).astype(np.float32)
    p_cid = np.argmin(np.linalg.norm(uv[:, None, :] - p_uv[None, :, :], axis=-1), axis=-1)

    # Nested secondary tapered locks inside each primary stream
    s_parent = np.arange(n_sec) % n_prim
    s_uv = np.clip(p_uv[s_parent] + rng.normal(0.0, 0.24, size=(n_sec, 2)).astype(np.float32), -0.98, 0.98)
    s_cid = np.argmin(np.linalg.norm(uv[:, None, :] - s_uv[None, :, :], axis=-1), axis=-1)

    # Dramatic layered V-tip lock lengths: 3-4 major sweeping center-inner V-points + shorter airy outer layers!
    p_len = np.linspace(-1.05, 0.28, n_prim, dtype=np.float32)
    rng.shuffle(p_len)
    s_len = rng.uniform(-0.36, 0.26, size=(n_sec,)).astype(np.float32)
    len_var = (
        p_len[p_cid] * 0.66
        + s_len[s_cid] * 0.34
        - 0.72 * np.clip(r_rad - 0.34, 0.0, 0.70)
        + rng.normal(0.0, 0.075, size=(N,))
    ).astype(np.float32)

    # Diverse wave phases across adjacent ribbon locks -> overlapping sunlit chestnut wave ridges!
    phase_spread = max(0.25, (1.0 - float(g.perm_phase_coherence)) * 2.6)
    p_phase = (0.70 + 0.55 * p_uv[:, 0] + rng.normal(0.0, phase_spread, size=(n_prim,))).astype(np.float32)
    s_phase = rng.normal(0.0, phase_spread * 0.52, size=(n_sec,)).astype(np.float32)
    wave_phase = (p_phase[p_cid] + s_phase[s_cid]).astype(np.float32)

    # Per-lock wave amplitude & frequency diversity (replicates real brushed wavy hair variation!)
    p_amp_scale = rng.uniform(0.72, 1.32, size=(n_prim,)).astype(np.float32)
    s_amp_scale = rng.uniform(0.82, 1.18, size=(n_sec,)).astype(np.float32)
    wave_amp_scale = (p_amp_scale[p_cid] * s_amp_scale[s_cid]).astype(np.float32)

    p_freq_scale = rng.uniform(0.84, 1.18, size=(n_prim,)).astype(np.float32)
    wave_freq_scale = p_freq_scale[p_cid].astype(np.float32)

    # Airy spaced flat-ribbon lock offsets (`lock_spacing` + `ribbon_aspect` + `parting_impact`!)
    sp_mult = float(np.clip(g.lock_spacing, 0.65, 2.0))
    rib_asp = float(np.clip(g.ribbon_aspect, 0.7, 3.0))
    p_off = rng.normal(0.0, 0.72 * sp_mult, size=(n_prim, 2)).astype(np.float32)
    # Apply Digital Salon `PartingImpact`: split locks softly outward across left/right halves for airy gaps!
    part_imp = float(np.clip(g.parting_impact, 0.0, 1.0))
    p_off[:, 0] += np.sign(p_uv[:, 0] + 1e-4) * (0.38 * part_imp * sp_mult)
    s_off = rng.normal(0.0, 0.52 * sp_mult, size=(n_sec, 2)).astype(np.float32)
    lock_ctr = (p_off[p_cid] * coh + s_off[s_cid] * (1.0 - coh * 0.35)).astype(np.float32)

    # Anisotropic flat-ribbon fiber scatter within each lock (wider horizontally, thinner radially -> crisp specular sheen!)
    strand_jit = np.stack(
        [
            rng.normal(0.0, 0.25 * math.sqrt(rib_asp), size=(N,)),
            rng.normal(0.0, 0.25 / math.sqrt(rib_asp), size=(N,)),
        ],
        axis=-1,
    ).astype(np.float32)

    # Digital Salon `HairGen::InterpolateHair` pair-bridged airy transition fibers (`Lerp(lock_A, lock_B, lambda)`)!
    interp_r = float(np.clip(g.interpolate_ratio, 0.0, 0.55))
    is_interp = rng.random(N) < interp_r
    if np.any(is_interp):
        idx_i = np.where(is_interp)[0]
        partner_p = (p_cid[idx_i] + rng.integers(1, max(2, n_prim // 3), size=len(idx_i))) % n_prim
        lam = rng.uniform(0.18, 0.82, size=(len(idx_i), 1)).astype(np.float32)
        lock_ctr[idx_i] = (1.0 - lam) * lock_ctr[idx_i] + lam * p_off[partner_p]
        wave_phase[idx_i] = (1.0 - lam[:, 0]) * wave_phase[idx_i] + lam[:, 0] * p_phase[partner_p]

    p_tip = rng.normal(0.0, 0.85, size=(n_prim, 3)).astype(np.float32)
    s_tip = rng.normal(0.0, 0.42, size=(n_sec, 3)).astype(np.float32)
    tip_flare = (p_tip[p_cid] * 0.65 + s_tip[s_cid] * 0.35).astype(np.float32)
    tip_flare[:, 2] = -np.abs(tip_flare[:, 2]) * 0.42

    return {
        "roots": roots,
        "uv": uv,
        "r_rad": r_rad.astype(np.float32),
        "p_cid": p_cid.astype(np.int32),
        "s_cid": s_cid.astype(np.int32),
        "n_prim": n_prim,
        "n_sec": n_sec,
        "len_var": len_var,
        "wave_phase": wave_phase,
        "wave_amp_scale": wave_amp_scale,
        "wave_freq_scale": wave_freq_scale,
        "lock_ctr": lock_ctr,
        "strand_jit": strand_jit,
        "tip_flare": tip_flare,
    }


def _integrate_elastica_spine(
    tie_center: np.ndarray,
    tie_axis: np.ndarray,
    g: DigitalSalonGroomParams,
    n_tail_pts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a smooth C2 physical elastica fountain curve exiting along `tie_axis` and bending smoothly under gravity!

    Unlike a 4-point Bezier that can kink or zigzag, an elastica integrates tangent angle smoothly from
    `tie_axis` down toward vertical gravity + gentle lateral shoulder drape, guaranteeing a plump round arch!
    """
    L_tot = float(np.clip(g.tail_length_m, 0.14, 0.42))
    s = np.linspace(0.0, 1.0, n_tail_pts, dtype=np.float32)
    ds = L_tot / float(max(n_tail_pts - 1, 1))

    # Desired drape tangent near mid/lower tail (primarily gravity -Z with gentle sweep toward `sweep_x_m`)
    # At s=0: tangent = tie_axis (upward-backward out of tie band).
    # Smooth exponential turning rate governed by `arch_radius_m` -> circular arc radius R!
    R = float(np.clip(g.arch_radius_m, 0.032, 0.115))
    turn_rate = L_tot / max(R * 1.55, 0.04)

    # Target lateral & posterior drift directions as hair falls
    drape_x = float(np.clip(g.sweep_x_m / max(L_tot, 0.15), -0.58, 0.58))
    # Slight posterior bias in upper half transitioning to vertical gravity (-Z) in lower half
    pts = np.zeros((n_tail_pts, 3), dtype=np.float32)
    tang = np.zeros((n_tail_pts, 3), dtype=np.float32)
    pts[0] = tie_center

    t_cur = tie_axis.copy().astype(np.float32)
    for k in range(n_tail_pts):
        u = float(s[k])
        # Smooth physical turning from exit tangent -> round semicircular arch -> gravity drape
        w_grav = 1.0 - math.exp(-turn_rate * (u ** 1.12))
        # Lateral sweep develops smoothly across arch & mid-body, then hangs nearly straight with gravity at tips
        lat_k = drape_x * math.sin(math.pi * min(1.0, u * 1.10)) * 0.92
        post_k = max(0.0, (g.posterior_depth_m - R * 0.95) * 1.8) * math.exp(-3.2 * u)
        t_grav = np.array([lat_k, post_k, -1.0], dtype=np.float32)
        t_grav /= np.linalg.norm(t_grav) + 1e-8

        t_mix = (1.0 - w_grav) * tie_axis + w_grav * t_grav
        t_mix /= np.linalg.norm(t_mix) + 1e-8
        tang[k] = t_mix
        if k > 0:
            pts[k] = pts[k - 1] + 0.5 * (tang[k - 1] + tang[k]) * ds

    # Build continuous parallel-transport orthonormal frame `(loc_x, loc_y)` along the elastica spine.
    # CRITICAL: Use world Z-up `[0, 0, 1]` at k=0 so `loc_x` is 100% PURE HORIZONTAL (Z=0) across the crown arch!
    # (Using [0,1,0] when exiting backward along +Y tilts loc_x 45 deg vertical and creates a tall narrow horn!)
    loc_x = np.zeros_like(tang)
    loc_y = np.zeros_like(tang)
    ref_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for k in range(n_tail_pts):
        tk = tang[k]
        if k == 0:
            r_use = ref_z if abs(float(np.dot(tk, ref_z))) < 0.88 else ref_y
            bx = np.cross(tk, r_use)
            bx /= np.linalg.norm(bx) + 1e-8
        else:
            # Parallel transport previous horizontal `loc_x` perpendicular to new tangent (smooth C2, zero flip!)
            bx = loc_x[k - 1] - float(np.dot(loc_x[k - 1], tk)) * tk
            bn = float(np.linalg.norm(bx))
            if bn < 1e-5:
                r_use = ref_z if abs(float(np.dot(tk, ref_z))) < 0.88 else ref_y
                bx = np.cross(tk, r_use)
                bn = float(np.linalg.norm(bx)) + 1e-8
            bx = bx / bn
        # `by` points outward/upward on the arch normal (bx x tk so +by is +Z at top arch and +Y along falling tail!)
        by = np.cross(bx, tk)
        by /= np.linalg.norm(by) + 1e-8
        loc_x[k] = bx
        loc_y[k] = by

    return pts, loc_x, loc_y


def unbun_to_physical_ponytail(
    roots_posed: np.ndarray,
    root_ctr_posed: np.ndarray,
    g: DigitalSalonGroomParams,
    tie_point_idx: int = 4,
    hierarchy: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Uncoil original MetaHuman `top_bun` scalp roots through the physical elastic tie ring into a supple ponytail rest state."""
    hier = hierarchy or build_strand_hierarchy(roots_posed, root_ctr_posed, g)
    roots = hier["roots"]
    uv = hier["uv"]
    N = len(roots)
    P = int(g.pts_per_strand)
    ti = int(np.clip(tie_point_idx, 2, P - 5))
    n_gather = ti + 1
    n_tail = P - ti

    tie_center, tie_axis, u_vec, v_vec = compute_tie_frame(root_ctr_posed, g)
    r_tie = float(np.clip(g.tie_radius_m, 0.0075, 0.017))

    # 1. Scalp-to-tie gather curves (indices 0 .. ti) hugging smoothly over the cranium into the elastic ring
    s_g = np.linspace(0.0, 1.0, n_gather, dtype=np.float32)[None, :, None]
    throat = (
        tie_center[None, :]
        + u_vec[None, :] * (uv[:, 0:1] * r_tie)
        + v_vec[None, :] * (uv[:, 1:2] * r_tie * 0.90)
    )
    up_arc = np.array([0.0, 0.0, 1.0], dtype=np.float32)[None, None, :] * (np.sin(math.pi * s_g) * 0.0034)
    gather_pts = (1.0 - s_g) * roots[:, None, :] + s_g * throat[:, None, :] + up_arc

    # 2. Smooth C2 elastica spine from tie center -> round fountain arch -> gravity drape
    # Sample dense high-res elastica (64 pts) so per-strand variable cut lengths interpolate smoothly!
    n_hi = 64
    spine_hi, lx_hi, ly_hi = _integrate_elastica_spine(tie_center, tie_axis, g, n_tail_pts=n_hi)
    spine_rel_hi = spine_hi - tie_center[None, :]

    # Per-strand physical cut/layer length fraction (Digital Salon `Cut` layering!)
    feather = float(np.clip(g.layer_feather, 0.0, 0.52))
    len_frac = np.clip(0.95 + feather * hier["len_var"], 0.42, 1.09).astype(np.float32)

    s_t = np.linspace(0.0, 1.0, n_tail, dtype=np.float32)
    u_grid = np.clip(s_t[None, :] * len_frac[:, None], 0.0, 1.0)  # (N, n_tail)
    idx_f = u_grid * float(n_hi - 1)
    i0 = np.floor(idx_f).astype(np.int32)
    i1 = np.minimum(i0 + 1, n_hi - 1)
    w1 = (idx_f - i0).astype(np.float32)[:, :, None]
    w0 = 1.0 - w1

    spine_n = w0 * spine_rel_hi[i0] + w1 * spine_rel_hi[i1]
    lx_n = w0 * lx_hi[i0] + w1 * lx_hi[i1]
    ly_n = w0 * ly_hi[i0] + w1 * ly_hi[i1]

    # Volumetric cross-section: DECOUPLE inter-lock separation from intra-lock V-tip pinch!
    # - `inter_lock_env`: blooms right past the tie and STAYS wide (~0.82 at tips) so locks NEVER merge into a solid cone,
    #   leaving real dark shadowed valleys & black air gaps between wavy ribbons and separated V-tips!
    # - `intra_lock_env`: pinches fibers INSIDE each lock down to a razor-sharp pointed V-tip!
    s_v = s_t[None, :, None]
    s_post = np.clip((s_v - 0.025) / 0.975, 0.0, 1.0)
    inter_lock_env = (np.maximum(s_post, 1e-4) ** 0.32) * (1.0 - 0.22 * (s_post ** 1.45))
    intra_lock_env = (np.maximum(s_post, 1e-4) ** 0.34) * (1.0 - 0.86 * (s_post ** 1.30))

    # Broad horizontal dome bloom (`arch_bloom_x`) vs gentle vertical crown cushion (`arch_bloom_y`),
    # transitioning smoothly from tight tie-ring `uv` at exit -> clustered `lock_ctr` over the dome (zero stray tie loops!)
    arch_sin = np.sin(math.pi * np.clip((s_v - 0.030) / 0.48, 0.0, 1.0))
    exit_ramp = np.clip(s_post / 0.16, 0.0, 1.0)
    arch_bloom_x = arch_sin * exit_ramp * 0.0250
    arch_bloom_y = arch_sin * exit_ramp * 0.0115
    lock_ctr_c = np.clip(hier["lock_ctr"], -1.65, 1.65)
    arch_u = (0.58 * exit_ramp) * lock_ctr_c[:, 0:1, None] + (1.0 - 0.58 * exit_ramp) * uv[:, 0:1, None]
    arch_v = (0.58 * exit_ramp) * lock_ctr_c[:, 1:2, None] + (1.0 - 0.58 * exit_ramp) * uv[:, 1:2, None]

    clump_pull = 0.28 + 0.72 * (np.maximum(s_post, 1e-4) ** 0.52)
    tip_pinch = 1.0 - float(np.clip(g.tip_taper, 0.2, 0.96)) * (s_post ** 1.05)

    # Inter-lock centers stay separated all the way down; intra-lock fibers pinch tightly into crisp V-points!
    sx = float(np.clip(g.fullness_x_m, 0.018, 0.080))
    sy = float(np.clip(g.fullness_y_m, 0.018, 0.068))

    lock_u = (0.58 * clump_pull) * lock_ctr_c[:, 0:1, None] * inter_lock_env
    lock_v = (0.58 * clump_pull) * lock_ctr_c[:, 1:2, None] * inter_lock_env

    fib_u = (
        (0.38 * (1.0 - 0.55 * clump_pull)) * uv[:, 0:1, None]
        + 0.22 * hier["strand_jit"][:, 0:1, None]
    ) * tip_pinch * intra_lock_env
    fib_v = (
        (0.38 * (1.0 - 0.55 * clump_pull)) * uv[:, 1:2, None]
        + 0.22 * hier["strand_jit"][:, 1:2, None]
    ) * tip_pinch * intra_lock_env

    spread = (
        lx_n * ((lock_u + fib_u) * sx)
        + ly_n * ((lock_v + fib_v) * sy)
        + lx_n * (arch_u * arch_bloom_x)
        + ly_n * (arch_v * arch_bloom_y)
    )

    # Apply Digital Salon `Perm` + `HairGen.cpp` 3D Spiral waves with per-lock diversity so warm highlights
    # gleam across EVERY individual separated wavy ribbon ridge!
    w_amp = float(np.clip(g.perm_wave_amp_m, 0.0, 0.032))
    w_freq = float(np.clip(g.perm_wave_freq, 0.5, 4.2))
    spiral_r = float(np.clip(g.perm_spiral_ratio, 0.0, 1.0))
    amp_sc = hier.get("wave_amp_scale", np.ones(N, dtype=np.float32))[:, None, None]
    freq_sc = hier.get("wave_freq_scale", np.ones(N, dtype=np.float32))[:, None]

    theta = (s_post[:, :, 0] * (2.0 * math.pi * w_freq) * freq_sc) + hier["wave_phase"][:, None]
    wave_env = (np.maximum(s_post, 1e-4) ** 0.55) * (1.0 - 0.18 * (s_post ** 2.0)) * w_amp * amp_sc
    wave = (lx_n * np.sin(theta)[:, :, None] + ly_n * (spiral_r * np.cos(theta))[:, :, None]) * wave_env

    # Digital Salon `HairGen.cpp` SpiralRad / FreqMult / SpiralImpact per-strand 3D helical curl!
    sp_imp = float(np.clip(g.spiral_impact, 0.0, 1.0))
    sp_rad = float(np.clip(g.spiral_rad, 0.0, 0.020)) * sp_imp
    if sp_rad > 1e-5:
        j_idx = np.arange(n_tail, dtype=np.float32)[None, :]
        sp_ang = j_idx * float(g.freq_mult) + hier["wave_phase"][:, None] * 1.45
        sp_env = (np.maximum(s_post, 1e-4) ** 0.75) * sp_rad
        wave = wave + (lx_n * np.cos(sp_ang)[:, :, None] + ly_n * np.sin(sp_ang)[:, :, None]) * sp_env

    # Digital Salon `HairGen.cpp` `DirNoise` + Cumulative `GravNoise` applied COHERENTLY PER-LOCK (84%) + subtle fiber variation (16%)!
    # This gives crisp, gleaming, separated wavy locks with real air gaps between them (ZERO fuzzy cotton-candy blur!)
    rng_n = np.random.default_rng(int(g.seed) + 77)
    dir_n = float(np.clip(g.dir_noise, 0.0, 0.35))
    grav_n = float(np.clip(g.grav_noise, 0.0, 0.008))
    s_cid = hier["s_cid"]
    n_sec = int(hier["n_sec"])
    wander = np.zeros((N, n_tail, 3), dtype=np.float32)
    if dir_n > 1e-5:
        dn_lock = rng_n.normal(0.0, dir_n * 0.045, size=(n_sec, 1, 2)).astype(np.float32)[s_cid]
        dn_fib = rng_n.normal(0.0, dir_n * 0.012, size=(N, 1, 2)).astype(np.float32)
        dn_xy = 0.85 * dn_lock + 0.15 * dn_fib
        dn_env = (s_post ** 0.72) * (1.0 - 0.25 * (s_post ** 1.5))
        wander += (lx_n * dn_xy[:, :, 0:1] + ly_n * dn_xy[:, :, 1:2]) * dn_env
    if grav_n > 1e-6:
        # Coherent per-lock cumulative `GravNoise` walk + subtle fiber texture -> authentic separated wavy ribbons!
        step_lock = rng_n.normal(0.0, grav_n, size=(n_sec, n_tail, 2)).astype(np.float32)
        step_lock[:, :2, :] = 0.0
        walk_lock = np.cumsum(step_lock, axis=1)
        walk_lock[:, 1:-1, :] = 0.25 * walk_lock[:, :-2, :] + 0.50 * walk_lock[:, 1:-1, :] + 0.25 * walk_lock[:, 2:, :]
        step_fib = rng_n.normal(0.0, grav_n * 0.22, size=(N, n_tail, 2)).astype(np.float32)
        step_fib[:, :2, :] = 0.0
        walk_fib = np.cumsum(step_fib, axis=1)
        walk = (walk_lock[s_cid] * 0.86 + walk_fib * 0.14) * (s_post ** 0.65)
        wander += lx_n * walk[:, :, 0:1] + ly_n * walk[:, :, 1:2]

    # Subtle curved feathered tip flare
    tip_env = (np.clip((s_post - 0.42) / 0.58, 0.0, 1.0) ** 1.40) * 0.017
    tip_off = hier["tip_flare"][:, None, :] * tip_env

    tail_pts = throat[:, None, :] + spine_n + spread + wave + wander + tip_off
    strands = np.concatenate([gather_pts[:, :-1, :], tail_pts], axis=1).astype(np.float32)

    meta = {
        "tie_center": tie_center,
        "tie_axis": tie_axis,
        "tie_u_vec": u_vec,
        "tie_v_vec": v_vec,
        "tie_point_idx": ti,
        "hierarchy": hier,
    }
    return strands, meta


def apply_perm_waves(g: DigitalSalonGroomParams, wave_amp_m: float, wave_freq: float | None = None, coherence: float | None = None) -> None:
    """Digital Salon `Perm` parameter operator."""
    g.perm_wave_amp_m = float(np.clip(wave_amp_m, 0.0, 0.032))
    if wave_freq is not None:
        g.perm_wave_freq = float(np.clip(wave_freq, 0.6, 3.6))
    if coherence is not None:
        g.perm_phase_coherence = float(np.clip(coherence, 0.25, 0.96))


def apply_cut_and_layer(
    g: DigitalSalonGroomParams,
    tail_length_m: float | None = None,
    layer_feather: float | None = None,
    tip_taper: float | None = None,
) -> None:
    """Digital Salon `Cut` & feathered V-tip layering operator."""
    if tail_length_m is not None:
        g.tail_length_m = float(np.clip(tail_length_m, 0.16, 0.48))
    if layer_feather is not None:
        g.layer_feather = float(np.clip(layer_feather, 0.04, 0.42))
    if tip_taper is not None:
        g.tip_taper = float(np.clip(tip_taper, 0.35, 0.94))


def apply_comb_and_sweep(
    g: DigitalSalonGroomParams,
    sweep_x_m: float | None = None,
    posterior_depth_m: float | None = None,
    exit_pitch_deg: float | None = None,
    exit_yaw_deg: float | None = None,
    arch_radius_m: float | None = None,
) -> None:
    """Digital Salon directional salon combing & crown arch shaping operator."""
    if sweep_x_m is not None:
        g.sweep_x_m = float(np.clip(sweep_x_m, -0.14, 0.14))
    if posterior_depth_m is not None:
        g.posterior_depth_m = float(np.clip(posterior_depth_m, 0.055, 0.165))
    if exit_pitch_deg is not None:
        g.exit_pitch_deg = float(np.clip(exit_pitch_deg, 10.0, 72.0))
    if exit_yaw_deg is not None:
        g.exit_yaw_deg = float(np.clip(exit_yaw_deg, -65.0, 65.0))
    if arch_radius_m is not None:
        g.arch_radius_m = float(np.clip(arch_radius_m, 0.036, 0.110))


def apply_frizz_and_flyaways(
    strands_posed: np.ndarray,
    uv_local: np.ndarray,
    g: DigitalSalonGroomParams,
    tie_point_idx: int = 4,
    seed: int = 2029,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply MetaHuman-calibrated sub-millimeter fiber micro-frizz and delicate rim-lit sweeping flyaways."""
    out = strands_posed.copy().astype(np.float32)
    N, P, _ = out.shape
    if (g.micro_frizz_mm <= 1e-4 and g.flyaway_ratio <= 1e-4) or N == 0:
        return out, {"applied": False, "micro_frizz_mm": 0.0, "flyaway_count": 0}

    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, P, dtype=np.float32)
    tie_u = float(tie_point_idx) / float(max(P - 1, 1))

    env_mid = np.clip((s - tie_u * 0.95) / max(1.0 - tie_u * 0.95, 1e-3), 0.0, 1.0)
    env_tip = env_mid ** 1.30
    root_pin = np.clip(s / max(tie_u * 0.65, 0.08), 0.0, 1.0) ** 1.8

    # Local orthonormal frames per strand
    tang = np.empty_like(out)
    tang[:, 1:-1, :] = out[:, 2:, :] - out[:, :-2, :]
    tang[:, 0, :] = out[:, 1, :] - out[:, 0, :]
    tang[:, -1, :] = out[:, -1, :] - out[:, -2, :]
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-6

    ref_v = np.array([0.0, 1.0, 0.0], dtype=np.float32)[None, None, :]
    b1 = np.cross(tang, ref_v)
    b1_n = np.linalg.norm(b1, axis=-1, keepdims=True)
    alt = np.cross(tang, np.array([1.0, 0.0, 0.0], dtype=np.float32)[None, None, :])
    b1 = np.where(b1_n < 1e-3, alt, b1)
    b1 /= np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-6
    b2 = np.cross(tang, b1)
    b2 /= np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-6

    # Tier 1: Sub-millimeter MetaHuman micro-frizz (preserves silky specular sheen!)
    f0 = float(np.clip(g.frizz_frequency, 2.0, 7.5))
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(N, 1)).astype(np.float32)
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(N, 1)).astype(np.float32)
    f1 = f0 * rng.uniform(0.82, 1.18, size=(N, 1)).astype(np.float32)
    f2 = (f0 * 1.65) * rng.uniform(0.85, 1.15, size=(N, 1)).astype(np.float32)
    d1 = 0.72 * np.sin(s[None, :] * (2.0 * math.pi) * f1 + ph1) + 0.28 * np.sin(s[None, :] * (2.0 * math.pi) * f2 + ph2)
    d2 = 0.72 * np.cos(s[None, :] * (2.0 * math.pi) * f1 + ph1) + 0.28 * np.cos(s[None, :] * (2.0 * math.pi) * f2 + ph2)
    kink_m = (float(g.micro_frizz_mm) * 0.001) * rng.uniform(0.65, 1.35, size=(N, 1)).astype(np.float32)
    out += b1 * (d1 * kink_m * env_tip[None, :] * root_pin[None, :])[:, :, None]
    out += b2 * (d2 * kink_m * env_tip[None, :] * root_pin[None, :])[:, :, None]

    # Tier 2: Subtle sub-clump fiber weave tapering cleanly into V-tips
    if g.sub_clump_spread_mm > 1e-4:
        tip_taper = 1.0 - 0.52 * (np.clip((s - 0.62) / 0.38, 0.0, 1.0) ** 1.4)
        sub_m = (float(g.sub_clump_spread_mm) * 0.001) * ((env_mid ** 1.15) * tip_taper)[None, :, None] * root_pin[None, :, None]
        sub_dir = rng.normal(0.0, 0.70, size=(N, 1, 2)).astype(np.float32)
        weave = np.sin(s[None, :] * math.pi * rng.uniform(0.9, 1.7, size=(N, 1)).astype(np.float32) + ph1)
        out += (b1 * sub_dir[:, :, 0:1] + b2 * sub_dir[:, :, 1:2]) * sub_m * (0.50 + 0.50 * weave[:, :, None])

    # Tier 3: Crisp backlit outer-shell halo flyaways (normalized shell bias so exact `flyaway_ratio` is achieved!)
    r_uv = np.linalg.norm(uv_local, axis=-1)
    shell_bias = np.clip((r_uv - 0.35) / 0.65, 0.15, 2.20)
    shell_bias = shell_bias / max(float(shell_bias.mean()), 1e-4)
    is_fly = rng.random(N) < np.clip(float(g.flyaway_ratio) * shell_bias, 0.0, 0.20)
    n_fly = int(is_fly.sum())

    if n_fly > 0:
        fly_idx = np.where(is_fly)[0]
        arch_halo = np.sin(math.pi * np.clip((s - tie_u * 0.72) / max(1.0 - tie_u * 0.72, 0.15), 0.0, 1.0))
        fly_env = (arch_halo * 0.52 + (env_mid ** 1.10) * 0.80) * root_pin
        fly_amp = rng.uniform(0.55, 1.28, size=(n_fly, 1)).astype(np.float32) * (float(g.flyaway_amp_mm) * 0.001)
        fly_f = rng.uniform(0.95, 1.90, size=(n_fly, 1)).astype(np.float32)
        fp1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_fly, 1)).astype(np.float32)
        fw1 = np.sin(s[None, :] * 2.0 * math.pi * fly_f + fp1)
        fw2 = np.cos(s[None, :] * 2.0 * math.pi * fly_f + fp1)
        out_bias = rng.uniform(0.32, 0.82, size=(n_fly, 1)).astype(np.float32)
        out[fly_idx] += (
            b1[fly_idx] * ((fw1 * 0.62 + out_bias * np.sign(uv_local[fly_idx, 0:1] + 1e-4)) * fly_amp * fly_env[None, :])[:, :, None]
            + b2[fly_idx] * ((fw2 * 0.62 + out_bias * np.sign(uv_local[fly_idx, 1:2] + 1e-4)) * fly_amp * fly_env[None, :])[:, :, None]
        )

    return out, {
        "applied": True,
        "micro_frizz_mm": round(float(g.micro_frizz_mm), 4),
        "sub_clump_spread_mm": round(float(g.sub_clump_spread_mm), 4),
        "flyaway_count": n_fly,
        "flyaway_fraction": round(float(n_fly) / float(max(N, 1)), 4),
        "flyaway_amp_mm": round(float(g.flyaway_amp_mm), 3),
    }


def build_hair_wrap_collar(
    tie_center: np.ndarray,
    tie_axis: np.ndarray,
    tie_radius_m: float,
    n_wrap: int = 240,
    pts_per_strand: int = 12,
) -> np.ndarray:
    """Create a realistic hair-wrapped ponytail band snugly encircling the physical elastic tie ring."""
    rng = np.random.default_rng(2027)
    t_ax = tie_axis / (np.linalg.norm(tie_axis) + 1e-8)
    up0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(t_ax, up0))) > 0.92:
        up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    bx = np.cross(up0, t_ax)
    bx /= np.linalg.norm(bx) + 1e-8
    by = np.cross(t_ax, bx)
    by /= np.linalg.norm(by) + 1e-8

    r_wrap = max(0.0095, min(0.0165, float(tie_radius_m) + 0.0014))
    center = tie_center + t_ax * 0.0015
    curves = np.empty((n_wrap, pts_per_strand, 3), dtype=np.float32)
    u = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    for i in range(n_wrap):
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        turns = rng.uniform(1.15, 1.48)
        ax_span = rng.uniform(-0.0072, 0.0072)
        ax_tilt = rng.uniform(-0.0020, 0.0020)
        rad_i = r_wrap + rng.uniform(-0.0005, 0.0014)
        ang = phi0 + u * (2.0 * math.pi * turns)
        ax_p = ax_span + u * ax_tilt
        rip = np.sin(u * 6.0 * math.pi + phi0) * 0.00035
        curves[i] = (
            center[None, :]
            + t_ax[None, :] * ax_p[:, None]
            + (bx[None, :] * np.cos(ang)[:, None] + by[None, :] * np.sin(ang)[:, None]) * (rad_i + rip[:, None])
        )
    return curves


def build_crown_baby_wisps(
    roots_posed: np.ndarray,
    tie_center: np.ndarray,
    n_wisps: int = 140,
    pts_per_strand: int = 10,
    frizz_scale: float = 0.55,
) -> np.ndarray:
    """Delicate backlit baby wisps transitioning organically from scalp roots toward the hair tie."""
    if n_wisps <= 0 or len(roots_posed) < 20:
        return np.zeros((0, pts_per_strand, 3), dtype=np.float32)
    rng = np.random.default_rng(3031)
    pick = rng.choice(len(roots_posed), size=n_wisps, replace=True)
    r0 = roots_posed[pick]
    u = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    curves = np.empty((n_wisps, pts_per_strand, 3), dtype=np.float32)
    for i in range(n_wisps):
        to_a = tie_center - r0[i]
        d = float(np.linalg.norm(to_a)) + 1e-6
        t_dir = to_a / d
        w_len = min(d * rng.uniform(0.75, 1.38), 0.060)
        peel = rng.normal(0.0, 0.0055 * (0.4 + 0.7 * frizz_scale), size=3).astype(np.float32)
        peel[2] = abs(peel[2]) * 0.75 + 0.0035
        ph = rng.uniform(0.0, 2.0 * math.pi)
        curl = rng.uniform(0.0012, 0.0032) * (0.4 + 0.7 * frizz_scale)
        pts = r0[i][None, :] + t_dir[None, :] * (u[:, None] * w_len) + peel[None, :] * (u[:, None] ** 1.4)
        pts[:, 0] += np.sin(u * 3.0 * math.pi + ph) * curl * (u ** 1.2)
        pts[:, 2] += np.cos(u * 2.5 * math.pi + ph) * curl * 0.6 * (u ** 1.2)
        curves[i] = pts
    return curves
