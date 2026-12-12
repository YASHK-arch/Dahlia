"""Hairstyle Realism Researcher, MetaHuman Frizz Calibrator & Render-Budget Optimizer (Stage 4B).

Researches the demanded hairstyle from prompt semantics, 4-view reference cues, and the imported
MetaHuman groom's true high-frequency micro-roughness (via 3rd-order discrete differences that
cancel macro head curvature) to determine:
  1. Calibrated biophysical frizz amplitude (sub-millimeter to ~1.5 mm matching real hair!)
  2. Primary -> Secondary -> Tertiary hierarchical MetaHuman clumping hierarchy
  3. Crisp sweeping flyaway ratio (2%–7% instead of fuzzy clouds)
  4. Optimized MetaHuman render budget (strand count & 12–18 control points/curve matching the
     original groom's BVH complexity so Cycles render time stays fast and sharp!)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# Production-calibrated MetaHuman + Cycles biophysical hairstyle priors
HAIRSTYLE_PROFILES: dict[str, dict[str, Any]] = {
    "sleek_high_ponytail": {
        "description": "Brushed, sleek high ponytail with tight sheen, minimal micro-frizz, and rare crisp flyaways.",
        "micro_frizz_mm": 0.36,
        "sub_clump_spread_mm": 1.15,
        "flyaway_ratio": 0.022,
        "flyaway_amp_mm": 4.0,
        "frizz_freq": 3.2,
        "primary_clumps": 18,
        "secondary_clumps": 72,
        "clump_coherence": 0.86,
        "wave_amp_m": 0.009,
        "wave_freq": 1.35,
        "pts_per_strand": 14,
        "recommended_strands": 11500,
    },
    "natural_wavy_ponytail": {
        "description": "Natural brushed brunette/wavy ponytail (e.g. Dahlia): glossy coherent S-wave hierarchical locks, tapered feathered V-tips, subtle MetaHuman micro-frizz (~0.52 mm), and crisp rim-lit halo flyaways (~4.5%).",
        "micro_frizz_mm": 0.56,
        "sub_clump_spread_mm": 1.22,
        "flyaway_ratio": 0.048,
        "flyaway_amp_mm": 7.4,
        "frizz_freq": 3.7,
        "primary_clumps": 20,
        "secondary_clumps": 116,
        "clump_coherence": 0.80,
        "wave_amp_m": 0.0185,
        "wave_freq": 1.95,
        "pts_per_strand": 18,
        "recommended_strands": 12800,
    },
    "messy_textured_ponytail": {
        "description": "Tousled, relaxed messy ponytail with more separated locks, noticeable natural frizz (~1.0 mm), and airy flyaways.",
        "micro_frizz_mm": 1.02,
        "sub_clump_spread_mm": 2.35,
        "flyaway_ratio": 0.062,
        "flyaway_amp_mm": 8.0,
        "frizz_freq": 4.6,
        "primary_clumps": 26,
        "secondary_clumps": 108,
        "clump_coherence": 0.70,
        "wave_amp_m": 0.020,
        "wave_freq": 2.05,
        "pts_per_strand": 18,
        "recommended_strands": 13500,
    },
    "curly_coiled_ponytail": {
        "description": "Defined curly/coiled ponytail requiring higher curve control points (22 pts) and spiral clump waves.",
        "micro_frizz_mm": 1.50,
        "sub_clump_spread_mm": 2.80,
        "flyaway_ratio": 0.075,
        "flyaway_amp_mm": 9.5,
        "frizz_freq": 6.2,
        "primary_clumps": 30,
        "secondary_clumps": 120,
        "clump_coherence": 0.66,
        "wave_amp_m": 0.026,
        "wave_freq": 3.10,
        "pts_per_strand": 22,
        "recommended_strands": 14000,
    },
    "sleek_updo_bun": {
        "description": "Neatly coiled top/occipital bun with tight crown sheen and subtle stray hairs.",
        "micro_frizz_mm": 0.48,
        "sub_clump_spread_mm": 1.25,
        "flyaway_ratio": 0.028,
        "flyaway_amp_mm": 4.5,
        "frizz_freq": 3.5,
        "primary_clumps": 20,
        "secondary_clumps": 72,
        "clump_coherence": 0.84,
        "wave_amp_m": 0.010,
        "wave_freq": 1.50,
        "pts_per_strand": 14,
        "recommended_strands": 12000,
    },
    "soft_layered_cascade": {
        "description": "Loose layered wavy hair draping over shoulders with clean MetaHuman lock definition.",
        "micro_frizz_mm": 0.62,
        "sub_clump_spread_mm": 1.75,
        "flyaway_ratio": 0.040,
        "flyaway_amp_mm": 6.2,
        "frizz_freq": 4.0,
        "primary_clumps": 24,
        "secondary_clumps": 96,
        "clump_coherence": 0.78,
        "wave_amp_m": 0.016,
        "wave_freq": 1.75,
        "pts_per_strand": 16,
        "recommended_strands": 13500,
    },
}


def measure_true_metahuman_groom_stats(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    keep_mask: np.ndarray,
    removed_mask: np.ndarray,
) -> dict[str, Any]:
    """Measure TRUE high-frequency micro-frizz (3rd-difference cancels macro head bend!) & MetaHuman point budget."""
    keep_idx = np.where(keep_mask)[0]
    rem_idx = np.where(removed_mask)[0]

    def _d3_micro_frizz(idx_arr: np.ndarray) -> tuple[float, float]:
        valid = idx_arr[lens[idx_arr] >= 7]
        if len(valid) == 0:
            return 0.50, 1.15
        step = max(1, len(valid) // 2000)
        vals = []
        for ci in valid[::step]:
            s, l = int(starts[ci]), int(lens[ci])
            p = pts_xyz[s : s + l]
            # 3rd-order discrete difference annihilates linear + quadratic macro bend -> isolates TRUE micro-frizz!
            d3 = p[3:] - 3.0 * p[2:-1] + 3.0 * p[1:-2] - p[:-3]
            rms_mm = float(np.sqrt(np.mean(np.sum(d3 * d3, axis=-1)) / 20.0)) * 1000.0
            vals.append(rms_mm)
        return float(np.median(vals)), float(np.percentile(vals, 90))

    med_mm, p90_mm = _d3_micro_frizz(keep_idx)
    kept_curves = int(len(keep_idx))
    kept_pts = int(lens[keep_idx].sum()) if kept_curves > 0 else 0
    rem_curves = int(len(rem_idx))
    rem_pts = int(lens[rem_idx].sum()) if rem_curves > 0 else 0
    orig_total_pts = int(lens.sum())

    return {
        "true_micro_frizz_med_mm": round(med_mm, 4),
        "true_micro_frizz_p90_mm": round(p90_mm, 4),
        "kept_curves": kept_curves,
        "kept_points": kept_pts,
        "removed_curves": rem_curves,
        "removed_points": rem_pts,
        "removed_avg_pts_per_curve": round(float(rem_pts) / max(rem_curves, 1), 2),
        "original_total_points": orig_total_pts,
    }


def classify_demanded_hairstyle(
    prompt: str,
    view_analyses: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Classify the demanded hairstyle archetype from prompt intent + reference image cues."""
    text = (prompt or "").lower()
    if any(w in text for w in ("bun", "chignon", "updo", "knot")) and "ponytail" not in text:
        return "sleek_updo_bun"
    if any(w in text for w in ("loose", "down", "cascade", "bob")) and "ponytail" not in text:
        return "soft_layered_cascade"
    if any(w in text for w in ("curly", "coiled", "afro", "spiral", "tight curl")):
        return "curly_coiled_ponytail"
    if any(w in text for w in ("messy", "tousled", "boho", "wild", "very frizzy", "bedhead")):
        return "messy_textured_ponytail"
    if any(w in text for w in ("sleek", "slick", "glossy straight", "ultra smooth", "straight ponytail")):
        return "sleek_high_ponytail"

    # Default for natural ponytail prompts (cross-check reference image Gabor dispersion!)
    if view_analyses:
        disps = [
            float(va.get("frizz_metrics", {}).get("orientation_dispersion", 0.28))
            for va in view_analyses.values()
        ]
        avg_disp = float(np.mean(disps)) if disps else 0.28
        if avg_disp > 0.48:
            return "messy_textured_ponytail"
        if avg_disp < 0.16:
            return "sleek_high_ponytail"
    return "natural_wavy_ponytail"


def research_hairstyle_profile(
    prompt: str,
    view_analyses: dict[str, dict[str, Any]],
    groom_stats: dict[str, Any],
    cfg: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Synthesize a calibrated hairstyle realism, frizz & MetaHuman render-budget profile."""
    archetype = classify_demanded_hairstyle(prompt, view_analyses)
    prior = dict(HAIRSTYLE_PROFILES[archetype])

    # 1. Calibrate true MetaHuman-matched micro-frizz amplitude (in mm!)
    mh_med_mm = float(groom_stats.get("true_micro_frizz_med_mm", 0.50))
    prior_mm = float(prior["micro_frizz_mm"])

    # Reference image modulation bounded tightly to [0.80 .. 1.25] so image noise never creates cotton-candy frizz!
    ref_scores = [
        float(va.get("frizz_metrics", {}).get("frizz_score", 0.45))
        for va in view_analyses.values()
    ]
    ref_avg = float(np.mean(ref_scores)) if ref_scores else 0.45
    ref_mod = float(np.clip(0.78 + 0.72 * ref_avg, 0.80, 1.25))

    # User frizz_level slider: 0.30 is nominal 1.0x researched realism; 0.0 disables frizz; 1.0 = ~2.2x!
    user_frizz = float(cfg.get("frizz_level", 0.30))
    if cfg.get("auto_research_hairstyle", True) and cfg.get("inherit_reference_frizz", True):
        # Blend researched archetype prior (55%) + measured MetaHuman baseline micro-frizz (45%)!
        base_mm = 0.55 * prior_mm + 0.45 * float(np.clip(mh_med_mm, 0.25, 1.20))
        user_mult = float(np.clip(user_frizz / 0.30, 0.0, 2.5))
        final_micro_frizz_mm = float(np.clip(base_mm * ref_mod * user_mult, 0.0, 2.2))
        final_sub_spread_mm = float(np.clip(prior["sub_clump_spread_mm"] * ref_mod * (0.4 + 0.6 * user_mult), 0.0, 3.6))
        final_flyaway_ratio = float(np.clip(prior["flyaway_ratio"] * ref_mod * min(1.8, 0.25 + 0.75 * user_mult), 0.0, 0.09))
        final_flyaway_amp_mm = float(np.clip(prior["flyaway_amp_mm"] * (0.55 + 0.45 * user_mult), 1.5, 10.5))
        final_frizz_freq = float(prior["frizz_freq"])
    else:
        # Manual frizz control (still physically bounded in millimeters!)
        final_micro_frizz_mm = float(np.clip(user_frizz * 1.8, 0.0, 2.6))
        final_sub_spread_mm = float(np.clip(user_frizz * 4.2, 0.0, 4.5))
        final_flyaway_ratio = float(np.clip(float(cfg.get("flyaway_ratio", 0.035)), 0.0, 0.14))
        final_flyaway_amp_mm = float(np.clip(3.0 + user_frizz * 6.5, 1.5, 11.0))
        final_frizz_freq = float(np.clip(float(cfg.get("frizz_frequency", 3.8)), 2.0, 8.0))

    # 2. MetaHuman Render-Budget Optimization: keep total curve & point count <= original MetaHuman groom!
    opt_budget = bool(cfg.get("optimize_for_render_budget", True))
    req_strands = int(cfg.get("strand_count", prior["recommended_strands"]))
    req_pts = int(cfg.get("pts_per_strand", prior["pts_per_strand"]))

    if opt_budget:
        # Cap generated points cleanly near the removed component's original budget (e.g. ~220k-245k pts -> total ~1.08M!)
        rem_pts = int(groom_stats.get("removed_points", 235000))
        target_gen_pts_budget = max(210000, min(260000, int(rem_pts * 1.08)))
        opt_pts_per_strand = max(12, min(req_pts, int(prior["pts_per_strand"])))
        max_strands_for_budget = max(8500, target_gen_pts_budget // max(opt_pts_per_strand, 1))
        opt_strands = min(req_strands, int(prior["recommended_strands"]), max_strands_for_budget)
        collar_strands = 240
        collar_pts = 12
        wisp_strands = int(round(140 * min(1.3, max(0.0, final_micro_frizz_mm / 0.52))))
        wisp_pts = 10
        guide_strands = 180
    else:
        opt_pts_per_strand = req_pts
        opt_strands = req_strands
        collar_strands = 240
        collar_pts = min(14, req_pts)
        wisp_strands = 160
        wisp_pts = min(12, req_pts)
        guide_strands = 220

    est_gen_pts = (
        opt_strands * opt_pts_per_strand
        + collar_strands * collar_pts
        + wisp_strands * wisp_pts
        + guide_strands * opt_pts_per_strand
    )
    est_total_pts = int(groom_stats.get("kept_points", 0)) + est_gen_pts
    orig_pts = max(1, int(groom_stats.get("original_total_points", est_total_pts)))

    profile = {
        "archetype": archetype,
        "description": prior["description"],
        "auto_researched": bool(cfg.get("auto_research_hairstyle", True)),
        "metahuman_baseline_stats": groom_stats,
        "reference_frizz_avg": round(ref_avg, 4),
        "reference_frizz_modulation": round(ref_mod, 4),
        "calibrated_frizz": {
            "micro_frizz_mm": round(final_micro_frizz_mm, 4),
            "sub_clump_spread_mm": round(final_sub_spread_mm, 4),
            "flyaway_ratio": round(final_flyaway_ratio, 4),
            "flyaway_amp_mm": round(final_flyaway_amp_mm, 3),
            "frizz_freq": round(final_frizz_freq, 2),
        },
        "hierarchical_clumping": {
            "primary_clumps": int(prior["primary_clumps"]),
            "secondary_clumps": int(prior["secondary_clumps"]),
            "clump_coherence": float(prior["clump_coherence"]),
            "wave_amp_m": float(cfg.get("wave_amp", prior["wave_amp_m"])),
            "wave_freq": float(prior["wave_freq"]),
        },
        "render_budget": {
            "optimized": opt_budget,
            "dense_strands": int(opt_strands),
            "pts_per_strand": int(opt_pts_per_strand),
            "collar_strands": int(collar_strands),
            "collar_pts": int(collar_pts),
            "wisp_strands": int(wisp_strands),
            "wisp_pts": int(wisp_pts),
            "guide_strands": int(guide_strands),
            "estimated_generated_points": int(est_gen_pts),
            "estimated_total_points": int(est_total_pts),
            "vs_original_point_ratio": round(float(est_total_pts) / float(orig_pts), 3),
        },
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "HairstyleResearchProfile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
