"""Digital Salon Agentic Conversational Copilot ("Tony Sensei") & Automated Multi-View Refinement Engine.

Combines:
  1. Stateful natural-language salon conversation (`chat(...)`) translating stylist requests into
     exact Digital Salon physics (`EdgeK`, `BendK`, `TorsionK`, `GravityK`, `Wind`, `FLIP/PIC`, `SDF`)
     and grooming operations (`Unbun`, `Tie`, `Perm`, `Cut/Layer`, `Comb`, `Frizz`).
  2. Calibrated 4-view (`front`, `back`, `left`, `right`) Vision Critic measuring silhouette IoU,
     centroid/arch/tip/posterior pixel errors, Gabor orientation alignment, and reference frizz.
  3. Automated Multi-View Stylist <-> Tony Sensei Conversation Loop starting strictly from the
     reverted MetaHuman `top_bun` baseline and iteratively refining with real CUDA physics!
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from engines.im2haircut_metahuman.i2h_metahuman.gabor_orientation import GaborFilter
from engines.im2haircut_metahuman.i2h_metahuman.hairstyle_researcher import measure_true_metahuman_groom_stats
from engines.im2haircut_metahuman.i2h_metahuman.hybrid_hair_solver import (
    _compute_blender_f_px,
    _extract_variable_curves,
    _project_points_aspect,
    _render_soft_strands_rect,
    analyze_delta_reference_image,
)
from engines.im2haircut_metahuman.i2h_metahuman.multiview_reference import (
    CANONICAL_VIEWS,
    load_multiview_spec,
    save_multiview_reference_sheet,
)

from .groom_tools import (
    DigitalSalonGroomParams,
    apply_comb_and_sweep,
    apply_cut_and_layer,
    apply_frizz_and_flyaways,
    apply_perm_waves,
    build_crown_baby_wisps,
    build_hair_wrap_collar,
    build_strand_hierarchy,
    unbun_to_physical_ponytail,
)
from .physics_solver import DigitalSalonPhysicsSolver, DigitalSalonSimParams, VolumetricMeshSDF


class DigitalSalonCopilotSession:
    """Stateful Digital Salon Physics & Conversational Fine-Control Session anchored to MetaHuman `top_bun`."""

    def __init__(
        self,
        base_groom_npz: Path,
        component_labels_npz: Path,
        component_manifest_json: Path,
        metahuman_npz: Path,
        out_dir: Path,
        selected_components: list[str] | None = None,
        multiview_dir: Path | None = None,
        reference_image: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.base_groom_npz = Path(base_groom_npz)
        self.component_labels_npz = Path(component_labels_npz)
        self.component_manifest_json = Path(component_manifest_json)
        self.metahuman_npz = Path(metahuman_npz)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.selected_components = selected_components or ["top_bun"]
        self.multiview_dir = Path(multiview_dir) if multiview_dir else None
        self.reference_image = Path(reference_image) if reference_image else None
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load untouched baseline MetaHuman groom & component labels
        g_data = dict(np.load(self.base_groom_npz))
        c_data = np.load(self.component_labels_npz)
        self.c_manifest = json.loads(self.component_manifest_json.read_text(encoding="utf-8"))
        self.mh_data = dict(np.load(self.metahuman_npz))

        self.pts_xyz = g_data["pts_xyz"].astype(np.float32)
        self.starts = g_data["starts"].astype(np.int32)
        self.lens = g_data["lens"].astype(np.int32)
        self.gids = g_data["groom_group_id"].astype(np.int32)
        self.guides = g_data["groom_guide"].astype(np.int32)
        self.groom_ids = g_data["groom_id"].astype(np.int32)
        self.comp_ids = c_data["component_ids"].astype(np.int32)
        self.surf_uv = g_data["surface_uv_coordinate"].astype(np.float32) if "surface_uv_coordinate" in g_data else None

        name_to_id = {c["name"]: int(c["component_id"]) for c in self.c_manifest["components"]}
        sel_ids = [name_to_id[n] for n in self.selected_components if n in name_to_id]
        if not sel_ids:
            raise ValueError(f"Components {self.selected_components} not found (available: {list(name_to_id.keys())})")

        self.sel_mask = np.isin(self.comp_ids, sel_ids)
        self.keep_mask = ~self.sel_mask

        # Exact Rest <-> Posed Procrustes transform
        self.R_rp = self.mh_data.get("R_rest_to_posed", np.eye(3, dtype=np.float32)).astype(np.float32)
        self.t_rp = self.mh_data.get("t_rest_to_posed", np.zeros(3, dtype=np.float32)).astype(np.float32)
        self.R_pr = self.R_rp.T

        # Extract untouched baseline curves verbatim
        self.kept_pts, self.kept_starts, self.kept_lens = _extract_variable_curves(
            self.pts_xyz, self.starts, self.lens, self.keep_mask
        )
        self.kept_gids = self.gids[self.keep_mask]
        self.kept_guides = self.guides[self.keep_mask]
        self.kept_groom_ids = self.groom_ids[self.keep_mask]
        self.kept_comp_ids = self.comp_ids[self.keep_mask]
        self.kept_uv = (
            self.surf_uv[self.keep_mask]
            if self.surf_uv is not None
            else np.zeros((len(self.kept_starts), 2), dtype=np.float32)
        )
        self.kept_posed_pts = self.rest_to_posed(self.kept_pts) if len(self.kept_pts) > 0 else np.zeros((0, 3), np.float32)

        # Extract original `top_bun` scalp roots in POSED space (our physical starting anchor!)
        rem_ren_idx = np.where(self.sel_mask & (self.guides == 0))[0]
        if len(rem_ren_idx) < 50:
            rem_ren_idx = np.where(self.sel_mask)[0]
        self.rem_roots_rest = self.pts_xyz[self.starts[rem_ren_idx]].astype(np.float32)
        self.rem_roots_posed = self.rest_to_posed(self.rem_roots_rest)
        self.root_ctr_posed = self.rem_roots_posed.mean(axis=0).astype(np.float32)

        # Measure true MetaHuman baseline micro-frizz (3rd-order discrete diff) & point budget
        self.groom_stats = measure_true_metahuman_groom_stats(
            self.pts_xyz, self.starts, self.lens, self.keep_mask, self.sel_mask
        )

        # Build true 3D volumetric Head + Ear + Neck + Shoulder SDF on GPU once!
        self.sdf = VolumetricMeshSDF(self.mh_data, device=self.device, grid_res=68)

        # Load or initialize stateful Digital Salon physics + groom parameters & conversation log
        self.sim_params = DigitalSalonSimParams()
        self.groom_params = DigitalSalonGroomParams()
        self.conversation_log: list[dict[str, Any]] = []
        self.solver = DigitalSalonPhysicsSolver(self.sdf, self.sim_params, device=self.device)
        self._hierarchy: dict[str, np.ndarray] | None = None
        self._last_tie_meta: dict[str, Any] | None = None
        self._last_dense_posed: np.ndarray | None = None
        self._last_phys_stats: dict[str, Any] = {}

        # Load 4-view reference analyses if provided
        self.view_analyses: dict[str, dict[str, Any]] = {}
        self.view_gpu_targets: list[dict[str, Any]] = []
        self._load_multiview_references()

        # Restore persisted session state if present
        self._load_session_state()

    def rest_to_posed(self, p: np.ndarray) -> np.ndarray:
        return (p @ self.R_rp.T) + self.t_rp[None, :]

    def posed_to_rest(self, p: np.ndarray) -> np.ndarray:
        return (p - self.t_rp[None, :]) @ self.R_pr.T

    def _state_path(self) -> Path:
        return self.out_dir / "session_state.json"

    def _conv_path(self) -> Path:
        return self.out_dir / "conversation_log.json"

    def _load_session_state(self) -> None:
        sp = self._state_path()
        if sp.is_file():
            try:
                st = json.loads(sp.read_text(encoding="utf-8"))
                self.sim_params = DigitalSalonSimParams.from_dict(st.get("sim_params", {}))
                self.groom_params = DigitalSalonGroomParams.from_dict(st.get("groom_params", {}))
                self.solver.params = self.sim_params
            except Exception:
                pass
        cp = self._conv_path()
        if cp.is_file():
            try:
                self.conversation_log = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                self.conversation_log = []

    def _save_session_state(self) -> None:
        self._state_path().write_text(
            json.dumps(
                {
                    "sim_params": self.sim_params.to_dict(),
                    "groom_params": self.groom_params.to_dict(),
                    "last_physics_stats": self._last_phys_stats,
                    "turns": len(self.conversation_log),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._conv_path().write_text(json.dumps(self.conversation_log, indent=2), encoding="utf-8")

        # Also emit human-readable Markdown transcript
        md_lines = ["# Digital Salon Agentic Refinement Transcript (Scene 3.5)\n"]
        for entry in self.conversation_log:
            md_lines.append(f"## Turn {entry.get('turn', '?')} — {entry.get('phase', 'Chat')}")
            md_lines.append(f"- **Stylist:** {entry.get('user_message', '')}")
            md_lines.append(f"- **Tony Sensei (Digital Salon Copilot):** {entry.get('copilot_reply', '')}")
            if entry.get("actions"):
                md_lines.append(f"- **Physics & Grooming Actions:** `{json.dumps(entry['actions'])}`")
            if entry.get("eval_metrics"):
                em = entry["eval_metrics"]
                md_lines.append(
                    f"- **4-View Physics Alignment:** `score={em.get('combined_score', 0):.4f}` | "
                    f"`comp_iou={em.get('mv_comp_iou', 0):.3f}` | `delta_iou={em.get('mv_delta_iou', 0):.3f}` | "
                    f"views=`{em.get('per_view_iou', {})}` | `pen={em.get('penetration_fraction', 0):.5f}`"
                )
            md_lines.append("")
        (self.out_dir / "conversation_transcript.md").write_text("\n".join(md_lines), encoding="utf-8")

    def _load_multiview_references(self) -> None:
        mv_specs = load_multiview_spec(
            multiview_dir=self.multiview_dir,
            front_image=self.reference_image,
        )
        if not mv_specs:
            return
        gabor = GaborFilter().to(self.device).eval()
        for vname in CANONICAL_VIEWS:
            if vname not in mv_specs:
                continue
            vspec = mv_specs[vname]
            va = analyze_delta_reference_image(
                image_path=Path(vspec["image"]),
                mh_data=self.mh_data,
                kept_posed_pts=self.kept_posed_pts,
                device=self.device,
                use_scene_camera=True,
                view_name=vname,
                cam_override=vspec if "R_w2c" in vspec else None,
                gabor_model=gabor,
            )
            self.view_analyses[vname] = va

            W_ref, H_ref = int(va["img_w"]), int(va["img_h"])
            s_opt = 144.0 / float(max(W_ref, H_ref))
            rw = max(64, int(round(W_ref * s_opt)))
            rh = max(64, int(round(H_ref * s_opt)))
            f_px_opt = _compute_blender_f_px(
                float(va["focal_mm"]),
                float(va["sensor_w_mm"]),
                float(va.get("sensor_h_mm", 24.0)),
                str(va.get("sensor_fit", "HORIZONTAL")),
                rw,
                rh,
            )
            dist_out = cv2.distanceTransform((va["hair_mask"] < 0.30).astype(np.uint8), cv2.DIST_L2, 5) / float(max(W_ref, H_ref))
            gt_flow = torch.tensor(
                cv2.resize(va["flow_xy"], (rw, rh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1),
                device=self.device,
            )
            gt_delta_rs = cv2.resize(va["delta_mask"], (rw, rh), interpolation=cv2.INTER_AREA)
            # Compute reference delta bounding stats on the evaluation grid
            dm_bin = gt_delta_rs > 0.35
            if int(dm_bin.sum()) > 15:
                ry, rx = np.where(dm_bin)
                ref_cx, ref_cy = float(rx.mean()), float(ry.mean())
                ref_top, ref_bot = float(np.percentile(ry, 5)), float(np.percentile(ry, 95))
                ref_xmin, ref_xmax = float(np.percentile(rx, 8)), float(np.percentile(rx, 92))
            else:
                ref_cx, ref_cy, ref_top, ref_bot, ref_xmin, ref_xmax = rw * 0.5, rh * 0.5, 0.0, float(rh), 0.0, float(rw)

            z_cam = float(np.linalg.norm(self.root_ctr_posed - va["cam_pos"]))
            m_per_px = z_cam / max(f_px_opt, 1.0)
            self.view_gpu_targets.append(
                {
                    "name": vname,
                    "weight": float(va["view_weight"]),
                    "rw": rw,
                    "rh": rh,
                    "f_px": f_px_opt,
                    "m_per_px": m_per_px,
                    "shift_x": float(va.get("shift_x", 0.0)),
                    "shift_y": float(va.get("shift_y", 0.0)),
                    "R_t": torch.tensor(va["R_w2c"], dtype=torch.float32, device=self.device),
                    "cp_t": torch.tensor(va["cam_pos"], dtype=torch.float32, device=self.device),
                    "gt_hair": torch.tensor(cv2.resize(va["hair_mask"], (rw, rh), interpolation=cv2.INTER_AREA), device=self.device),
                    "gt_kept": torch.tensor(cv2.resize(va["kept_mask"], (rw, rh), interpolation=cv2.INTER_AREA), device=self.device),
                    "gt_delta": torch.tensor(gt_delta_rs, device=self.device),
                    "dist_out": torch.tensor(cv2.resize(dist_out, (rw, rh), interpolation=cv2.INTER_LINEAR), device=self.device),
                    "gt_flow": F.normalize(gt_flow, dim=0, eps=1e-6),
                    "gt_conf": torch.tensor(cv2.resize(va["conf_map"], (rw, rh), interpolation=cv2.INTER_LINEAR), device=self.device),
                    "ref_stats": {
                        "cx": ref_cx,
                        "cy": ref_cy,
                        "top": ref_top,
                        "bot": ref_bot,
                        "xmin": ref_xmin,
                        "xmax": ref_xmax,
                        "width": max(4.0, ref_xmax - ref_xmin),
                        "height": max(4.0, ref_bot - ref_top),
                    },
                }
            )

    def reset_to_bun_baseline(self) -> dict[str, Any]:
        """Reset all Digital Salon parameters & conversation history back to the clean MetaHuman `top_bun` baseline."""
        self.sim_params = DigitalSalonSimParams()
        self.groom_params = DigitalSalonGroomParams()
        self.solver.params = self.sim_params
        self.conversation_log = []
        self._hierarchy = None
        self._last_tie_meta = None
        self._last_dense_posed = None
        self._last_phys_stats = {}
        self._save_session_state()
        return {"ok": True, "status": "reset_to_bun_baseline"}

    def build_and_simulate(
        self,
        sim_steps: int = 24,
        apply_frizz: bool = True,
        reuse_hierarchy: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Generate physical ponytail rest strands from `top_bun` roots and settle them with Digital Salon CUDA physics."""
        g = self.groom_params
        self.sim_params.tie_radius_m = float(g.tie_radius_m)
        self.solver.params = self.sim_params

        # Rebuild hierarchy if strand count or lock-spacing/ribbon/parting topology changed!
        hier_sig = (
            int(g.dense_strands),
            int(g.primary_locks),
            int(g.secondary_locks),
            round(float(g.clump_coherence), 3),
            round(float(g.lock_spacing), 3),
            round(float(g.ribbon_aspect), 3),
            round(float(g.interpolate_ratio), 3),
            round(float(g.parting_impact), 3),
            round(float(g.perm_phase_coherence), 3),
        )
        if (not reuse_hierarchy) or self._hierarchy is None or getattr(self, "_hier_sig", None) != hier_sig:
            self._hierarchy = build_strand_hierarchy(self.rem_roots_posed, self.root_ctr_posed, g)
            self._hier_sig = hier_sig

        rest_strands, tie_meta = unbun_to_physical_ponytail(
            self.rem_roots_posed,
            self.root_ctr_posed,
            g,
            tie_point_idx=int(self.sim_params.tie_point_idx),
            hierarchy=self._hierarchy,
        )
        self._last_tie_meta = tie_meta

        # Load into Digital Salon CUDA Physics Solver (Implicit Edge/Bend/Torsion/GravityK + SDF + FLIP/PIC)
        self.solver.load_strands(
            strands_posed=rest_strands,
            rest_strands_posed=rest_strands,
            tie_center=tie_meta["tie_center"],
            tie_axis=tie_meta["tie_axis"],
            tie_uv=self._hierarchy["uv"],
        )
        phys_stats = self.solver.step(num_steps=max(1, int(sim_steps)))
        sim_posed = self.solver.get_strands_np()

        # Apply MetaHuman-calibrated sub-millimeter frizz + delicate backlit rim-lit flyaways, then clean SDF check
        if apply_frizz:
            sim_posed, frizz_stats = apply_frizz_and_flyaways(
                sim_posed,
                self._hierarchy["uv"],
                g,
                tie_point_idx=int(self.sim_params.tie_point_idx),
            )
            # Final zero-penetration physical collision resolve + root-to-tip inextensibility pass!
            with torch.no_grad():
                p_t = torch.tensor(sim_posed, dtype=torch.float32, device=self.device)
                v_z = torch.zeros_like(p_t)
                p_t, _ = self.sdf.resolve_collisions(
                    p_t, v_z, p_t, dt=self.sim_params.dt,
                    threshold_m=self.sim_params.sdf_threshold_m,
                    friction=self.sim_params.friction,
                    skip_prefix=1,
                )
                sim_posed = p_t.detach().cpu().numpy().astype(np.float32)
            phys_stats["frizz_applied"] = frizz_stats

        self._last_dense_posed = sim_posed
        self._last_phys_stats = phys_stats
        return sim_posed, phys_stats

    @torch.no_grad()
    def evaluate_multiview_alignment(self, strands_posed: np.ndarray) -> dict[str, Any]:
        """Quantitative 4-view (`front`, `back`, `left`, `right`) critic on physics-simulated strands."""
        if not self.view_gpu_targets or len(strands_posed) == 0:
            return {"combined_score": 0.0, "mv_comp_iou": 0.0, "mv_delta_iou": 0.0, "per_view_iou": {}, "per_view_err": {}}

        # Subsample 2048 evenly distributed strands for fast (<20ms) exact GPU silhouette & flow evaluation
        step = max(1, len(strands_posed) // 2048)
        st_t = torch.tensor(strands_posed[::step], dtype=torch.float32, device=self.device)
        w_tot = sum(vt["weight"] for vt in self.view_gpu_targets)

        mv_comp = 0.0
        mv_delta = 0.0
        mv_orient = 0.0
        mv_sdf2d = 0.0
        per_view_iou: dict[str, float] = {}
        per_view_err: dict[str, dict[str, float]] = {}

        for vt in self.view_gpu_targets:
            ren_new, ren_tan, _ = _render_soft_strands_rect(
                st_t, vt["R_t"], vt["cp_t"], vt["f_px"], vt["rw"], vt["rh"],
                sigma_px=1.28, shift_x=vt["shift_x"], shift_y=vt["shift_y"],
            )
            comp_mask = 1.0 - (1.0 - vt["gt_kept"]) * (1.0 - ren_new)
            iou_c = float(((comp_mask * vt["gt_hair"]).sum() / (comp_mask + vt["gt_hair"] - comp_mask * vt["gt_hair"]).sum().clamp(min=1e-4)).item())
            iou_d = float(((ren_new * vt["gt_delta"]).sum() / (ren_new + vt["gt_delta"] - ren_new * vt["gt_delta"]).sum().clamp(min=1e-4)).item())
            l_sdf = float(((ren_new * vt["dist_out"]).mean() * 6.0).item())
            ov_w = torch.clamp(ren_new * vt["gt_delta"], 0.0, 1.0) * (0.25 + 0.75 * vt["gt_conf"])
            dot_t = (ren_tan * vt["gt_flow"]).sum(dim=0)
            ori_align = float((((dot_t * dot_t) * ov_w).sum() / ov_w.sum().clamp(min=1.0)).item())

            vn = vt["weight"] / w_tot
            mv_comp += vn * iou_c
            mv_delta += vn * iou_d
            mv_orient += vn * ori_align
            mv_sdf2d += vn * l_sdf
            per_view_iou[vt["name"]] = round(iou_d, 4)

            # Geometric centroid / arch-top / tip-bottom / posterior-reach errors in meters!
            ren_np = ren_new.detach().cpu().numpy()
            rb = ren_np > 0.35
            rs = vt["ref_stats"]
            mpp = float(vt["m_per_px"])
            if int(rb.sum()) > 15:
                py, px = np.where(rb)
                cur_cx, cur_cy = float(px.mean()), float(py.mean())
                cur_top, cur_bot = float(np.percentile(py, 5)), float(np.percentile(py, 95))
                cur_xmin, cur_xmax = float(np.percentile(px, 8)), float(np.percentile(px, 92))
                cur_w = max(4.0, cur_xmax - cur_xmin)
            else:
                cur_cx, cur_cy, cur_top, cur_bot, cur_xmin, cur_xmax, cur_w = rs["cx"], rs["cy"], rs["top"], rs["bot"], rs["xmin"], rs["xmax"], rs["width"]

            # Posterior reach error (+ means we need MORE +Y posterior reach)
            if vt["name"] == "left":
                post_err_m = (rs["xmax"] - cur_xmax) * mpp
            elif vt["name"] == "right":
                post_err_m = (cur_xmin - rs["xmin"]) * mpp
            else:
                post_err_m = 0.0

            per_view_err[vt["name"]] = {
                "du_m": round((rs["cx"] - cur_cx) * mpp, 4),          # +u right in image
                "dv_m": round((rs["cy"] - cur_cy) * mpp, 4),          # +v down in image
                "top_err_m": round((cur_top - rs["top"]) * mpp, 4),   # + means ref arch is HIGHER (+Z)
                "bot_err_m": round((rs["bot"] - cur_bot) * mpp, 4),   # + means ref tips hang LOWER (-Z / longer)
                "post_err_m": round(post_err_m, 4),                   # + means ref sits further BACK (+Y)
                "width_ratio": round(cur_w / rs["width"], 3),
                "orient_align": round(ori_align, 3),
            }

        # Combined objective score (higher is better!)
        combined = 0.38 * mv_comp + 0.48 * mv_delta + 0.14 * mv_orient - 0.18 * mv_sdf2d
        return {
            "combined_score": round(float(combined), 4),
            "mv_comp_iou": round(float(mv_comp), 4),
            "mv_delta_iou": round(float(mv_delta), 4),
            "mv_orient_align": round(float(mv_orient), 4),
            "mv_sdf2d_penalty": round(float(mv_sdf2d), 4),
            "per_view_iou": per_view_iou,
            "per_view_err": per_view_err,
            "penetration_fraction": float(self._last_phys_stats.get("penetration_fraction", 0.0)),
        }

    def export_metahuman_bundle(self, strands_posed: np.ndarray | None = None) -> dict[str, Any]:
        """Transform physics-settled strands POSED -> REST, snap roots, attach wrap collar + wisps, and save NPZ + 4-view diag."""
        dense_posed = strands_posed if strands_posed is not None else self._last_dense_posed
        if dense_posed is None or self._last_tie_meta is None:
            dense_posed, _ = self.build_and_simulate(sim_steps=24)

        g = self.groom_params
        tm = self._last_tie_meta
        assert tm is not None

        wrap_posed = build_hair_wrap_collar(
            tie_center=tm["tie_center"],
            tie_axis=tm["tie_axis"],
            tie_radius_m=float(g.tie_radius_m),
            n_wrap=int(g.wrap_collar_strands),
            pts_per_strand=int(g.wrap_collar_pts),
        )
        crown_wisps_posed = build_crown_baby_wisps(
            roots_posed=self.rem_roots_posed,
            tie_center=tm["tie_center"],
            n_wisps=int(g.crown_wisp_strands),
            pts_per_strand=10,
            frizz_scale=float(g.micro_frizz_mm) / 0.55 * 0.45,
        )
        g_step = max(1, len(dense_posed) // max(1, int(g.guide_strands)))
        guides_posed = dense_posed[::g_step].copy()

        head_rest_v = self.mh_data["head_v"].astype(np.float32)
        head_rest_n = self.mh_data.get("head_n")
        kd_rest = cKDTree(head_rest_v)

        def _to_rest_snap(arr_posed: np.ndarray, snap_roots: bool) -> np.ndarray:
            if len(arr_posed) == 0:
                return arr_posed
            rest_arr = self.posed_to_rest(arr_posed.reshape(-1, 3)).reshape(arr_posed.shape)
            if snap_roots:
                _, nn_r = kd_rest.query(rest_arr[:, 0, :], k=1)
                snap_p = head_rest_v[nn_r]
                if head_rest_n is not None and len(head_rest_n) == len(head_rest_v):
                    snap_p = snap_p + head_rest_n[nn_r].astype(np.float32) * 0.0003
                delta_root = snap_p - rest_arr[:, 0, :]
                for kp, w_snap in ((0, 1.0), (1, 0.58), (2, 0.22)):
                    if kp < rest_arr.shape[1]:
                        rest_arr[:, kp, :] += delta_root * w_snap
            return rest_arr.astype(np.float32)

        wrap_rest = _to_rest_snap(wrap_posed, snap_roots=False)
        dense_rest = _to_rest_snap(dense_posed, snap_roots=True)
        cwisp_rest = _to_rest_snap(crown_wisps_posed, snap_roots=True)
        guides_rest = _to_rest_snap(guides_posed, snap_roots=True)

        n_wrap, n_dense, n_cwisp, n_guide = len(wrap_rest), len(dense_rest), len(cwisp_rest), len(guides_rest)
        n_kept = len(self.kept_starts)
        n_gen = n_wrap + n_dense + n_cwisp + n_guide

        gen_blocks = [b for b in (wrap_rest, dense_rest, cwisp_rest, guides_rest) if len(b) > 0]
        gen_pts_flat = np.concatenate([b.reshape(-1, 3) for b in gen_blocks], axis=0).astype(np.float32)
        gen_lens = np.concatenate([np.full((len(b),), b.shape[1], dtype=np.int32) for b in gen_blocks], axis=0)

        kept_total_pts = len(self.kept_pts)
        gen_starts = np.empty(n_gen, dtype=np.int32)
        if n_gen > 0:
            gen_starts[0] = kept_total_pts
            if n_gen > 1:
                gen_starts[1:] = kept_total_pts + np.cumsum(gen_lens[:-1], dtype=np.int32)

        merged_pts = np.concatenate([self.kept_pts, gen_pts_flat], axis=0) if kept_total_pts > 0 else gen_pts_flat
        merged_starts = np.concatenate([self.kept_starts, gen_starts], axis=0)
        merged_lens = np.concatenate([self.kept_lens, gen_lens], axis=0)

        gen_gids = np.concatenate(
            [
                np.zeros(n_wrap, dtype=np.int32),
                np.ones(n_dense + n_cwisp + n_guide, dtype=np.int32),
            ]
        )
        gen_guides = np.concatenate(
            [
                np.zeros(n_wrap + n_dense + n_cwisp, dtype=np.int32),
                np.ones(n_guide, dtype=np.int32),
            ]
        )
        max_old_id = int(self.kept_groom_ids.max()) + 1 if len(self.kept_groom_ids) > 0 else 0
        gen_groom_ids = np.arange(max_old_id, max_old_id + n_gen, dtype=np.int32)
        new_comp_id = int(max(c["component_id"] for c in self.c_manifest["components"]) + 1)
        gen_comp_ids = np.full((n_gen,), new_comp_id, dtype=np.int32)

        out_gids = np.concatenate([self.kept_gids, gen_gids], axis=0)
        out_guides = np.concatenate([self.kept_guides, gen_guides], axis=0)
        out_groom_ids = np.concatenate([self.kept_groom_ids, gen_groom_ids], axis=0)
        out_comp_ids = np.concatenate([self.kept_comp_ids, gen_comp_ids], axis=0)
        out_is_gen = np.concatenate([np.zeros(n_kept, dtype=np.int32), np.ones(n_gen, dtype=np.int32)], axis=0)
        out_uv = np.concatenate([self.kept_uv, np.zeros((n_gen, 2), dtype=np.float32)], axis=0)

        np.savez_compressed(
            self.out_dir / "hybrid_strands.npz",
            pts_xyz=merged_pts.astype(np.float32),
            starts=merged_starts.astype(np.int32),
            lens=merged_lens.astype(np.int32),
            groom_group_id=out_gids.astype(np.int32),
            groom_guide=out_guides.astype(np.int32),
            groom_id=out_groom_ids.astype(np.int32),
            groom_component_id=out_comp_ids.astype(np.int32),
            is_generated=out_is_gen.astype(np.int32),
            surface_uv_coordinate=out_uv.astype(np.float32),
        )

        # Render 4-view physics diagnostic overlay sheet (`diag_digital_salon_4view.png`)
        if self.view_analyses:
            rows_imgs: list[np.ndarray] = []
            for vname in CANONICAL_VIEWS:
                if vname not in self.view_analyses:
                    continue
                va = self.view_analyses[vname]
                rgb_d = va["rgb"].copy()
                W_d, H_d = int(va["img_w"]), int(va["img_h"])
                proj_vis = rgb_d.copy()
                for g_curve in guides_posed[::2]:
                    uv_g, _ = _project_points_aspect(
                        g_curve, va["R_w2c"], va["cam_pos"], float(va["focal_mm"]), float(va["sensor_w_mm"]), W_d, H_d,
                        sensor_h_mm=float(va.get("sensor_h_mm", 24.0)),
                        sensor_fit=str(va.get("sensor_fit", "HORIZONTAL")),
                        shift_x=float(va.get("shift_x", 0.0)),
                        shift_y=float(va.get("shift_y", 0.0)),
                    )
                    pi = np.round(uv_g).astype(np.int32)
                    for k in range(len(pi) - 1):
                        p0, p1 = tuple(pi[k]), tuple(pi[k + 1])
                        if 0 <= p0[0] < W_d and 0 <= p0[1] < H_d and 0 <= p1[0] < W_d and 0 <= p1[1] < H_d:
                            cv2.line(proj_vis, p0, p1, (80, 235, 195), 1, cv2.LINE_AA)
                delta_rgb = np.stack(
                    [
                        (va["delta_mask"] * 255).clip(0, 255),
                        (va["kept_mask"] * 210).clip(0, 255),
                        (va["head_mask"] * 110).clip(0, 255),
                    ],
                    axis=-1,
                ).astype(np.uint8)
                row = np.concatenate([rgb_d, delta_rgb, va["strand_map_rgb"], proj_vis], axis=1)
                row_res = cv2.resize(row, (1536, 384), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    row_res,
                    f"DIGITAL SALON PHYSICS | {vname.upper()}",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (110, 245, 200),
                    2,
                    cv2.LINE_AA,
                )
                rows_imgs.append(row_res)
            if rows_imgs:
                Image.fromarray(np.concatenate(rows_imgs, axis=0)).save(self.out_dir / "diag_digital_salon_4view.png")

        eval_m = self.evaluate_multiview_alignment(dense_posed)
        manifest = {
            "bundle_type": "digital_salon_physics_metahuman_groom",
            "engine": "Digital Salon CUDA (Implicit Elastic + Volumetric SDF + FLIP/PIC + Tony Sensei Copilot)",
            "selected_components": self.selected_components,
            "views_used": list(self.view_analyses.keys()),
            "total_curves": int(len(merged_starts)),
            "total_points": int(len(merged_pts)),
            "vs_original_point_ratio": round(float(len(merged_pts)) / max(1, int(self.groom_stats["original_total_points"])), 3),
            "kept_baseline_curves": int(n_kept),
            "generated_curves": int(n_gen),
            "generated_wrap_collar": int(n_wrap),
            "generated_render_tail": int(n_dense),
            "generated_crown_wisps": int(n_cwisp),
            "generated_guides": int(n_guide),
            "tie_center_posed": [round(float(x), 5) for x in tm["tie_center"]],
            "tie_axis_posed": [round(float(x), 5) for x in tm["tie_axis"]],
            "sim_params": self.sim_params.to_dict(),
            "groom_params": self.groom_params.to_dict(),
            "physics_stats": self._last_phys_stats,
            "eval_metrics": eval_m,
            "conversation_turns": len(self.conversation_log),
            "prompt": self.conversation_log[-1]["user_message"] if self.conversation_log else "Digital Salon Physics Groom",
        }
        (self.out_dir / "HybridGroomManifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (self.out_dir / "DigitalSalonManifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._save_session_state()
        return manifest

    def _parse_and_apply_conversational_intent(
        self,
        message: str,
        explicit_overrides: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int, str]:
        """Translate a natural-language stylist message into exact Digital Salon physics & grooming actions."""
        text = (message or "").strip().lower()
        g = self.groom_params
        s = self.sim_params
        actions: dict[str, Any] = {}
        sim_steps = 26
        replies: list[str] = []

        # 1. Digital Salon canonical wind triggers (`README.md` / `Scene.cpp`)
        if any(w in text for w in ("strong wind", "heavy breeze", "gust")):
            s.wind_x, s.wind_y, s.wind_z = -3.8, 1.2, -0.4
            s.gravity_k = max(6.0, s.gravity_k * 0.55)
            actions["wind"] = [s.wind_x, s.wind_y, s.wind_z]
            sim_steps = 36
            replies.append("Added a strong studio breeze and loosened gravity springs so the strands flow dynamically.")
        elif any(w in text for w in ("some wind", "light breeze", "gentle wind", "blow some wind", "add wind")):
            s.wind_x, s.wind_y, s.wind_z = -1.6, 0.5, -0.2
            actions["wind"] = [s.wind_x, s.wind_y, s.wind_z]
            sim_steps = 32
            replies.append("Added a gentle breeze through the Eulerian hair grid.")
        elif "no wind" in text or "stop wind" in text or "calm" in text:
            s.wind_x = s.wind_y = s.wind_z = 0.0
            actions["wind"] = [0.0, 0.0, 0.0]
            replies.append("Calmed the studio wind field back to zero.")

        # 2. Unbun / Ponytail base styling
        if any(w in text for w in ("unbun", "from the bun", "high ponytail", "pull into a ponytail")):
            g.tie_offset_z_m = max(g.tie_offset_z_m, 0.008)
            g.exit_pitch_deg = max(g.exit_pitch_deg, 38.0)
            actions["unbun_high_ponytail"] = True
            replies.append("Uncoiled the MetaHuman top bun through a snug crown elastic band with active gravity and SDF drape.")

        # 3. Tie position & pinch adjustments
        if any(w in text for w in ("tighter tie", "pinch tie", "smaller tie", "snug tie")):
            g.tie_radius_m = float(np.clip(g.tie_radius_m - 0.0014, 0.0082, 0.016))
            actions["tie_radius_m"] = round(g.tie_radius_m, 4)
            replies.append(f"Cinched the elastic hair tie tighter (radius {g.tie_radius_m*1000:.1f} mm).")
        elif any(w in text for w in ("looser tie", "wider tie", "thicker base")):
            g.tie_radius_m = float(np.clip(g.tie_radius_m + 0.0016, 0.0082, 0.017))
            actions["tie_radius_m"] = round(g.tie_radius_m, 4)
            replies.append(f"Loosened the hair tie slightly (radius {g.tie_radius_m*1000:.1f} mm).")

        if any(w in text for w in ("raise tie", "higher tie", "higher crown")):
            g.tie_offset_z_m = float(np.clip(g.tie_offset_z_m + 0.007, -0.015, 0.028))
            actions["tie_offset_z_m"] = round(g.tie_offset_z_m, 4)
            replies.append("Elevated the ponytail tie slightly higher on the crown.")
        elif any(w in text for w in ("lower tie", "drop tie")):
            g.tie_offset_z_m = float(np.clip(g.tie_offset_z_m - 0.007, -0.015, 0.028))
            actions["tie_offset_z_m"] = round(g.tie_offset_z_m, 4)
            replies.append("Lowered the ponytail tie slightly along the crown.")

        # 4. Fountain arch height & posterior clearance (`LEFT` & `RIGHT`)
        if any(w in text for w in ("higher arch", "rounder arch", "more lift", "plumper arch")):
            g.exit_pitch_deg = float(np.clip(g.exit_pitch_deg + 5.0, 15.0, 68.0))
            g.arch_radius_m = float(np.clip(g.arch_radius_m + 0.008, 0.038, 0.105))
            s.arch_gravity_k = float(np.clip(s.arch_gravity_k + 10.0, 15.0, 120.0))
            actions["arch_lift"] = {"pitch": round(g.exit_pitch_deg, 1), "radius": round(g.arch_radius_m, 4)}
            replies.append("Increased the physical crown arch lift and elastica loop radius.")
        elif any(w in text for w in ("flatter arch", "softer arch", "lower arch")):
            g.exit_pitch_deg = float(np.clip(g.exit_pitch_deg - 5.0, 12.0, 68.0))
            g.arch_radius_m = float(np.clip(g.arch_radius_m - 0.007, 0.038, 0.105))
            actions["arch_lower"] = {"pitch": round(g.exit_pitch_deg, 1), "radius": round(g.arch_radius_m, 4)}
            replies.append("Relaxed the crown arch pitch so the hair drops sooner under gravity.")

        if any(w in text for w in ("further back", "more posterior", "more back clearance", "behind head")):
            g.posterior_depth_m = float(np.clip(g.posterior_depth_m + 0.014, 0.060, 0.160))
            g.arch_radius_m = float(np.clip(g.arch_radius_m + 0.006, 0.038, 0.105))
            actions["posterior_depth_m"] = round(g.posterior_depth_m, 4)
            replies.append("Increased posterior arch clearance behind the occiput.")
        elif any(w in text for w in ("closer to head", "less posterior", "pull forward", "closer to neck")):
            g.posterior_depth_m = float(np.clip(g.posterior_depth_m - 0.014, 0.060, 0.160))
            actions["posterior_depth_m"] = round(g.posterior_depth_m, 4)
            replies.append("Brought the ponytail drape slightly closer behind the occiput and nape.")

        # 5. Lateral sweep & fullness (`FRONT` & `BACK`)
        if any(w in text for w in ("viewer left", "character right", "right shoulder", "sweep right")):
            g.sweep_x_m = float(np.clip(g.sweep_x_m - 0.014, -0.135, 0.135))
            g.exit_yaw_deg = float(np.clip(g.exit_yaw_deg - 4.0, -58.0, 58.0))
            actions["sweep_x_m"] = round(g.sweep_x_m, 4)
            replies.append("Combed the ponytail flow further over her right shoulder (viewer-left in front view).")
        elif any(w in text for w in ("viewer right", "character left", "more centered", "less sweep")):
            g.sweep_x_m = float(np.clip(g.sweep_x_m + 0.014, -0.135, 0.135))
            g.exit_yaw_deg = float(np.clip(g.exit_yaw_deg + 4.0, -58.0, 58.0))
            actions["sweep_x_m"] = round(g.sweep_x_m, 4)
            replies.append("Shifted the ponytail drape slightly back toward center.")

        if any(w in text for w in ("fuller", "more volume", "thicker", "voluminous")):
            g.fullness_x_m = float(np.clip(g.fullness_x_m * 1.12, 0.022, 0.068))
            g.fullness_y_m = float(np.clip(g.fullness_y_m * 1.12, 0.022, 0.062))
            s.volume_pressure_scale = float(np.clip(s.volume_pressure_scale + 0.12, 0.1, 1.2))
            actions["volume"] = [round(g.fullness_x_m, 4), round(g.fullness_y_m, 4)]
            replies.append("Boosted FLIP/PIC continuum hair volume pressure and lock fullness.")
        elif any(w in text for w in ("slimmer", "less volume", "sleeker", "thinner")):
            g.fullness_x_m = float(np.clip(g.fullness_x_m * 0.88, 0.022, 0.068))
            g.fullness_y_m = float(np.clip(g.fullness_y_m * 0.88, 0.022, 0.062))
            s.volume_pressure_scale = float(np.clip(s.volume_pressure_scale - 0.10, 0.1, 1.2))
            actions["volume"] = [round(g.fullness_x_m, 4), round(g.fullness_y_m, 4)]
            replies.append("Slimmed the ponytail cross-section for a sleeker silhouette.")

        # 6. Digital Salon `Perm` (S-waves / curls / straighten)
        if any(w in text for w in ("more wav", "stronger wave", "s-wave", "perm", "curlier", "wavy")):
            g.perm_wave_amp_m = float(np.clip(g.perm_wave_amp_m + 0.0035, 0.005, 0.028))
            g.perm_wave_freq = float(np.clip(g.perm_wave_freq + 0.12, 1.2, 3.0))
            s.torsion_k = float(np.clip(s.torsion_k + 15.0, 20.0, 180.0))
            actions["perm"] = {"amp_mm": round(g.perm_wave_amp_m * 1000.0, 1), "freq": round(g.perm_wave_freq, 2)}
            replies.append(f"Applied Digital Salon Perm rest-curvature waves ({g.perm_wave_amp_m*1000:.1f} mm amplitude, {g.perm_wave_freq:.2f} cycles).")
        elif any(w in text for w in ("straighter", "less wav", "smoother waves")):
            g.perm_wave_amp_m = float(np.clip(g.perm_wave_amp_m * 0.72, 0.002, 0.028))
            actions["perm"] = {"amp_mm": round(g.perm_wave_amp_m * 1000.0, 1)}
            replies.append("Relaxed the Perm rest-wave amplitude for straighter flowing locks.")

        # 7. Digital Salon `Cut` & layered feathered V-tips
        if any(w in text for w in ("shorter", "trim", "cut")):
            g.tail_length_m = float(np.clip(g.tail_length_m - 0.022, 0.16, 0.48))
            actions["tail_length_m"] = round(g.tail_length_m, 4)
            replies.append(f"Trimmed the ponytail cleanly to {g.tail_length_m*100:.1f} cm arc length.")
        elif any(w in text for w in ("longer", "grow", "extend")):
            g.tail_length_m = float(np.clip(g.tail_length_m + 0.028, 0.16, 0.48))
            actions["tail_length_m"] = round(g.tail_length_m, 4)
            replies.append(f"Extended the ponytail arc length to {g.tail_length_m*100:.1f} cm.")

        if any(w in text for w in ("feather", "v-tip", "layered", "pointed tip", "taper")):
            g.layer_feather = float(np.clip(g.layer_feather + 0.06, 0.08, 0.40))
            g.tip_taper = float(np.clip(g.tip_taper + 0.05, 0.45, 0.93))
            actions["feather_v_tips"] = {"layer_feather": round(g.layer_feather, 3), "tip_taper": round(g.tip_taper, 3)}
            replies.append("Feathered the outer layers and tapered the lower locks into pointed V-tips.")

        # 8. Digital Salon `HairGen.cpp` Spacing, Thickness, Spiral & `DirNoise`/`GravNoise` Frizz Style
        if any(w in text for w in ("airier", "more spacing", "separated locks", "less clumpy", "fluffier")):
            g.lock_spacing = float(np.clip(g.lock_spacing + 0.16, 0.75, 1.9))
            g.clump_coherence = float(np.clip(g.clump_coherence - 0.08, 0.35, 0.88))
            g.interpolate_ratio = float(np.clip(g.interpolate_ratio + 0.06, 0.05, 0.45))
            g.sub_clump_spread_mm = float(np.clip(g.sub_clump_spread_mm + 0.45, 0.8, 3.5))
            actions["airy_spacing"] = {"lock_spacing": round(g.lock_spacing, 2), "clump_coherence": round(g.clump_coherence, 2)}
            replies.append("Opened up inter-lock spacing, pair-interpolated bridging fibers, and airy ribbon separation.")

        if any(w in text for w in ("finer strands", "thinner strands", "delicate strands")):
            g.hair_thickness_scale = float(np.clip(g.hair_thickness_scale * 0.88, 0.55, 1.45))
            actions["hair_thickness_scale"] = round(g.hair_thickness_scale, 3)
            replies.append(f"Refined generated strand thickness scale to {g.hair_thickness_scale:.2f}x.")
        elif any(w in text for w in ("thicker strands", "coarser strands")):
            g.hair_thickness_scale = float(np.clip(g.hair_thickness_scale * 1.12, 0.55, 1.45))
            actions["hair_thickness_scale"] = round(g.hair_thickness_scale, 3)
            replies.append(f"Increased generated strand thickness scale to {g.hair_thickness_scale:.2f}x.")

        if any(w in text for w in ("less frizz", "smoother", "reduce frizz", "silky")):
            g.micro_frizz_mm = float(np.clip(g.micro_frizz_mm * 0.78, 0.25, 1.4))
            g.grav_noise = float(np.clip(g.grav_noise * 0.75, 0.0003, 0.006))
            actions["frizz_mm"] = round(g.micro_frizz_mm, 3)
            replies.append(f"Polished fiber micro-frizz down to {g.micro_frizz_mm:.2f} mm.")
        elif any(w in text for w in ("more frizz", "flyaway", "wispy", "halo", "textured")):
            g.micro_frizz_mm = float(np.clip(g.micro_frizz_mm + 0.08, 0.35, 1.4))
            g.grav_noise = float(np.clip(g.grav_noise + 0.0005, 0.0005, 0.006))
            g.flyaway_ratio = float(np.clip(g.flyaway_ratio + 0.012, 0.02, 0.12))
            actions["flyaway_ratio"] = round(g.flyaway_ratio, 4)
            replies.append(f"Enhanced Digital Salon GravNoise wandering, wavy flyaways ({g.flyaway_ratio*100:.1f}%), and {g.micro_frizz_mm:.2f} mm micro-frizz.")

        # 9. Gravity / physics settling strength
        if any(w in text for w in ("heavier gravity", "more gravity", "softer drape", "relax physics")):
            s.gravity_k = float(np.clip(s.gravity_k * 0.78, 6.0, 60.0))
            s.bend_k = float(np.clip(s.bend_k * 0.85, 40.0, 260.0))
            sim_steps = 36
            actions["physics_relax"] = {"gravity_k": round(s.gravity_k, 1), "bend_k": round(s.bend_k, 1)}
            replies.append("Relaxed biphasic stiffness so real gravity drapes the strands more naturally over the shoulder.")
        elif any(w in text for w in ("stiffer", "hold shape", "stronger spring")):
            s.gravity_k = float(np.clip(s.gravity_k * 1.25, 6.0, 80.0))
            s.bend_k = float(np.clip(s.bend_k * 1.20, 40.0, 260.0))
            actions["physics_stiffen"] = {"gravity_k": round(s.gravity_k, 1), "bend_k": round(s.bend_k, 1)}
            replies.append("Increased elastic bending and rest-shape memory springs.")

        m_steps = re.search(r"(\d+)\s*(?:physics\s*)?steps?", text)
        if m_steps:
            sim_steps = int(np.clip(int(m_steps.group(1)), 4, 120))
            actions["sim_steps"] = sim_steps

        # 10. Apply any explicit numeric parameter overrides (`key=value` in prompt OR dict!)
        for m in re.finditer(r"([a-z_]+)\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)", text):
            k, v = m.group(1), float(m.group(2))
            if hasattr(g, k):
                setattr(g, k, type(getattr(g, k))(v))
                actions[k] = getattr(g, k)
            elif hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
                actions[k] = getattr(s, k)

        if explicit_overrides:
            for k, v in explicit_overrides.items():
                if v is None:
                    continue
                if hasattr(g, k):
                    setattr(g, k, type(getattr(g, k))(v))
                    actions[k] = getattr(g, k)
                elif hasattr(s, k):
                    setattr(s, k, type(getattr(s, k))(v))
                    actions[k] = getattr(s, k)

        if not replies:
            replies.append("Updated Digital Salon parameters and settled the hair through the CUDA implicit + FLIP/PIC + SDF physics solver.")

        return actions, sim_steps, " ".join(replies)

    def chat(
        self,
        user_message: str,
        explicit_overrides: dict[str, Any] | None = None,
        phase: str = "Interactive Stylist Chat",
        export_bundle: bool = True,
    ) -> dict[str, Any]:
        """Execute one stateful conversational turn with Tony Sensei (Digital Salon Copilot)."""
        actions, sim_steps, reply = self._parse_and_apply_conversational_intent(user_message, explicit_overrides)
        strands_posed, phys_stats = self.build_and_simulate(sim_steps=sim_steps, apply_frizz=True, reuse_hierarchy=True)
        eval_m = self.evaluate_multiview_alignment(strands_posed)

        turn_num = len(self.conversation_log) + 1
        entry = {
            "turn": turn_num,
            "phase": phase,
            "user_message": user_message,
            "copilot_reply": reply,
            "actions": actions,
            "sim_steps": sim_steps,
            "physics_stats": phys_stats,
            "eval_metrics": eval_m,
            "groom_snapshot": self.groom_params.to_dict(),
            "sim_snapshot": self.sim_params.to_dict(),
        }
        self.conversation_log.append(entry)

        manifest = self.export_metahuman_bundle(strands_posed) if export_bundle else None
        if not export_bundle:
            self._save_session_state()

        print(
            f"  [Digital Salon Turn {turn_num:02d} | {phase}] "
            f"score={eval_m['combined_score']:.4f} comp={eval_m['mv_comp_iou']:.3f} delta={eval_m['mv_delta_iou']:.3f} "
            f"views={eval_m['per_view_iou']} pen={eval_m['penetration_fraction']:.5f}"
        )
        return {
            "turn": turn_num,
            "copilot_reply": reply,
            "actions": actions,
            "physics_stats": phys_stats,
            "eval_metrics": eval_m,
            "manifest": manifest,
        }

    def run_automated_multiview_conversation(
        self,
        max_turns: int = 7,
        reset_from_bun: bool = True,
    ) -> dict[str, Any]:
        """Run an autonomous multi-turn Stylist Agent <-> Tony Sensei conversation starting from the hair bun baseline!

        Each turn inspects all 4 calibrated reference views (`front`, `back`, `left`, `right`),
        formulates a physically grounded natural-language salon instruction, executes the CUDA
        implicit + FLIP/PIC + Volumetric SDF physics solver, and keeps strictly improving refinements!
        """
        if reset_from_bun:
            self.reset_to_bun_baseline()

        if not self.view_analyses:
            raise RuntimeError("No multi-view reference images found; pass --multiview_dir pointing to multiview_refs.")

        # Calibrate reference frizz target directly from the 4-view references + MetaHuman baseline
        ref_frizz_avg = float(np.mean([va["frizz_metrics"]["frizz_score"] for va in self.view_analyses.values()]))
        mh_med_mm = float(self.groom_stats.get("true_micro_frizz_med_mm", 0.43))
        cal_frizz_mm = float(np.clip((0.55 * 0.54 + 0.45 * mh_med_mm) * np.clip(0.78 + 0.72 * ref_frizz_avg, 0.85, 1.20), 0.38, 0.72))
        cal_flyaway = float(np.clip(0.044 * np.clip(0.78 + 0.72 * ref_frizz_avg, 0.85, 1.20), 0.032, 0.058))

        # --- TURN 1: Unbun MetaHuman `top_bun` & establish physical elastic tie + gravity drape ---
        t1 = self.chat(
            "Start fresh from the MetaHuman top bun: uncoil the bun roots through a snug crown elastic hair tie into a high natural wavy ponytail draping over her right shoulder, and settle with gravity, FLIP/PIC hair volume, and head/shoulder SDF collision.",
            explicit_overrides={
                "tie_offset_x_m": -0.014,
                "tie_offset_y_m": 0.026,
                "tie_offset_z_m": 0.008,
                "tie_radius_m": 0.0108,
                "exit_pitch_deg": 42.0,
                "exit_yaw_deg": -24.0,
                "arch_radius_m": 0.068,
                "sweep_x_m": -0.066,
                "posterior_depth_m": 0.104,
                "tail_length_m": 0.255,
                "fullness_x_m": 0.045,
                "fullness_y_m": 0.040,
                "perm_wave_amp_m": 0.0155,
                "perm_wave_freq": 1.85,
                "micro_frizz_mm": cal_frizz_mm,
                "flyaway_ratio": cal_flyaway,
            },
            phase="Turn 1: Unbun & Physical Tie Initialization",
            export_bundle=False,
        )
        best_score = t1["eval_metrics"]["combined_score"]
        best_g = DigitalSalonGroomParams.from_dict(self.groom_params.to_dict())
        best_s = DigitalSalonSimParams.from_dict(self.sim_params.to_dict())

        def _try_turn(phase_name: str, prompt: str, overrides: dict[str, Any]) -> dict[str, Any]:
            nonlocal best_score, best_g, best_s
            prev_g = DigitalSalonGroomParams.from_dict(self.groom_params.to_dict())
            prev_s = DigitalSalonSimParams.from_dict(self.sim_params.to_dict())
            res = self.chat(prompt, explicit_overrides=overrides, phase=phase_name, export_bundle=False)
            sc = res["eval_metrics"]["combined_score"]
            if sc >= best_score - 0.003:
                if sc > best_score:
                    best_score = sc
                    best_g = DigitalSalonGroomParams.from_dict(self.groom_params.to_dict())
                    best_s = DigitalSalonSimParams.from_dict(self.sim_params.to_dict())
            else:
                # Damped half-step fallback so conversational physics refinement never degrades alignment!
                half_ov: dict[str, Any] = {}
                for k, v in overrides.items():
                    if hasattr(prev_g, k) and isinstance(v, (int, float)):
                        old_v = getattr(prev_g, k)
                        half_ov[k] = type(old_v)(0.5 * (float(old_v) + float(v)))
                    elif hasattr(prev_s, k) and isinstance(v, (int, float)):
                        old_v = getattr(prev_s, k)
                        half_ov[k] = type(old_v)(0.5 * (float(old_v) + float(v)))
                self.groom_params = prev_g
                self.sim_params = prev_s
                if half_ov:
                    res2 = self.chat(
                        f"Damped micro-adjustment for {phase_name} to preserve multi-view equilibrium.",
                        explicit_overrides=half_ov,
                        phase=f"{phase_name} (Damped)",
                        export_bundle=False,
                    )
                    if res2["eval_metrics"]["combined_score"] > best_score:
                        best_score = res2["eval_metrics"]["combined_score"]
                        best_g = DigitalSalonGroomParams.from_dict(self.groom_params.to_dict())
                        best_s = DigitalSalonSimParams.from_dict(self.sim_params.to_dict())
                        return res2
                self.groom_params = DigitalSalonGroomParams.from_dict(best_g.to_dict())
                self.sim_params = DigitalSalonSimParams.from_dict(best_s.to_dict())
            return res

        # --- TURN 2: Multi-View Tie Position, Arch Height & Posterior Clearance (`LEFT` + `RIGHT`) ---
        err = t1["eval_metrics"]["per_view_err"]
        e_l, e_r = err.get("left", {}), err.get("right", {})
        post_delta = 0.5 * (e_l.get("post_err_m", 0.0) + e_r.get("post_err_m", 0.0))
        top_delta = 0.5 * (e_l.get("top_err_m", 0.0) + e_r.get("top_err_m", 0.0))
        new_post = float(np.clip(self.groom_params.posterior_depth_m + np.clip(post_delta * 0.65, -0.025, 0.025), 0.075, 0.140))
        new_arch_r = float(np.clip(self.groom_params.arch_radius_m + np.clip(post_delta * 0.40 + top_delta * 0.35, -0.015, 0.018), 0.048, 0.092))
        new_pitch = float(np.clip(self.groom_params.exit_pitch_deg + np.clip(top_delta * 420.0, -10.0, 12.0), 22.0, 58.0))
        new_tie_z = float(np.clip(self.groom_params.tie_offset_z_m + np.clip(top_delta * 0.25, -0.006, 0.008), 0.002, 0.020))
        t2 = _try_turn(
            "Turn 2: Crown Arch & Side-Profile Clearance",
            f"Left/right profile critique shows posterior delta {post_delta*100:+.1f} cm and arch crest delta {top_delta*100:+.1f} cm. Adjust the crown tie elevation, elastica arch radius, and exit pitch so the fountain loop arches cleanly behind the skull in both side profiles.",
            {
                "posterior_depth_m": new_post,
                "arch_radius_m": new_arch_r,
                "exit_pitch_deg": new_pitch,
                "tie_offset_z_m": new_tie_z,
                "arch_gravity_k": float(np.clip(self.sim_params.arch_gravity_k + (8.0 if top_delta > 0.005 else -4.0), 30.0, 85.0)),
            },
        )

        # --- TURN 3: Lateral Shoulder Sweep & Silhouette Fullness (`FRONT` + `BACK`) ---
        err2 = t2["eval_metrics"]["per_view_err"]
        e_f, e_b = err2.get("front", {}), err2.get("back", {})
        # In FRONT view: +u is +X; in BACK view: +u is -X!
        dx_f = e_f.get("du_m", 0.0)
        dx_b = -e_b.get("du_m", 0.0)
        dx_avg = 0.75 * dx_f + 0.25 * dx_b
        w_ratio = 0.5 * (e_f.get("width_ratio", 1.0) + e_b.get("width_ratio", 1.0))
        new_sweep_x = float(np.clip(self.groom_params.sweep_x_m + np.clip(dx_avg * 0.72, -0.030, 0.030), -0.115, -0.025))
        new_yaw = float(np.clip(self.groom_params.exit_yaw_deg + np.clip(dx_avg * 360.0, -12.0, 12.0), -46.0, -10.0))
        vol_scale = float(np.clip(1.0 / max(w_ratio, 0.55), 0.85, 1.20))
        new_fx = float(np.clip(self.groom_params.fullness_x_m * (0.55 + 0.45 * vol_scale), 0.034, 0.060))
        new_fy = float(np.clip(self.groom_params.fullness_y_m * (0.55 + 0.45 * vol_scale), 0.030, 0.054))
        t3 = _try_turn(
            "Turn 3: Front/Back Lateral Sweep & Volume",
            f"Front/back critique shows lateral offset {dx_avg*100:+.1f} cm and width ratio {w_ratio:.2f}. Comb the ponytail sweep naturally over her right shoulder and balance FLIP/PIC volume fullness across front and back views.",
            {
                "sweep_x_m": new_sweep_x,
                "exit_yaw_deg": new_yaw,
                "fullness_x_m": new_fx,
                "fullness_y_m": new_fy,
                "volume_pressure_scale": float(np.clip(0.45 * vol_scale, 0.30, 0.75)),
            },
        )

        # --- TURN 4: Digital Salon `Cut` & Shoulder-Kissing Feathered V-Tips (ALL 4 VIEWS) ---
        err3 = t3["eval_metrics"]["per_view_err"]
        bot_deltas = [err3[v]["bot_err_m"] for v in ("front", "back", "left", "right") if v in err3]
        bot_avg = float(np.mean(bot_deltas)) if bot_deltas else 0.0
        new_len = float(np.clip(self.groom_params.tail_length_m + np.clip(bot_avg * 0.85, -0.05, 0.08), 0.22, 0.44))
        t4 = _try_turn(
            "Turn 4: Physical Cut & Layered V-Tip Feathering",
            f"4-view tip height delta is {bot_avg*100:+.1f} cm. Trim the ponytail to {new_len*100:.1f} cm arc length with layered outer feathering and tapered V-tips kissing the shoulder neckline.",
            {
                "tail_length_m": new_len,
                "layer_feather": 0.30,
                "tip_taper": 0.86,
            },
        )

        # --- TURN 5: Digital Salon `Perm` Coherent S-Waves & Elastic Bending Relaxation ---
        t5 = _try_turn(
            "Turn 5: Perm Coherent S-Waves & Elastic Drape",
            "Imprint glossy semi-coherent medium S-waves with Digital Salon Perm (17.5 mm amplitude, 1.92 cycles) and balance torsion/bending springs so the waves ripple smoothly from mid-tail into curved tips.",
            {
                "perm_wave_amp_m": 0.0175,
                "perm_wave_freq": 1.92,
                "perm_spiral_ratio": 0.72,
                "perm_phase_coherence": 0.80,
                "bend_k": 125.0,
                "torsion_k": 82.0,
                "gravity_k": 22.0,
            },
        )

        # --- TURN 6: Fine Multi-View Coordinate Polish (Second Vision Critique Pass!) ---
        if max_turns >= 6:
            err5 = t5["eval_metrics"]["per_view_err"]
            p2 = 0.5 * (err5.get("left", {}).get("post_err_m", 0.0) + err5.get("right", {}).get("post_err_m", 0.0))
            dx2 = 0.75 * err5.get("front", {}).get("du_m", 0.0) - 0.25 * err5.get("back", {}).get("du_m", 0.0)
            b2 = float(np.mean([err5[v]["bot_err_m"] for v in ("front", "back", "left", "right") if v in err5]))
            _try_turn(
                "Turn 6: Multi-View Fine Coordinate Micro-Polish",
                f"Fine-tuning residual offsets (lateral {dx2*100:+.1f} cm, posterior {p2*100:+.1f} cm, tip {b2*100:+.1f} cm) and cinching the wrapped hair tie cleanly.",
                {
                    "sweep_x_m": float(np.clip(self.groom_params.sweep_x_m + np.clip(dx2 * 0.55, -0.018, 0.018), -0.115, -0.025)),
                    "posterior_depth_m": float(np.clip(self.groom_params.posterior_depth_m + np.clip(p2 * 0.50, -0.018, 0.018), 0.075, 0.140)),
                    "tail_length_m": float(np.clip(self.groom_params.tail_length_m + np.clip(b2 * 0.60, -0.030, 0.045), 0.22, 0.44)),
                    "tie_radius_m": 0.0106,
                },
            )

        # --- TURN 7: Reference-Calibrated Frizz, Rim-Lit Halo Flyaways & Final Long Physics Settle ---
        self.groom_params = DigitalSalonGroomParams.from_dict(best_g.to_dict())
        self.sim_params = DigitalSalonSimParams.from_dict(best_s.to_dict())
        final_res = self.chat(
            f"Calibrate final MetaHuman micro-frizz ({cal_frizz_mm:.2f} mm) and delicate backlit rim-light flyaways ({cal_flyaway*100:.1f}%) matching the 4-view reference sheet, then run 36 physics steps to reach smooth collision-free equilibrium.",
            explicit_overrides={
                "micro_frizz_mm": cal_frizz_mm,
                "sub_clump_spread_mm": 1.22,
                "flyaway_ratio": cal_flyaway,
                "flyaway_amp_mm": 7.0,
            },
            phase="Turn 7: Reference Frizz Calibration & Final Physics Settle",
            export_bundle=True,
        )

        # Save multi-view reference sheet inside digital_salon output folder too
        frizz_rep = {
            "effective_frizz_level": round(cal_frizz_mm / 0.55 * 0.30, 4),
            "reference_frizz_avg": round(ref_frizz_avg, 4),
            "baseline_frizz_score": round(mh_med_mm / 0.55, 4),
            "effective_flyaway_ratio": round(cal_flyaway, 4),
        }
        save_multiview_reference_sheet(self.view_analyses, frizz_rep, self.out_dir / "multiview_reference_sheet.png")
        return final_res
