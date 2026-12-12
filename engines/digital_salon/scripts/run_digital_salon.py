"""CLI entry point for Digital Salon Physics-Based Hair Simulation & Agentic Copilot (RTX CUDA)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from engines.digital_salon.ds_core.copilot_agent import DigitalSalonCopilotSession


def main() -> None:
    ap = argparse.ArgumentParser(description="Digital Salon CUDA Hair Physics & Agentic Copilot Runner")
    ap.add_argument("--mode", choices=["chat", "simulate", "auto_refine", "reset"], required=True)
    ap.add_argument("--base_groom_npz", required=True)
    ap.add_argument("--component_labels_npz", required=True)
    ap.add_argument("--component_manifest", required=True)
    ap.add_argument("--metahuman_npz", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--components", default="top_bun")
    ap.add_argument("--multiview_dir", default="")
    ap.add_argument("--reference_image", default="")
    ap.add_argument("--message", default="")
    ap.add_argument("--sim_steps", type=int, default=28)
    ap.add_argument("--max_turns", type=int, default=7)
    ap.add_argument("--reset_from_bun", action="store_true")
    ap.add_argument("--overrides_json", default="")
    args = ap.parse_args()

    comps = [c.strip() for c in args.components.split(",") if c.strip()]
    overrides = None
    if args.overrides_json:
        p_ov = Path(args.overrides_json)
        raw = p_ov.read_text(encoding="utf-8-sig") if p_ov.is_file() else args.overrides_json
        overrides = json.loads(raw)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DigitalSalon CUDA] mode={args.mode} components={comps} device={dev}")

    session = DigitalSalonCopilotSession(
        base_groom_npz=Path(args.base_groom_npz),
        component_labels_npz=Path(args.component_labels_npz),
        component_manifest_json=Path(args.component_manifest),
        metahuman_npz=Path(args.metahuman_npz),
        out_dir=Path(args.out_dir),
        selected_components=comps,
        multiview_dir=Path(args.multiview_dir) if args.multiview_dir else None,
        reference_image=Path(args.reference_image) if args.reference_image else None,
        device=dev,
    )

    if args.mode == "reset":
        res = session.reset_to_bun_baseline()
        print("[DigitalSalon] Reset complete:", json.dumps(res))
    elif args.mode == "simulate":
        if overrides:
            for k, v in overrides.items():
                if hasattr(session.sim_params, k):
                    setattr(session.sim_params, k, type(getattr(session.sim_params, k))(v))
                elif hasattr(session.groom_params, k):
                    setattr(session.groom_params, k, type(getattr(session.groom_params, k))(v))
        strands, phys = session.build_and_simulate(sim_steps=args.sim_steps, apply_frizz=True)
        man = session.export_metahuman_bundle(strands)
        print(f"[DigitalSalon] Simulated {args.sim_steps} steps -> curves={man['total_curves']:,} pts={man['total_points']:,} score={man['eval_metrics'].get('combined_score', 0):.4f}")
    elif args.mode == "chat":
        res = session.chat(
            user_message=args.message or "Refine ponytail physics and balance drape",
            explicit_overrides=overrides,
            export_bundle=True,
        )
        print(f"[DigitalSalon] Turn {res['turn']} Reply: {res['copilot_reply']}")
        print(f"[DigitalSalon] Eval: {json.dumps(res['eval_metrics'])}")
    elif args.mode == "auto_refine":
        res = session.run_automated_multiview_conversation(
            max_turns=args.max_turns,
            reset_from_bun=bool(args.reset_from_bun),
        )
        print(f"[DigitalSalon] Auto-Refine Done ({res['turn']} turns)! Eval: {json.dumps(res['eval_metrics'])}")


if __name__ == "__main__":
    main()
