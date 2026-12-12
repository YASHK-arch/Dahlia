"""Core CUDA physics solver, interactive grooming operators, and agentic Copilot for Digital Salon."""

from .physics_solver import DigitalSalonPhysicsSolver, DigitalSalonSimParams, VolumetricMeshSDF
from .groom_tools import (
    DigitalSalonGroomParams,
    apply_comb_and_sweep,
    apply_cut_and_layer,
    apply_frizz_and_flyaways,
    apply_perm_waves,
    build_hair_wrap_collar,
    unbun_to_physical_ponytail,
)
from .copilot_agent import DigitalSalonCopilotSession

__all__ = [
    "DigitalSalonPhysicsSolver",
    "DigitalSalonSimParams",
    "VolumetricMeshSDF",
    "DigitalSalonGroomParams",
    "unbun_to_physical_ponytail",
    "apply_perm_waves",
    "apply_cut_and_layer",
    "apply_comb_and_sweep",
    "apply_frizz_and_flyaways",
    "build_hair_wrap_collar",
    "DigitalSalonCopilotSession",
]
