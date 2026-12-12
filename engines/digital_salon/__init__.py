"""Digital Salon Physics-Based Hair Simulation & Agentic Copilot Engine for Blender.

Ported faithfully from `digital-salon/Digital-Salon` (SIGGRAPH Asia 2024):
  - Implicit heptadiagonal elastic strand solver (EdgeK, BendK, TorsionK, GravityK, Damping, Wind)
  - 3D volumetric head/neck/shoulder SDF collision with trilinear interpolation & Coulomb friction
  - Inextensible root-to-tip strain limiting
  - Eulerian FLIP/PIC 3D staggered MAC grid with Jacobi pressure projection for hair-hair volume
  - Physical elastic ponytail tie-ring, Perm rest-curvature, Cut/Layer, and Tony Sensei Copilot
"""
