"""Outfit / Clothing Importer (FBX & Alembic), DNA Rig Rebinding, and Skin Culling.

Implements:
- FBX & Alembic clothing/outfit import into `<char>_outfit` collection.
- Automatic skinning transfer onto Character DNA's `body_rig` / `head_rig`, removing
  redundant FBX skeletons & empties — while retaining custom rigs when weighted bones
  are absent from the DNA rig (with automatic `COPY_TRANSFORMS` bone constraints).
- Editable Outfit Occlusion Culling (`NONE`, `AUTO_BAKED`, `AUTO_BAKE_MIN`) via
  `BVHTree` raycast + proximity coverage and boundary safety erosion.
"""

from __future__ import annotations

import logging
from typing import Any

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .constants import SKIN_CULL_MODIFIER, SKIN_CULL_VGROUP, UNREAL_TO_BLENDER_SCALE
from .manifest import AssemblyManifest


logger = logging.getLogger(__name__)


def _get_or_create_subcollection(
    parent_col: bpy.types.Collection,
    col_name: str,
) -> bpy.types.Collection:
    col = bpy.data.collections.get(col_name)
    if col is None:
        col = bpy.data.collections.new(col_name)
    if col.name not in parent_col.children:
        parent_col.children.link(col)
    return col


def _get_weighted_vertex_group_names(mesh_obj: bpy.types.Object, threshold: float = 1e-4) -> set[str]:
    """Return names of vertex groups on `mesh_obj` that carry at least one non-zero skin weight."""
    if mesh_obj.type != "MESH" or not isinstance(mesh_obj.data, bpy.types.Mesh):
        return set()
    used_indices: set[int] = set()
    for vert in mesh_obj.data.vertices:
        for grp_elem in vert.groups:
            if grp_elem.weight > threshold:
                used_indices.add(grp_elem.group)
    return {vg.name for vg in mesh_obj.vertex_groups if vg.index in used_indices}


def _constrain_retained_rig_to_dna(
    retained_rig: bpy.types.Object,
    dna_rig: bpy.types.Object,
) -> None:
    """Constrain matching pose bones on a retained custom outfit/hair rig to the Character DNA rig."""
    if retained_rig.type != "ARMATURE" or dna_rig.type != "ARMATURE":
        return
    if not retained_rig.pose or not dna_rig.pose:
        return
    dna_bone_names = {b.name for b in dna_rig.pose.bones}
    for pbone in retained_rig.pose.bones:
        if pbone.name in dna_bone_names:
            cname = "CA_FollowDNARig"
            existing = pbone.constraints.get(cname)
            if existing is not None:
                pbone.constraints.remove(existing)
            con = pbone.constraints.new("COPY_TRANSFORMS")
            con.name = cname
            con.target = dna_rig
            con.subtarget = pbone.name


def import_manifest_outfits(
    manifest: AssemblyManifest,
    char_collection: bpy.types.Collection,
    built_materials: dict[str, bpy.types.Material],
    body_rig: bpy.types.Object | None,
    head_rig: bpy.types.Object | None,
) -> tuple[list[bpy.types.Object], list[str]]:
    """Import FBX/Alembic outfit components, rebind to DNA rig, and clean up temporary skeletons.

    Returns `(outfit_mesh_objects, diagnostics_notes)`.
    """
    char_name = manifest.name
    outfit_col_name = f"{char_name}_outfit"

    # Clean up previous outfit components on Re-apply Manifest
    existing_col = bpy.data.collections.get(outfit_col_name)
    if existing_col is not None:
        for obj in list(existing_col.objects):
            data_ref = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if isinstance(data_ref, bpy.types.Mesh) and data_ref.users == 0:
                bpy.data.meshes.remove(data_ref)
            elif isinstance(data_ref, bpy.types.Armature) and data_ref.users == 0:
                bpy.data.armatures.remove(data_ref)

    outfit_comps = manifest.outfit_components
    if not outfit_comps:
        return [], []

    outfit_col = _get_or_create_subcollection(char_collection, outfit_col_name)
    imported_meshes: list[bpy.types.Object] = []
    notes: list[str] = []

    for comp in outfit_comps:
        if comp.abs_path is None or not comp.abs_path.is_file():
            logger.warning(f"Skipping missing outfit file: {comp.rel_path}")
            continue

        before_objs = set(bpy.data.objects.keys())
        ext = comp.abs_path.suffix.lower()

        if ext == ".fbx":
            if hasattr(bpy.ops.wm, "fbx_import"):
                res = bpy.ops.wm.fbx_import(filepath=str(comp.abs_path))
            else:
                res = bpy.ops.import_scene.fbx(filepath=str(comp.abs_path))
        elif ext == ".abc":
            res = bpy.ops.wm.alembic_import(
                filepath=str(comp.abs_path),
                scale=UNREAL_TO_BLENDER_SCALE,
                set_frame_range=False,
                as_background_job=False,
            )
        else:
            logger.warning(f"Unsupported outfit format '{ext}' for {comp.name}")
            continue

        if "FINISHED" not in res:
            logger.warning(f"Outfit import failed for {comp.abs_path}: {res}")
            continue

        new_objs = [bpy.data.objects[k] for k in sorted(set(bpy.data.objects.keys()) - before_objs)]
        comp_meshes = [o for o in new_objs if o.type == "MESH"]
        comp_rigs = [o for o in new_objs if o.type == "ARMATURE"]
        comp_empties = [o for o in new_objs if o.type == "EMPTY"]

        target_dna_rig = head_rig if comp.attach_to == "head" and head_rig is not None else (body_rig or head_rig)
        dna_bones = (
            {b.name for b in target_dna_rig.data.bones}
            if target_dna_rig is not None and isinstance(target_dna_rig.data, bpy.types.Armature)
            else set()
        )

        # Check if any weighted bones are missing from target DNA rig
        missing_custom_bones: set[str] = set()
        if target_dna_rig is not None and comp_rigs:
            fbx_rig_bones = {b.name for r in comp_rigs if isinstance(r.data, bpy.types.Armature) for b in r.data.bones}
            for m_obj in comp_meshes:
                weighted = _get_weighted_vertex_group_names(m_obj)
                for bname in weighted:
                    if bname in fbx_rig_bones and bname not in dna_bones:
                        missing_custom_bones.add(bname)

        keep_imported_rig = len(missing_custom_bones) > 0 and len(comp_rigs) > 0

        for idx, m_obj in enumerate(comp_meshes):
            suffix = comp.name if idx == 0 else f"{comp.name}_{idx}"
            m_obj.name = f"{char_name}_{suffix}"
            if isinstance(m_obj.data, bpy.types.Mesh):
                m_obj.data.name = f"{m_obj.name}_mesh"

            # Bake world transform before re-parenting to DNA rig so scale/orientation stay intact
            world_mat = m_obj.matrix_world.copy()

            if not keep_imported_rig and target_dna_rig is not None:
                m_obj.parent = target_dna_rig
                m_obj.matrix_parent_inverse = target_dna_rig.matrix_world.inverted_safe()
                m_obj.matrix_world = world_mat

                has_arm = False
                for mod in m_obj.modifiers:
                    if mod.type == "ARMATURE":
                        mod.object = target_dna_rig
                        has_arm = True
                if not has_arm and comp.skinned:
                    arm_mod = m_obj.modifiers.new(name="Armature", type="ARMATURE")
                    arm_mod.object = target_dna_rig

            # Assign manifest materials by slot or index
            for mref in comp.materials:
                mat = built_materials.get(mref.mat_name)
                if mat is None:
                    continue
                assigned = False
                for slot in m_obj.material_slots:
                    if slot.name == mref.slot or (slot.material and slot.material.name.startswith(mref.slot)):
                        slot.material = mat
                        assigned = True
                if not assigned:
                    if len(m_obj.data.materials) == 0:
                        m_obj.data.materials.append(mat)
                    else:
                        m_obj.data.materials[0] = mat

            for c in list(m_obj.users_collection):
                c.objects.unlink(m_obj)
            outfit_col.objects.link(m_obj)
            m_obj.hide_set(not comp.visible)
            m_obj.hide_render = not comp.visible
            imported_meshes.append(m_obj)

        if keep_imported_rig and target_dna_rig is not None:
            for r_idx, rig_obj in enumerate(comp_rigs):
                rig_obj.name = f"{char_name}_{comp.name}_rig" if r_idx == 0 else f"{char_name}_{comp.name}_rig_{r_idx}"
                _constrain_retained_rig_to_dna(rig_obj, target_dna_rig)
                for c in list(rig_obj.users_collection):
                    c.objects.unlink(rig_obj)
                outfit_col.objects.link(rig_obj)
                rig_obj.hide_set(True)
            sorted_missing = ", ".join(sorted(missing_custom_bones)[:8])
            notes.append(f"{comp.name}: kept custom rig for bones [{sorted_missing}]")
        else:
            # Remove redundant FBX armatures
            for rig_obj in comp_rigs:
                arm_data = rig_obj.data
                bpy.data.objects.remove(rig_obj, do_unlink=True)
                if isinstance(arm_data, bpy.types.Armature) and arm_data.users == 0:
                    bpy.data.armatures.remove(arm_data)

        # Always remove empty FBX container helpers
        for emp in comp_empties:
            bpy.data.objects.remove(emp, do_unlink=True)

    return imported_meshes, notes


def apply_skin_culling(
    body_mesh: bpy.types.Object | None,
    outfit_meshes: list[bpy.types.Object],
    mode: str = "AUTO_BAKE_MIN",
    max_ray_distance: float = 0.045,
    proximity_distance: float = 0.016,
    erosion_rings: int = 2,
) -> int:
    """Compute and apply editable Outfit Occlusion Culling (`CA_SkinCulling` + `Mask` modifier).

    Modes:
    - `NONE`: Disable/remove Mask modifier; keep skin unmasked.
    - `AUTO_BAKED`: Mask every body vertex covered by visible clothing.
    - `AUTO_BAKE_MIN`: Mask interior covered vertices while eroding boundary rings by
      `erosion_rings` topological hops so sleeves, collars, and hems never show gaps.

    Returns the count of culled vertices.
    """
    if body_mesh is None or body_mesh.type != "MESH" or not isinstance(body_mesh.data, bpy.types.Mesh):
        return 0

    existing_mod = body_mesh.modifiers.get(SKIN_CULL_MODIFIER)
    visible_outfits = [o for o in outfit_meshes if o.type == "MESH" and not o.hide_render]

    if mode == "NONE" or not visible_outfits:
        if existing_mod is not None:
            existing_mod.show_viewport = False
            existing_mod.show_render = False
        return 0

    depsgraph = bpy.context.evaluated_depsgraph_get()
    outfit_bvhs: list[BVHTree] = []
    for out_obj in visible_outfits:
        try:
            outfit_bvhs.append(BVHTree.FromObject(out_obj, depsgraph))
        except Exception as exc:
            logger.warning(f"Could not build BVHTree for outfit {out_obj.name}: {exc}")

    if not outfit_bvhs:
        return 0

    mesh: bpy.types.Mesh = body_mesh.data
    n_verts = len(mesh.vertices)
    body_mw = body_mesh.matrix_world
    body_rot = body_mw.to_3x3()

    covered = [False] * n_verts
    for v in mesh.vertices:
        w_co: Vector = body_mw @ v.co
        w_no: Vector = (body_rot @ v.normal).normalized()
        # Offset origin slightly inward along normal to catch tight skin-hugging garments
        ray_origin = w_co - w_no * 0.003

        is_cov = False
        for bvh in outfit_bvhs:
            hit_loc, _hit_no, _idx, _dist = bvh.ray_cast(ray_origin, w_no, max_ray_distance)
            if hit_loc is not None:
                is_cov = True
                break
            near_loc, _near_no, _nidx, near_dist = bvh.find_nearest(w_co, proximity_distance)
            if near_loc is not None and near_dist is not None:
                # Ensure garment surface is outside or flush with skin
                if (near_loc - w_co).dot(w_no) >= -0.005:
                    is_cov = True
                    break
        covered[v.index] = is_cov

    # Erode garment coverage borders in AUTO_BAKE_MIN so exposed borders never show polygon holes
    if mode == "AUTO_BAKE_MIN" and erosion_rings > 0:
        adj: list[list[int]] = [[] for _ in range(n_verts)]
        for edge in mesh.edges:
            v0, v1 = edge.vertices[0], edge.vertices[1]
            adj[v0].append(v1)
            adj[v1].append(v0)

        for _ in range(erosion_rings):
            next_cov = covered.copy()
            for vi in range(n_verts):
                if covered[vi] and any(not covered[nb] for nb in adj[vi]):
                    next_cov[vi] = False
            covered = next_cov

    # Author/update editable `CA_SkinCulling` vertex group (1.0 = culled, 0.0 = visible)
    vg = body_mesh.vertex_groups.get(SKIN_CULL_VGROUP)
    if vg is None:
        vg = body_mesh.vertex_groups.new(name=SKIN_CULL_VGROUP)

    all_indices = list(range(n_verts))
    vg.add(all_indices, 0.0, "REPLACE")
    culled_indices = [i for i, c in enumerate(covered) if c]
    if culled_indices:
        vg.add(culled_indices, 1.0, "REPLACE")

    if existing_mod is None:
        mask_mod = body_mesh.modifiers.new(name=SKIN_CULL_MODIFIER, type="MASK")
    else:
        mask_mod = existing_mod

    mask_mod.vertex_group = vg.name
    mask_mod.invert_vertex_group = True
    if hasattr(mask_mod, "use_smooth"):
        mask_mod.use_smooth = True
    mask_mod.show_viewport = len(culled_indices) > 0
    mask_mod.show_render = len(culled_indices) > 0

    return len(culled_indices)
