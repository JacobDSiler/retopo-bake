"""Export prep + GLB / FBX."""
import os

import bpy

from . import config, compat


def prepare_for_export(ob):
    """Clean, game-ready state: transforms applied, smooth shading, custom normals off, one material."""
    me = ob.data
    if hasattr(me, "use_auto_smooth"):
        me.use_auto_smooth = False
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    if len(me.materials) > 1:
        keep = me.materials[0]
        me.materials.clear()
        me.materials.append(keep)
    return ob


def export(ob, path, fmt="GLB", log=config.log, extra=None):
    prepare_for_export(ob)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sel = [ob] + [x for x in (extra or []) if x and x != ob]
    with compat.object_override(ob, selected=sel):
        compat.set_active_only(ob)
        for x in sel[1:]:
            x.select_set(True)
        if fmt == "GLB":
            if not path.lower().endswith((".glb", ".gltf")):
                path += ".glb"
            compat.call_op(bpy.ops.export_scene.gltf, filepath=path, export_format="GLB", use_selection=True,
                           export_image_format="AUTO", export_materials="EXPORT", export_apply=False,
                           export_yup=True, export_normals=True, export_tangents=False, export_cameras=False,
                           export_lights=False, export_all_influences=True)   # glTF's default drops all but 4 bones a vertex
        else:
            if not path.lower().endswith(".fbx"):
                path += ".fbx"
            compat.call_op(bpy.ops.export_scene.fbx, filepath=path, use_selection=True, path_mode="COPY",
                           embed_textures=True, mesh_smooth_type="FACE", add_leaf_bones=False,
                           apply_scale_options="FBX_SCALE_ALL", object_types={"MESH", "ARMATURE"} if extra else {"MESH"})
    log("export:", fmt, path, os.path.getsize(path), "bytes")
    return path


# ---- per-application presets -------------------------------------------------------------------------
# key -> (label, description). "GENERIC" keeps the plain GLB / FBX choice.
TARGETS = {
    "GENERIC": ("GLB / FBX", "Plain export in the format chosen below"),
    "ACCURIG": ("AccuRIG", "One clean mesh as FBX for auto-rigging in AccuRIG: no armature, transforms applied, "
                           "textures embedded. Keep the pose a clear T- or A-pose facing forward"),
    "MARVELOUS": ("Marvelous Designer", "OBJ avatar with UVs, metres, Y up: import it as an Avatar and choose metres"),
    "UE5": ("Unreal Engine 5", "FBX in centimetre-correct scale with the rig if there is one; the file is named SK_ "
                               "(skeletal) or SM_ (static)"),
    "SUBSTANCE": ("Substance Painter", "FBX mesh only (no armature, no embedded textures), UVs and smooth normals, "
                                       "ready to be textured"),
}


def target_items():
    return [(k, v[0], v[1]) for k, v in TARGETS.items()]


def _obj_export(path, **kw):
    if hasattr(bpy.ops.wm, "obj_export"):
        compat.call_op(bpy.ops.wm.obj_export, filepath=path, export_selected_objects=True, export_uv=True,
                       export_normals=True, export_materials=True, apply_modifiers=True, forward_axis="NEGATIVE_Z",
                       up_axis="Y", global_scale=1.0, **kw)
    else:
        compat.call_op(bpy.ops.export_scene.obj, filepath=path, use_selection=True, use_uvs=True, use_normals=True,
                       use_materials=True, use_mesh_modifiers=True, axis_forward="-Z", axis_up="Y")


def checks(ob, target):
    """Plain-language problems for the target (an empty list means nothing to report)."""
    me = ob.data
    out = []
    tris = sum(len(p.vertices) - 2 for p in me.polygons)
    if not me.uv_layers:
        out.append("no UV map: unwrap first")
    if target == "ACCURIG":
        if tris > 150000:
            out.append("%d triangles is heavy for AccuRIG, retopo first" % tris)
        if any(abs(s - 1.0) > 1e-4 for s in ob.scale):
            out.append("object scale is not 1 (applied on export)")
    if target == "MARVELOUS" and tris > 60000:
        out.append("%d triangles: Marvelous Designer avatars are happier below about 60k" % tris)
    return out


def export_for(target, ob, path, fmt="GLB", log=config.log, extra=None):
    """Export ``ob`` for ``target``. Returns (path, warnings)."""
    if target in (None, "", "GENERIC"):
        return export(ob, path, fmt, log, extra), []
    prepare_for_export(ob)
    warn = checks(ob, target)
    base, _ext = os.path.splitext(path)
    arm = [x for x in (extra or []) if x]
    if target == "ACCURIG":
        path, sel_extra, textures = base + ".fbx", [], True
    elif target == "SUBSTANCE":
        path, sel_extra, textures = base + ".fbx", [], False
    elif target == "UE5":
        d, n = os.path.split(base)
        pre = "SK_" if arm else "SM_"
        if not n.startswith(("SK_", "SM_")):
            n = pre + n
        path, sel_extra, textures = os.path.join(d, n + ".fbx"), arm, True
    elif target == "MARVELOUS":
        path, sel_extra, textures = base + ".obj", [], False
    else:
        raise ValueError("unknown export target " + str(target))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sel = [ob] + sel_extra
    with compat.object_override(ob, selected=sel):
        compat.set_active_only(ob)
        for x in sel[1:]:
            x.select_set(True)
        if path.endswith(".obj"):
            _obj_export(path)
        else:
            compat.call_op(bpy.ops.export_scene.fbx, filepath=path, use_selection=True,
                           path_mode="COPY" if textures else "STRIP", embed_textures=textures,
                           mesh_smooth_type="FACE", add_leaf_bones=False, use_tspace=(target == "UE5"),
                           apply_scale_options="FBX_SCALE_ALL", bake_anim=False,
                           object_types={"MESH", "ARMATURE"} if sel_extra else {"MESH"})
    log("export:", target, path, os.path.getsize(path), "bytes", ("; " + "; ".join(warn)) if warn else "")
    return path, warn
