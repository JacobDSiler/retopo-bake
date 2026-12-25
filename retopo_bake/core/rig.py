"""Rig helpers (no addon-specific names): weight transfer from a rigged source, and attaching
accessories to a bone."""
import bpy
import mathutils
from mathutils.bvhtree import BVHTree

from . import config


BLIND = None      # name of an object whose rig is to be ignored for now (see pipeline.step_retopo)


def find_armature(ob):
    """The armature that deforms ``ob`` (Armature modifier first, then parent chain), or None."""
    if ob is None or (BLIND and ob.name == BLIND):
        return None
    for m in ob.modifiers:
        if m.type == "ARMATURE" and m.object:
            return m.object
    p = ob.parent
    while p:
        if p.type == "ARMATURE":
            return p
        p = p.parent
    return None


def misaligned(src, arm=None):
    """Does the skeleton sit somewhere other than inside the mesh it drives? Some exports (an Unreal mannequin
    brought in through FBX, for one) arrive with the bones lying down beside a standing mesh. Returns the typical
    distance from a bone to the skin it carries, as a share of the model's size, when that is absurd (> 0.2);
    otherwise 0.0. Rest shape is what is compared."""
    try:
        import numpy as np
        arm = arm or find_armature(src)
        if arm is None:
            return 0.0
        mw, aw = src.matrix_world, arm.matrix_world
        gname = {vg.index: vg.name for vg in src.vertex_groups}
        acc = {}
        for v in src.data.vertices:
            if v.groups:
                g = max(v.groups, key=lambda x: x.weight)
                acc.setdefault(gname.get(g.group), []).append(v.index)
        co = np.array([tuple(mw @ v.co) for v in src.data.vertices])
        size = float(np.linalg.norm(co.max(0) - co.min(0))) or 1.0
        d = []
        for b in arm.data.bones:
            ids = acc.get(b.name)
            if not ids or len(ids) < 12:
                continue
            mid = np.array(aw @ ((b.head_local + b.tail_local) / 2))
            d.append(float(np.linalg.norm(co[ids].mean(0) - mid)) / size)
        if len(d) < 4:
            return 0.0
        m = float(np.median(d))
        return m if m > 0.2 else 0.0
    except Exception:
        return 0.0


def _deform_groups(src, arm):
    bones = {b.name for b in arm.data.bones if b.use_deform}
    return [vg for vg in src.vertex_groups if vg.name in bones]


def source_influences(src, group_indices, floor=4, cap=12):
    """How many bones per vertex the source's own skinning uses (weights under 0.1% do not count). Cutting a rig
    with corrective and twist bones down to four made the result bend differently from its source: on the UE5
    Mannequins the inner thigh drifted by a tenth of the model's size with the hips flexed, and by nothing at all
    once every influence was kept."""
    most = 0
    for v in src.data.vertices:
        n = sum(1 for g in v.groups if g.group in group_indices and g.weight > 0.001)
        if n > most:
            most = n
    return max(floor, min(cap, most))


def transfer_weights(src, low, arm, max_influences=0, log=config.log):
    """Copy skin weights from ``src`` to ``low`` by nearest surface point (barycentric blend of the
    three source vertices), keep the strongest ``max_influences`` per vertex, normalise, then give
    ``low`` an Armature modifier and the same parent as the source. Pure RNA: no operators, no
    selection changes, works on every supported Blender."""
    groups = _deform_groups(src, arm)
    if not groups:
        raise RuntimeError("%s has no vertex groups matching the deform bones of %s" % (src.name, arm.name))
    gname = {vg.index: vg.name for vg in groups}
    auto_inf = not max_influences or max_influences <= 0
    if auto_inf:
        max_influences = source_influences(src, set(gname))
    tree = BVHTree.FromObject(src, bpy.context.evaluated_depsgraph_get(), deform=False)
    s_inv = src.matrix_world.inverted()
    l2s = s_inv @ low.matrix_world
    sme = src.data
    me = low.data
    for vg in list(low.vertex_groups):
        if vg.name in gname.values():
            low.vertex_groups.remove(vg)
    dst = {n: low.vertex_groups.new(name=n) for n in gname.values()}
    swt = {}                                    # source vertex -> {group name: weight}
    def weights(vi):
        w = swt.get(vi)
        if w is None:
            w = {gname[g.group]: g.weight for g in sme.vertices[vi].groups if g.group in gname}
            swt[vi] = w
        return w
    # the BVH of an object reports the polygon index; pick the nearest triangle inside that polygon
    miss = 0
    for v in me.vertices:
        loc, nrm, idx, dist = tree.find_nearest(l2s @ v.co)
        if loc is None:
            miss += 1
            continue
        poly = sme.polygons[idx]
        pv = list(poly.vertices)
        best = None
        for k in range(1, len(pv) - 1):
            a, b, c = pv[0], pv[k], pv[k + 1]
            pa, pb, pc = sme.vertices[a].co, sme.vertices[b].co, sme.vertices[c].co
            cp = mathutils.geometry.closest_point_on_tri(loc, pa, pb, pc)
            d = (cp - loc).length
            if best is None or d < best[0]:
                best = (d, a, b, c, cp, pa, pb, pc)
        _, a, b, c, cp, pa, pb, pc = best
        # barycentric weights of cp in the triangle
        v0, v1, v2 = pb - pa, pc - pa, cp - pa
        d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
        d20, d21 = v2.dot(v0), v2.dot(v1)
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-20:
            bw = (1.0, 0.0, 0.0)
        else:
            y = (d11 * d20 - d01 * d21) / den
            z = (d00 * d21 - d01 * d20) / den
            bw = (1.0 - y - z, y, z)
        acc = {}
        for vi, wt in zip((a, b, c), bw):
            for n, w in weights(vi).items():
                acc[n] = acc.get(n, 0.0) + w * wt
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:max_influences]
        tot = sum(w for _, w in top)
        if tot <= 1e-8:
            miss += 1
            continue
        for n, w in top:
            if w / tot > 1e-3:
                dst[n].add([v.index], w / tot, "REPLACE")
    # armature modifier + parent, matching the source
    for m in list(low.modifiers):
        if m.type == "ARMATURE":
            low.modifiers.remove(m)
    md = low.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    if src.parent == arm and src.parent_type == "OBJECT":
        mw = low.matrix_world.copy()
        low.parent = arm
        low.matrix_parent_inverse = arm.matrix_world.inverted()
        low.matrix_world = mw
    log("rig: transferred %d groups to %s (%d vertices without a source weight; up to %d bones per vertex%s)" % (
        len(dst), low.name, miss, max_influences, ", as in the source" if auto_inf else ""))
    return {"groups": len(dst), "missed": miss, "armature": arm.name, "influences": max_influences}


def attach_to_bone(objs, arm, bone, mode="PARENT", log=config.log):
    """Attach objects to a bone, keeping their world position.

    PARENT  parent to the bone (rigid follow; right for props, hats, weapons, any object type)
    SKIN    every vertex weighted 100 % to the bone via an Armature modifier (rigid but exports as skinned,
            right for hair meshes and clothing pieces that must be skinned for a game engine)
    """
    if arm is None or arm.type != "ARMATURE":
        raise RuntimeError("Pick an armature")
    if bone not in arm.data.bones:
        raise RuntimeError("Bone '%s' not found on %s" % (bone, arm.name))
    done, skipped = [], []
    for ob in objs:
        if ob == arm or ob.type == "ARMATURE":
            continue
        mw = ob.matrix_world.copy()
        if mode == "SKIN":
            if ob.type != "MESH":
                skipped.append("%s (only meshes can be skinned; use Parent)" % ob.name)
                continue
            for m in list(ob.modifiers):
                if m.type == "ARMATURE":
                    ob.modifiers.remove(m)
            for vg in list(ob.vertex_groups):
                if vg.name in arm.data.bones:
                    ob.vertex_groups.remove(vg)
            vg = ob.vertex_groups.new(name=bone)
            vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
            md = ob.modifiers.new("Armature", "ARMATURE")
            md.object = arm
            ob.parent = arm
            ob.parent_type = "OBJECT"
            ob.matrix_parent_inverse = arm.matrix_world.inverted()
            ob.matrix_world = mw
        else:
            ob.parent = arm
            ob.parent_type = "BONE"
            ob.parent_bone = bone
            ob.matrix_parent_inverse = mathutils.Matrix.Identity(4)
            bpy.context.view_layer.update()
            ob.matrix_world = mw
        done.append(ob.name)
    bpy.context.view_layer.update()
    log("rig: attached %d object(s) to %s/%s (%s)" % (len(done), arm.name, bone, mode))
    return done, skipped


def duplicate_armature(low, arm, name=None, log=config.log):
    """Give ``low`` its own copy of the armature (same bones, rest pose and current pose), so this
    result can be posed, exported or deleted independently of the source rig."""
    new = arm.copy()
    new.data = arm.data.copy()
    new.name = name or (low.name + "_rig")
    new.data.name = new.name
    cols = arm.users_collection or [bpy.context.scene.collection]
    for c in cols:
        c.objects.link(new)
    for m in low.modifiers:
        if m.type == "ARMATURE" and m.object == arm:
            m.object = new
    if low.parent == arm:
        mw = low.matrix_world.copy()
        low.parent = new
        low.matrix_parent_inverse = new.matrix_world.inverted()
        low.matrix_world = mw
    log("rig: copied %s -> %s" % (arm.name, new.name))
    return new
