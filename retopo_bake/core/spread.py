"""Part close limbs before retopo, put them back after.

Where two limbs of a rigged character sit closer together than about two quads (the inner thighs under the crotch,
an arm against a hip), no remesher can keep them apart: there is no room for an edge between the two surfaces, so
they come out welded and tear into a web when the rig moves. With a rig the cure is simple. The limbs are rotated
apart a few degrees at the joint where they fork, the retopo runs on that opened-up shape, and the result is
rotated back using the same skin weights (the exact inverse of the skinning that opened it).

Only limbs that are actually too close are moved, only as far as needed; a character with clear gaps is untouched.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from . import config, detail, heal, rig


def _main(b):
    """A twist helper counts as the limb bone it hangs off."""
    while b.parent is not None and "twist" in b.name.lower():
        b = b.parent
    return b


def _chain(b):
    out = []
    while b is not None:
        out.append(b)
        b = _main(b.parent) if b.parent is not None else None
    return out


def plan(src, arm, need, log=config.log, mirror_x=None):
    """Which limb roots to rotate, about which world axis, by how much: [(bone name, axis, radians, pivot)].
    Empty when no two different limbs come within ``need`` metres of each other."""
    V, _F = detail.world_arrays(src)
    bones = arm.data.bones
    g2b = {vg.index: _main(bones[vg.name]).name for vg in src.vertex_groups if vg.name in bones}
    dom = [None] * len(V)
    for v in src.data.vertices:
        best, bw = None, 0.0
        for g in v.groups:
            if g.weight > bw and g.group in g2b:
                best, bw = g2b[g.group], g.weight
        dom[v.index] = best
    prot = heal._protected(src)                              # fingers, toes, head: their gaps are left alone
    kd = KDTree(len(V))
    for i, p in enumerate(V):
        kd.insert(tuple(p), i)
    kd.balance()
    chains = {}

    def roots(a, b):
        """The bones just below the fork of the two limbs, or None when one limb is part of the other's chain."""
        ca = chains.setdefault(a, _chain(bones[a]))
        cb = chains.setdefault(b, _chain(bones[b]))
        sb = {x.name for x in cb}
        sa = {x.name for x in ca}
        if a in sb or b in sa:
            return None
        ra = next((x for i, x in enumerate(ca) if i + 1 < len(ca) and ca[i + 1].name in sb), None)
        rb = next((x for i, x in enumerate(cb) if i + 1 < len(cb) and cb[i + 1].name in sa), None)
        if ra is None or rb is None:
            return None
        return ra.name, rb.name

    pairs = {}
    for i in range(len(V)):
        a = dom[i]
        if a is None or prot[i]:
            continue
        for _co, j, _d in kd.find_range(tuple(V[i]), need):
            b = dom[j]
            if b is None or b == a or prot[j]:
                continue
            pa, pb = bones[a].parent, bones[b].parent
            if (pa is not None and _main(pa).name == b) or (pb is not None and _main(pb).name == a):
                continue                                     # parent and child across a joint: one limb
            r = roots(a, b)
            if r is None:
                continue
            pairs.setdefault(r, set()).add(i)
            break
    mw = arm.matrix_world
    # how much of the model each bone carries with it: a "limb" is a branch, not the trunk (turning the waist to
    # clear a jacket hem from the thighs would bend the whole character)
    carried = {}
    for name in dom:
        if name is not None:
            for x in chains.setdefault(name, _chain(bones[name])):
                carried[x.name] = carried.get(x.name, 0) + 1
    n_skin = max(1, sum(1 for x in dom if x is not None))
    out, done = [], set()
    for (ra, rb), ids in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        other = pairs.get((rb, ra), set())
        if len(ids) < 25 or len(other) < 25 or ra in done or rb in done:
            continue
        if max(carried.get(ra, 0), carried.get(rb, 0)) > 0.3 * n_skin:
            continue
        Pa, Pb = V[sorted(ids)], V[sorted(other)]
        both = []
        for root, mine, theirs in ((ra, Pa, Pb), (rb, Pb, Pa)):
            pivot = np.array(mw @ arm.pose.bones[root].head)
            u = mine.mean(0) - pivot
            r = float(np.linalg.norm(u))
            d = mine.mean(0) - theirs.mean(0)
            if r < 1e-4 or np.linalg.norm(d) < 1e-6:
                continue
            u, d = u / r, d / np.linalg.norm(d)
            axis = np.cross(u, d)
            if np.linalg.norm(axis) < 0.2:                   # pushing straight along the limb opens nothing
                continue
            axis /= np.linalg.norm(axis)
            ang = float(np.clip(1.5 * need / max(r, 0.03) / 2.0, math.radians(5), math.radians(18)))
            both.append((root, axis, ang, pivot, len(mine)))
        if len(both) != 2:
            continue
        ang = max(both[0][2], both[1][2])                    # the same turn on both sides
        if mirror_x is not None:
            # a mirrored retopo needs a mirrored parting: the second limb gets the exact mirror image of the first
            # limb's turn (pivot and axis reflected), so one half of the parted shape is the mirror of the other
            r0, ax0, _a0, pv0, n0 = both[0]
            pv1 = np.array([2 * mirror_x - pv0[0], pv0[1], pv0[2]])
            both[1] = (both[1][0], np.array([ax0[0], -ax0[1], -ax0[2]]), ang, pv1, both[1][4])
        for root, axis, _a, pivot, n in both:
            out.append((root, axis, ang, pivot))
            done.add(root)
            log("spread: %s turned %.0f degrees away from %s (%d vertices closer than %.0f mm)" % (
                root, math.degrees(ang), rb if root == ra else ra, n, need * 1000))
    return out


def _world_mats(arm):
    mw = arm.matrix_world
    return {pb.name: (mw @ pb.matrix).copy() for pb in arm.pose.bones}


def run(src, s, core, log=config.log):
    """Run ``core(src, s, log)`` (the retopo step) on a copy of the character with close limbs parted, then put the
    result back into the source's own pose. Falls straight through to ``core`` when there is nothing to part."""
    arm = rig.find_armature(src)
    if arm is None or not getattr(s, "spread_limbs", True):
        return core(src, s, log)
    V0, F0 = detail.world_arrays(src)
    area = sum(0.5 * float(np.linalg.norm(np.cross(V0[f[1]] - V0[f[0]], V0[f[2]] - V0[f[0]]))) for f in F0)
    edge = (area / max(int(s.target_faces), 100)) ** 0.5     # about one quad edge at the target count
    need = 2.2 * edge
    symx = None
    if "X" in str(getattr(s, "symmetry", "")).upper():
        from . import symmetry
        symx = float(symmetry.centre_plane(V0, 0))
    try:
        moves = plan(src, arm, need, log, symx)
    except Exception as e:
        log("spread: could not analyse the limbs (%s); skipped" % e)
        moves = []
    if not moves:
        return core(src, s, log)
    vl = bpy.context.view_layer
    saved = [(pb, pb.matrix_basis.copy()) for pb in arm.pose.bones]
    src2 = arm2 = None
    prev_active = vl.objects.active
    try:
        before = _world_mats(arm)
        mwi = arm.matrix_world.inverted()
        for name, axis, ang, pivot in moves:
            pb = arm.pose.bones[name]
            R = Matrix.Translation(Vector(pivot)) @ Matrix.Rotation(ang, 4, Vector(axis)) @ Matrix.Translation(-Vector(pivot))
            pb.matrix = mwi @ R @ arm.matrix_world @ pb.matrix
            vl.update()
        after = _world_mats(arm)
        skin = {n: np.array(after[n] @ before[n].inverted()) for n in after}    # rest -> parted, per bone, world space
        Vp, _F = detail.world_arrays(src)                    # the parted shape
        # a stand-in rig whose REST pose is the parted pose, so everything that reads bone positions agrees with it
        arm2 = arm.copy()
        arm2.data = arm.data.copy()
        arm2.name = config.TMP_PREFIX + "spread_rig"
        bpy.context.scene.collection.objects.link(arm2)
        for o in vl.objects:
            o.select_set(False)
        arm2.select_set(True)
        vl.objects.active = arm2
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.armature_apply(selected=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        arm2.animation_data_clear()                           # an action or driver would pose the stand-in again
        for pb in arm2.pose.bones:
            for c in list(pb.constraints):
                pb.constraints.remove(c)
            pb.matrix_basis = Matrix.Identity(4)
        src2 = src.copy()
        src2.data = src.data.copy()
        src2.name = config.TMP_PREFIX + "spread_src"
        src2.animation_data_clear()
        if src2.data.shape_keys is not None:
            raise RuntimeError("the mesh has shape keys")
        bpy.context.scene.collection.objects.link(src2)
        inv = src.matrix_world.inverted()
        co = np.array([tuple(inv @ Vector(p)) for p in Vp], float)
        if len(co) != len(src2.data.vertices):
            raise RuntimeError("modifiers change the vertex count")
        src2.data.vertices.foreach_set("co", co.ravel())
        src2.data.update()
        for m in src2.modifiers:
            if m.type == "ARMATURE" and m.object == arm:
                m.object = arm2
        if src2.parent == arm:
            w = src.matrix_world.copy()
            src2.parent = arm2
            src2.matrix_parent_inverse = arm2.matrix_world.inverted()
            src2.matrix_world = w
    except Exception as e:
        log("spread: could not build the parted copy (%s); retopo runs on the model as it stands" % e)
        for o in (src2, arm2):
            if o is not None:
                bpy.data.objects.remove(o, do_unlink=True)
        src2 = None
    finally:
        for pb, m in saved:
            pb.matrix_basis = m
        vl.update()
        try:
            vl.objects.active = prev_active
        except Exception:
            pass
    if src2 is None:
        return core(src, s, log)
    try:
        low, rep = core(src2, s, log)
        # back to the source's own pose: undo the skinning that parted the limbs, vertex by vertex
        rig.transfer_weights(src2, low, arm2, 4, lambda *a: None)
        gname = {vg.index: vg.name for vg in low.vertex_groups}
        lw = low.matrix_world
        lwi = lw.inverted()
        # a mirrored result must come back mirrored: remember who mirrors whom while the mesh is still exact
        mirror = None
        if "X" in str(getattr(s, "symmetry", "")).upper() and getattr(s, "wrap_symmetric", False):   # exact mirrors only
            W = np.array([tuple(lw @ v.co) for v in low.data.vertices])
            x0 = float((W[:, 0].min() + W[:, 0].max()) / 2)
            kdm = KDTree(len(W))
            for i, p in enumerate(W):
                kdm.insert(tuple(p), i)
            kdm.balance()
            tol = 1e-4 * max(1.0, float(np.ptp(W[:, 2])))
            found = [kdm.find((2 * x0 - p[0], p[1], p[2])) for p in W]
            partner = np.array([f[1] if f[2] < tol else -1 for f in found])
            if (partner >= 0).mean() > 0.95:
                mirror = (x0, partner, np.abs(W[:, 0] - x0) < tol, W[:, 0] > x0)
        co = np.empty((len(low.data.vertices), 3))
        for v in low.data.vertices:
            M = np.zeros((4, 4))
            tot = 0.0
            for g in v.groups:
                k = skin.get(gname.get(g.group))
                if k is not None and g.weight > 0:
                    M += g.weight * k
                    tot += g.weight
            p = np.array(lw @ v.co)
            if tot > 1e-6:
                p = (np.linalg.inv(M / tot) @ np.append(p, 1.0))[:3]
            co[v.index] = p
        if mirror is not None:
            # The retopo mirrored one half of the parted shape, so only that half comes back to the true rest
            # shape (the other was put back with the other limb's turn, which is not its mirror image). Find the
            # half that landed on the source and mirror it across.
            from mathutils.bvhtree import BVHTree
            x0, partner, centre, plus = mirror
            tsrc = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V0], [tuple(int(i) for i in f) for f in F0])

            def off(mask):
                idx = np.nonzero(mask & ~centre)[0]
                idx = idx[:: max(1, len(idx) // 800)]
                return float(np.mean([tsrc.find_nearest(Vector(co[i].tolist()))[3] for i in idx])) if len(idx) else 1e9

            keep_plus = off(plus) <= off(~plus)
            for i, j in enumerate(partner):
                if j >= 0 and j != i and plus[i] == keep_plus and not centre[i]:
                    co[j] = (2 * x0 - co[i][0], co[i][1], co[i][2])
            co[centre, 0] = x0
            rep["_spread_sym"] = True
        co = np.array([tuple(lwi @ Vector(p)) for p in co])
        low.data.vertices.foreach_set("co", co.ravel())
        low.data.update()
        for m in list(low.modifiers):
            if m.type == "ARMATURE":
                low.modifiers.remove(m)
        for vg in list(low.vertex_groups):
            if vg.name in skin:
                low.vertex_groups.remove(vg)
        if low.parent == arm2:
            w = low.matrix_world.copy()
            low.parent = None
            low.matrix_world = w
        low[config.SOURCE_KEY] = src.name
        rep.setdefault("notes", []).append("close limbs parted for the retopo and put back (%s)" % ", ".join(
            "%s %.0f deg" % (n, math.degrees(a)) for n, _ax, a, _p in moves))
        rep["_spread"] = True
        return low, rep
    finally:
        for o in (src2, arm2):
            try:
                me = o.data
                bpy.data.objects.remove(o, do_unlink=True)
                if me.users == 0:
                    (bpy.data.meshes if isinstance(me, bpy.types.Mesh) else bpy.data.armatures).remove(me)
            except Exception:
                pass
