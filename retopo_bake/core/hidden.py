"""Remove geometry nothing can see: enclosed interior shells (cavities inside a cushion, stray inner
layers). Works on the retopo input only; the source is never touched.

A connected piece of surface is "hidden" if (almost) none of its faces can see the outside: from a
point just above each sampled face, rays over its outward hemisphere all hit something. Whole pieces
are removed, never single faces, so no holes are cut into the visible surface."""
import numpy as np
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config

_RNG = np.random.default_rng(11)


def _hemisphere(n, k):
    """k cosine-ish directions around normal ``n`` (numpy)."""
    a = _RNG.normal(size=(k, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    a[np.einsum("ij,j->i", a, n) < 0] *= -1
    return a


def _components(bm):
    seen, comps = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        comp, st = [f], [f]
        seen.add(f.index)
        while st:
            c = st.pop()
            for e in c.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        comp.append(g)
                        st.append(g)
        comps.append(comp)
    return comps


def cull(ob, rays=24, min_cluster=30, log=config.log):
    """Delete geometry that cannot be seen from outside (cavities inside a cushion, inner layers) from
    ``ob`` (world space, identity transform) and cap the openings it leaves. A face is hidden when none
    of ``rays`` directions over its outward hemisphere escapes; only connected clusters of at least
    ``min_cluster`` hidden faces are removed. If the caps would leave a lot of open edges, the mesh is left as it was."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    backup = bm.copy()
    tree = BVHTree.FromBMesh(bm)
    diag = float(np.linalg.norm(np.array(ob.dimensions)))
    far = diag * 4.0
    hid = set()
    for f in bm.faces:
        n = np.array(f.normal)
        start = np.array(f.calc_center_median()) + n * (diag * 2e-4)
        escaped = False
        for d in _hemisphere(n, rays):
            if tree.ray_cast(Vector(start.tolist()), Vector(d.tolist()), far)[0] is None:
                escaped = True
                break
        if not escaped:
            hid.add(f.index)
    # clusters of hidden faces
    seen, remove = set(), []
    for i in hid:
        if i in seen:
            continue
        comp, st = [bm.faces[i]], [bm.faces[i]]
        seen.add(i)
        while st:
            c = st.pop()
            for e in c.edges:
                for g in e.link_faces:
                    if g.index in hid and g.index not in seen:
                        seen.add(g.index)
                        comp.append(g)
                        st.append(g)
        if len(comp) >= min_cluster:
            remove += comp
    rep = {"faces": len(bm.faces), "hidden": len(hid), "removed": len(remove), "applied": False}
    if remove:
        before = sum(1 for e in bm.edges if e.is_boundary)
        bmesh.ops.delete(bm, geom=remove, context="FACES")
        from . import quality
        loops = quality.boundary_loops(bm)
        for comp in loops:
            bmesh.ops.holes_fill(bm, edges=[e for e in comp if e.is_valid], sides=len(comp) + 2)
        for comp in quality.boundary_loops(bm):            # anything holes_fill could not close
            try:
                bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False,
                                        edges=[e for e in comp if e.is_valid])
            except Exception:
                pass
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        after = sum(1 for e in bm.edges if e.is_boundary)
        rep["open_before"], rep["open_after"], rep["loops"] = before, after, [len(c) for c in loops]
        if after <= before + 400:       # the retopo cleanup caps what is left
            bm.to_mesh(me)
            me.update()
            rep["applied"] = True
    backup.free()
    bm.free()
    log("hidden: %d of %d faces can't be seen from outside; %s" % (
        rep["removed"], rep["faces"], "removed and capped" if rep["applied"] else "left alone"))
    return rep
