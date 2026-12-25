"""Surface stage: decide which parts of the model are kept, then (optionally) give a thin sheet a thickness.

Made for cloth and other thin things that AI generators return as a blob with a made-up inside
(skirts, capes, coats, hoods): paint or fill what to remove or protect, keep only the outer skin, retopo the
clean sheet, then add the thickness to the low-poly.

The source is never changed; this builds a working copy used only as the retopo input. The bake still
reads the original, so textures come through unchanged.
"""
import numpy as np
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config, detail, hidden

REMOVE = "RB_Remove"
KEEP = "RB_Keep"


# ---------------------------------------------------------------- vertex-group masks
def read_group(ob, name):
    vg = ob.vertex_groups.get(name)
    if vg is None:
        return None
    w = np.zeros(len(ob.data.vertices))
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
    return w


def write_group(ob, name, w):
    vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
    vg.remove(list(range(len(ob.data.vertices))))
    for i in np.nonzero(w > 0)[0]:
        vg.add([int(i)], float(w[i]), "REPLACE")
    return vg


def has_marks(ob):
    for n in (REMOVE, KEEP):
        w = read_group(ob, n)
        if w is not None and w.any():
            return True
    return False


def wanted(ob, s):
    return bool(getattr(s, "surface_outer", False) or getattr(s, "surface_thick", False) or has_marks(ob))


# ---------------------------------------------------------------- visibility test
def _cone(axis, k, ang_deg, rng):
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    t = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
    u = t / np.linalg.norm(t)
    v = np.cross(a, u)
    th = np.radians(ang_deg) * np.sqrt(rng.random(k))
    ph = 2 * np.pi * rng.random(k)
    return (np.cos(th)[:, None] * a + np.sin(th)[:, None] * (np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * v))


def _neighbours(bm):
    bm.faces.index_update()
    nb = []
    for f in bm.faces:
        s = set()
        for e in f.edges:
            for g in e.link_faces:
                if g is not f:
                    s.add(g.index)
        nb.append(s)
    return nb


def _sides(bm, tree, diag, k=16, cone=88.0, budget=40000, wall_pct=3.0):
    """Per face: fraction of rays that escape the model on each side (over the hemisphere around the normal; an inner skin sees the sky only through the openings, an outer skin sees most of it).
    Faces are sampled up to ``budget`` and the rest take the value of the nearest sampled face along the
    surface, so thin walls (inner vs outer skin) are never mixed up."""
    faces = list(bm.faces)
    n = len(faces)
    rng = np.random.default_rng(5)
    far = diag * 4.0
    eps = diag * 2e-4
    plus = np.full(n, np.nan)
    minus = np.full(n, np.nan)
    partner = np.full(n, -1)
    wall = diag * wall_pct / 100.0
    stride = max(1, n // budget)
    for i in range(0, n, stride):
        f = faces[i]
        nrm = np.array(f.normal)
        c = np.array(f.calc_center_median())
        for sign, arr in ((1.0, plus), (-1.0, minus)):
            st = Vector((c + sign * nrm * eps).tolist())
            esc = 0
            for d in _cone(sign * nrm, k, cone, rng):
                if tree.ray_cast(st, Vector(d.tolist()), far)[0] is None:
                    esc += 1
            arr[i] = esc / k
        # the skin right behind this one (a thin wall), found through the side that sees less sky
        sd = 1.0 if plus[i] >= minus[i] else -1.0
        h = tree.ray_cast(Vector((c - sd * nrm * eps).tolist()), Vector((-sd * nrm).tolist()), wall)
        if h[0] is not None and h[2] is not None:
            partner[i] = h[2]
    if stride > 1:
        nb = _neighbours(bm)
        front = [i for i in range(n) if not np.isnan(plus[i])]
        while front:
            nxt = []
            for i in front:
                for j in nb[i]:
                    if np.isnan(plus[j]):
                        plus[j], minus[j], partner[j] = plus[i], minus[i], partner[i]
                        nxt.append(j)
            front = nxt
        plus[np.isnan(plus)] = 0.0
        minus[np.isnan(minus)] = 0.0
    return plus, minus, partner


def _tidy(keep, nb, min_frac=0.08):
    """Close pin-holes in the kept set, drop isolated faces and tiny leftover islands."""
    keep = keep.copy()
    for _ in range(3):
        add = [i for i in range(len(keep)) if not keep[i] and sum(1 for j in nb[i] if keep[j]) >= 2]
        if not add:
            break
        keep[add] = True
    drop = [i for i in range(len(keep)) if keep[i] and not any(keep[j] for j in nb[i])]
    keep[drop] = False
    seen = np.zeros(len(keep), bool)
    comps = []
    for i in np.nonzero(keep)[0]:
        if seen[i]:
            continue
        comp, st = [i], [i]
        seen[i] = True
        while st:
            c = st.pop()
            for j in nb[c]:
                if keep[j] and not seen[j]:
                    seen[j] = True
                    comp.append(j)
                    st.append(j)
        comps.append(comp)
    if comps:
        big = max(len(c) for c in comps)
        for c in comps:
            if len(c) < min_frac * big:
                keep[c] = False
    return keep


# ---------------------------------------------------------------- build the working surface
def build(src, outer=False, orient=False, name=None, thr=0.35, log=config.log):
    """Working copy of ``src`` (world space) with the painted Remove area deleted, optionally only the outer skin
    kept (Keep-painted faces are never removed), and consistently oriented outward. Returns (object, report)."""
    V, F = detail.world_arrays(src)
    rep = {"faces_in": len(F), "painted": 0, "inner": 0, "pieces": 0, "outward_sure": 1.0}
    nv = len(src.data.vertices)
    wr = read_group(src, REMOVE)
    wk = read_group(src, KEEP)
    if nv != len(V):
        log("surface: the source has modifiers that change its vertex count; the paint groups are ignored")
        wr = wk = None
    Fa = [tuple(int(i) for i in f) for f in F]
    protect = np.zeros(len(Fa), bool)
    if wk is not None and wk.any():
        protect = np.array([np.mean([wk[i] for i in f]) > 0.5 for f in Fa])
    kill = np.zeros(len(Fa), bool)
    if wr is not None and wr.any():
        kill = np.array([np.mean([wr[i] for i in f]) > 0.5 for f in Fa]) & ~protect
    rep["painted"] = int(kill.sum())
    idx = [i for i in range(len(Fa)) if not kill[i]]
    bm = bmesh.new()
    verts = [bm.verts.new(tuple(float(c) for c in p)) for p in V]
    orig = []
    for i in idx:
        try:
            bm.faces.new([verts[k] for k in Fa[i]])
            orig.append(i)
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if outer or orient:
        tree = BVHTree.FromBMesh(bm)
        plus, minus, partner = _sides(bm, tree, diag)
        nb = _neighbours(bm)
        free = np.maximum(plus, minus)
        keep = free >= thr
        # of two skins of one thin wall, only the one that sees more of the outside is the outer skin
        pp = np.where(partner >= 0, free[np.maximum(partner, 0)], -1.0)
        keep &= ~((partner >= 0) & (pp > free + 0.1))
        pm = protect[orig] if len(orig) else np.zeros(0, bool)
        if outer:
            keep = keep | pm
            keep = _tidy(keep, nb) | pm
            rep["inner"] = int((~keep).sum())
        else:
            keep = np.ones(len(orig), bool)
        side = np.where(plus > minus + 0.1, 1, np.where(minus > plus + 0.1, -1, 0))
        n0 = {f: (np.array(f.normal), int(side[i])) for i, f in enumerate(bm.faces)}
        gone = [f for i, f in enumerate(bm.faces) if not keep[i]]
        if gone:
            bmesh.ops.delete(bm, geom=gone, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.faces.index_update()
        votes, decided = 0.0, 0.0
        for comp in hidden._components(bm):
            v = d = 0.0
            for f in comp:
                a, sd = n0[f]
                if sd:
                    d += 1
                    v += sd * np.sign(np.dot(np.array(f.normal), a))
            if v < 0:
                for f in comp:
                    f.normal_flip()
            votes += abs(v)
            decided += d
        rep["pieces"] = len(hidden._components(bm))
        rep["outward_sure"] = float(votes / decided) if decided else 0.0
        bm.normal_update()
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    rep["faces_out"] = len(bm.faces)
    rep["open_edges"] = sum(1 for e in bm.edges if e.is_boundary)
    me = bpy.data.meshes.new(name or (config.TMP_PREFIX + "surface"))
    bm.to_mesh(me)
    bm.free()
    me.update()
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    log("surface: %d faces in, %d removed by paint, %d inner/hidden dropped, %d faces kept in %d piece(s), %d open edges" % (
        rep["faces_in"], rep["painted"], rep["inner"], rep["faces_out"], rep["pieces"], rep["open_edges"]))
    return ob, rep


# ---------------------------------------------------------------- thickness on the low-poly
def orient_like(low, ref):
    """Make the low-poly's face normals agree with the (outward-oriented) reference surface."""
    V, F = detail.world_arrays(ref)
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    mw = low.matrix_world
    mn = mw.to_3x3()
    me = low.data
    vote = 0.0
    for p in me.polygons:
        c = mw @ p.center
        loc, n, i, d = tree.find_nearest(c)
        if n is not None:
            vote += 1.0 if (mn @ p.normal).dot(n) > 0 else -1.0
    if vote < 0:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        me.update()
    return vote / max(1, len(me.polygons))


def snap_to_sheet(low, ref, log=config.log):
    """Quadriflow leaves the rim of an open sheet a little off the real edge. Put interior vertices on the
    sheet surface and rim vertices on the sheet's own boundary edges, so the hem and waist keep their shape."""
    from mathutils.kdtree import KDTree
    V, F = detail.world_arrays(ref)
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    # boundary edges of the reference
    cnt = {}
    for f in F:
        for a, b in zip(f, list(f[1:]) + [f[0]]):
            k = (min(a, b), max(a, b))
            cnt[k] = cnt.get(k, 0) + 1
    be = [k for k, c in cnt.items() if c == 1]
    adj = {}
    for a, b in be:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    kd = KDTree(len(V))
    for i in adj:
        kd.insert(Vector(V[i].tolist()), i)
    kd.balance()
    me = low.data
    mw = low.matrix_world
    inv = mw.inverted()
    cn = {}
    for p in me.polygons:
        for a, b in zip(p.vertices, list(p.vertices[1:]) + [p.vertices[0]]):
            k = (min(a, b), max(a, b))
            cn[k] = cn.get(k, 0) + 1
    rim = set()
    for (a, b), c in cn.items():
        if c == 1:
            rim.update((a, b))
    moved = 0
    for v in me.vertices:
        w = mw @ v.co
        if v.index in rim and adj:
            _, i, _d = kd.find(w)
            best, bd = None, 1e18
            for j in [i] + adj[i]:
                a = Vector(V[i].tolist()) if j == i else None
                if j == i:
                    continue
                A, B = Vector(V[i].tolist()), Vector(V[j].tolist())
                ab = B - A
                t = max(0.0, min(1.0, (w - A).dot(ab) / max(ab.dot(ab), 1e-18)))
                q = A + ab * t
                d = (q - w).length
                if d < bd:
                    best, bd = q, d
            if best is None:
                best = Vector(V[i].tolist())
            v.co = inv @ best
        else:
            loc, _n, _i, _d = tree.find_nearest(w)
            if loc is not None:
                v.co = inv @ loc
        moved += 1
    me.update()
    log("surface: snapped %d vertices (%d on the rim) to the sheet" % (moved, len(rim)))


def thicken(low, mm, side="IN", log=config.log, even=False, mode="CONSTRAINTS", clamp=0.0):
    """Give the (open, outward-oriented) low-poly sheet a thickness of ``mm`` millimetres and close the rim.
    side: IN grows inward (the outer silhouette is kept), OUT outward, CENTER half each way."""
    sc = low.matrix_world.to_scale()
    unit = 0.001 / max(abs(sc[0]), 1e-9)
    mod = low.modifiers.new("RB_Thick", "SOLIDIFY")
    mod.thickness = mm * unit
    mod.offset = {"IN": -1.0, "OUT": 1.0, "CENTER": 0.0}.get(side, -1.0)
    mod.use_even_offset = even
    mod.thickness_clamp = clamp
    mod.use_rim = True
    mod.nonmanifold_thickness_mode = mode
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(low.evaluated_get(dg))
    low.modifiers.remove(mod)
    bm = bmesh.new()
    bm.from_mesh(me2)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    open_e = sum(1 for e in bm.edges if e.is_boundary)
    bm.to_mesh(low.data)
    bm.free()
    bpy.data.meshes.remove(me2)
    low.data.update()
    log("surface: thickness %.1f mm (%s), %d faces, %d open edges" % (mm, side, len(low.data.polygons), open_e))
    return open_e


def fill_by_angle(bm, angle_deg=30.0):
    """Grow the selected faces of an edit-mode bmesh across smooth surface (stops at creases sharper than
    ``angle_deg`` and at open edges). Returns the number of faces selected."""
    lim = np.radians(angle_deg)
    st = [f for f in bm.faces if f.select]
    seen = {f.index for f in st}
    while st:
        f = st.pop()
        for e in f.edges:
            for g in e.link_faces:
                if g.index in seen:
                    continue
                if f.normal.angle(g.normal, 0.0) <= lim:
                    seen.add(g.index)
                    g.select_set(True)
                    st.append(g)
    return len(seen)
