"""Retopo quality gate: repair the little holes Quadriflow leaves, then measure whether the result
kept the shape (nothing thin got lost, no gaps) so the auto mode can pick the smallest count that
passes."""
import random
import numpy as np
import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config

# max distance from the source to the low-poly (% of bounding diagonal): a lost chair leg or finger
# shows up here as a large number even when the average deviation looks fine
LEVELS = {
    "DRAFT":    {"p99": 3.00, "max": 6.0, "p95_back": 0.80},
    "STANDARD": {"p99": 1.60, "max": 3.0, "p95_back": 0.50},
    "HIGH":     {"p99": 0.90, "max": 1.8, "p95_back": 0.30},
}


def boundary_loops(bm):
    be = [e for e in bm.edges if e.is_boundary]
    adj = {}
    for e in be:
        for v in e.verts:
            adj.setdefault(v.index, []).append(e)
    seen, loops = set(), []
    for e in be:
        if e.index in seen:
            continue
        comp, st = [e], [e]
        seen.add(e.index)
        while st:
            c = st.pop()
            for v in c.verts:
                for n in adj[v.index]:
                    if n.index not in seen:
                        seen.add(n.index)
                        comp.append(n)
                        st.append(n)
        loops.append(comp)
    return loops


def repair_holes(low, max_edges=24, log=config.log):
    """Weld, then fill every open loop of at most ``max_edges`` edges (the pin-holes Quadriflow
    leaves); triangles from the fill are joined into quads where they are flat. Returns the number
    of open edges that remain."""
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    # edges shared by three or more faces (pinched seams, e.g. across thin lips): drop the faces on them and let the
    # hole fill below close the gap with clean geometry; a couple of rounds because a fill can expose another pinch
    cut = 0
    for _ in range(3):
        bad = [f for f in {f for e in bm.edges if len(e.link_faces) > 2 for f in e.link_faces}]
        if not bad:
            break
        cut += len(bad)
        bmesh.ops.delete(bm, geom=bad, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        loops = boundary_loops(bm)
        for comp in loops:
            if len(comp) <= max_edges:
                res = bmesh.ops.holes_fill(bm, edges=comp, sides=max_edges)
                new_f = res.get("faces", [])
                bmesh.ops.join_triangles(bm, faces=[f for f in new_f if f.is_valid and len(f.verts) == 3],
                                         angle_face_threshold=0.8, angle_shape_threshold=0.8)
    if cut:
        log("quality: removed %d faces on non-manifold edges and refilled" % cut)
    loops = boundary_loops(bm)
    filled = 0
    for comp in loops:
        if len(comp) <= max_edges:
            res = bmesh.ops.holes_fill(bm, edges=comp, sides=max_edges)
            new = res.get("faces", [])
            if new:
                filled += len(new)
                bmesh.ops.join_triangles(bm, faces=[f for f in new if f.is_valid and len(f.verts) == 3],
                                         angle_face_threshold=0.8, angle_shape_threshold=0.8)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    left = sum(1 for e in bm.edges if e.is_boundary or len(e.link_faces) > 2)
    bm.to_mesh(me)
    bm.free()
    me.update()
    if filled:
        log("quality: filled %d hole faces, %d open edges left" % (filled, left))
    return left


def _tree(V, F):
    return BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])


def _samples(V, F, n, rng):
    """Area-weighted random surface points."""
    V = np.asarray(V)
    tris = []
    for f in F:
        for k in range(1, len(f) - 1):
            tris.append((f[0], f[k], f[k + 1]))
    T = np.array(tris)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    p = area / area.sum()
    idx = np.random.default_rng(1).choice(len(T), size=n, p=p)
    r1, r2 = np.random.default_rng(2).random(n), np.random.default_rng(3).random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]


class Reference:
    """Source surface prepared once: tree, samples, bounding diagonal."""
    def __init__(self, V, F, n=7000):
        self.V = np.asarray(V, float)
        self.F = F
        self.diag = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        self.tree = _tree(self.V, F)
        self.pts = _samples(self.V, F, n, None)
        # Also a spread of the source's own vertices. Samples by area hardly ever land on a thin strand or a
        # fingertip, so a result with those missing passed; vertices crowd exactly where the detail is.
        k = min(len(self.V), 12000)
        self.vpts = self.V[np.random.RandomState(1).choice(len(self.V), k, replace=False)] if k else self.V[:0]
        # source normals at the sample points, smoothed over a few neighbours so scan noise does not count
        from mathutils.kdtree import KDTree
        raw = np.array([self.tree.find_nearest(Vector(p.tolist()))[1] for p in self.pts])
        kd = KDTree(len(self.pts))
        for i, p in enumerate(self.pts):
            kd.insert(p.tolist(), i)
        kd.balance()
        r = self.diag * 0.004
        sm = np.zeros_like(raw)
        for i, p in enumerate(self.pts):
            for _co, j, _d in kd.find_range(p.tolist(), r):
                sm[i] += raw[j]
        L = np.linalg.norm(sm, axis=1)
        self.nrm = sm / np.maximum(L, 1e-12)[:, None]


def assess(low, ref, open_edges, level="STANDARD"):
    """Two-way distance check of ``low`` (world space) against the reference source."""
    me = low.data
    mw = low.matrix_world
    LV = np.array([tuple(mw @ v.co) for v in me.vertices])
    LF = [tuple(p.vertices) for p in me.polygons]
    if len(LF) < 4:
        # an engine handed back nothing (it happens): that is the worst possible result, not a crash
        return {"open_edges": int(open_edges), "p99": 100.0, "max": 100.0, "far": 100.0, "p95_back": 100.0, "worst_back": 100.0,
                "n90": 180.0, "n95": 180.0, "pass": False, "score": 1e6, "empty": True}
    lt = _tree(LV, LF)
    d_fwd = np.array([lt.find_nearest(Vector(p.tolist()))[3] for p in ref.pts])
    back = _samples(LV, LF, 3500, None)
    d_back = np.array([ref.tree.find_nearest(Vector(p.tolist()))[3] for p in back])
    pc = 100.0 / ref.diag
    tol = LEVELS[level]
    # surface detail: angle between the source normal and the low-poly normal at the nearest point; a face,
    # fingers or folds flattened away give large angles although the distance to them is tiny
    nn = np.array([lt.find_nearest(Vector(p.tolist()))[1] for p in ref.pts])
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nn, ref.nrm), -1, 1)))
    ang = np.minimum(ang, 180.0)
    vpts = getattr(ref, "vpts", None)
    d_far = float(d_fwd.max())
    if vpts is not None and len(vpts):
        d_far = max(d_far, max(lt.find_nearest(Vector(p.tolist()))[3] for p in vpts))
    r = {"open_edges": int(open_edges), "p99": float(np.percentile(d_fwd, 99) * pc), "max": float(d_fwd.max() * pc),
         "far": d_far * pc,
         "p95_back": float(np.percentile(d_back, 95) * pc), "worst_back": float(d_back.max() * pc),
         "n90": float(np.percentile(ang, 90)), "n95": float(np.percentile(ang, 95))}
    # "far": the worst miss over a spread of the source's own vertices. It finds a missing strand or fingertip,
    # which the area samples almost never land on - but held to the ordinary tolerance it failed sound results
    # over a single sharp corner and drove face counts up by half across the library for no visible gain. So it
    # only fails a result when a part is plainly gone: twice the tolerance.
    r["pass"] = (open_edges == 0 and r["p99"] <= tol["p99"] and r["max"] <= tol["max"]
                 and r["p95_back"] <= tol["p95_back"] and r["far"] <= 2.0 * tol["max"])
    r["score"] = r["max"] / tol["max"] + r["p99"] / tol["p99"] + open_edges
    return r


def despike(low, src_arrays, log=config.log, rel=0.03):
    """Vertices flung far off the surface (a rare numerical accident in one of the shaping steps) are pulled back:
    to the mean of their sound neighbours, then onto the source. ``rel`` = distance limit as a fraction of the
    model size. Returns how many were fixed."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V, F = src_arrays
    V = np.asarray(V, float)
    limit = rel * float(np.linalg.norm(V.max(0) - V.min(0)))
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    mw = low.matrix_world
    mwi = mw.inverted()
    me = low.data
    W = [mw @ v.co for v in me.vertices]
    bad = {i for i, p in enumerate(W) if (tree.find_nearest(p)[3] or 0.0) > limit}
    if not bad or len(bad) > 0.02 * len(W):                  # many far vertices is a different problem: leave it visible
        return 0
    nb = {i: set() for i in bad}
    for e in me.edges:
        a, b = e.vertices
        if a in nb:
            nb[a].add(b)
        if b in nb:
            nb[b].add(a)
    for _ in range(4):
        for i in sorted(bad):
            good = [W[j] for j in nb[i] if j not in bad] or [W[j] for j in nb[i]]
            if good:
                q = sum(good, Vector()) / len(good)
                hit = tree.find_nearest(q)
                W[i] = hit[0] if hit[0] is not None else q
    for i in bad:
        me.vertices[i].co = mwi @ W[i]
    me.update()
    log("quality: %d stray vertices (more than %.0f mm off the surface) pulled back" % (len(bad), limit * 1000))
    return len(bad)


def polish(low, src_arrays, plane=None, log=config.log, rounds=8, topology=True, relax=True):
    """Last tidy-up of a finished low-poly, in three small steps that never move it off the source surface:
    1. any hole still open is closed (filled; if it is too tangled to fill, drawn shut to a point);
    2. faces with more than four sides are split and re-joined into quads where they pair up;
    3. where quads are badly squashed (the knots at a collar, between lips, in a knuckle) the vertices around them
       are relaxed along the surface so the faces open up. Joint-loop vertices and the centre line stay put.
    Returns a small report."""
    import math
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V, F = src_arrays
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    mw = low.matrix_world
    bm.transform(mw)
    rep = dict(closed=0, drawn_shut=0, ngons=0, relaxed=0, open_edges=0)
    if not bm.faces:
        bm.free()
        return rep
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    # ---- 1. holes
    for _ in range(2 if topology else 0):
        rim = [e for e in bm.edges if len(e.link_faces) == 1]
        if not rim:
            break
        n0 = len(rim)
        bmesh.ops.holes_fill(bm, edges=rim, sides=48)
        rim = [e for e in bm.edges if e.is_valid and len(e.link_faces) == 1]
        rep["closed"] += n0 - len(rim)
        if not rim:
            break
        # what will not fill: group the leftover rim into connected clumps and draw each small one shut
        left = set(rim)
        while left:
            e0 = left.pop()
            clump, stack = {e0}, [e0]
            while stack:
                e = stack.pop()
                for v in e.verts:
                    for g in v.link_edges:
                        if g in left:
                            left.discard(g)
                            clump.add(g)
                            stack.append(g)
            vs = list({v for e in clump for v in e.verts})
            span = max((a.co - b.co).length for a in vs for b in vs) if len(vs) < 60 else 1e9
            if span < 4.0 * ell:
                c = sum((v.co for v in vs), Vector()) / len(vs)
                hit = tree.find_nearest(c)[0]
                c = hit if hit is not None else c
                if plane is not None and all(abs(v.co.x - plane) < 0.05 * ell for v in vs):
                    c.x = plane
                bmesh.ops.pointmerge(bm, verts=vs, merge_co=c)
                rep["drawn_shut"] += 1
        bmesh.ops.dissolve_degenerate(bm, dist=1e-9, edges=bm.edges[:])
    # ---- 2. n-gons
    ng = [f for f in bm.faces if len(f.verts) > 4] if topology else []
    rep["ngons"] = len(ng)
    if ng:
        res = bmesh.ops.triangulate(bm, faces=ng, quad_method="BEAUTY", ngon_method="BEAUTY")
        tris = [f for f in res["faces"] if f.is_valid and len(f.verts) == 3]
        if tris:
            bmesh.ops.join_triangles(bm, faces=tris, angle_face_threshold=math.radians(60),
                                     angle_shape_threshold=math.radians(60))
    # ---- 3. relax the knots
    def squish(f):
        a = f.calc_area()
        per = sum(e.calc_length() for e in f.edges)
        return 16.0 * a / (per * per + 1e-20)

    ring = bm.verts.layers.int.get("rb_joint_ring")
    bad = [f for f in bm.faces if squish(f) < 0.35]
    zone = {v for f in bad for v in f.verts} if relax else set()
    for _ in range(2):
        zone |= {e.other_vert(v) for v in list(zone) for e in v.link_edges}
    zone = {v for v in zone if (ring is None or not v[ring]) and all(len(e.link_faces) == 2 for e in v.link_edges)}

    def thin(v):
        """Fingers, toes, ear rims: relaxing there eats the shape, however carefully it is done."""
        n = v.normal
        h = tree.ray_cast(v.co - n * (0.2 * ell), -n, 3.0 * ell)
        return h[0] is not None

    bm.normal_update()
    zone = {v for v in zone if not thin(v)}
    home = {v: v.co.copy() for v in zone}
    reach = {v: 0.6 * (sum(e.calc_length() for e in v.link_edges) / len(v.link_edges)) for v in zone}
    on_plane = {v for v in zone if plane is not None and abs(v.co.x - plane) < 0.03 * ell}
    for _ in range(rounds):
        new = {}
        for v in zone:
            nb = [e.other_vert(v) for e in v.link_edges]
            if v in on_plane:                                   # a centre-line vertex slides only along the line
                nb = [o for o in nb if plane is not None and abs(o.co.x - plane) < 0.03 * ell] or nb
            q = v.co * 0.5 + sum((o.co for o in nb), Vector()) / len(nb) * 0.5
            new[v] = q
        for v, q in new.items():
            hit = tree.find_nearest(q)[0]
            if hit is not None and (hit - q).length < ell:
                q = hit
            if v in on_plane:
                q.x = plane
            elif plane is not None and (q.x - plane) * (home[v].x - plane) <= 0:
                continue                                        # never across the centre line
            if (q - home[v]).length <= reach[v]:
                v.co = q
    # the relaxing must not cost shape (it would thin a finger or round off a lip): wherever a face next to a moved
    # vertex now sits further from the source than it did, that vertex goes back where it was
    def off(v):
        return max(max((tree.find_nearest(f.calc_center_median())[3] for f in v.link_faces), default=0.0),
                   tree.find_nearest(v.co)[3] or 0.0)

    if zone:
        now = {v: v.co.copy() for v in zone}
        for v in zone:
            v.co = home[v]
        before = {v: off(v) for v in zone}
        for v in zone:
            v.co = now[v]
        back = 0
        for _ in range(2):
            worse = [v for v in zone if v.co != home[v] and off(v) > max(1.3 * before[v], before[v] + 0.05 * ell)]
            for v in worse:
                v.co = home[v]
            back += len(worse)
            if not worse:
                break
        rep["put_back"] = back
    # on a mirrored mesh the two sides must end up as each other's mirror image: the + side decides
    if zone and plane is not None:
        from mathutils.kdtree import KDTree
        zl = list(zone)
        kd = KDTree(len(zl))
        for i, v in enumerate(zl):
            kd.insert(home[v], i)
        kd.balance()
        for v in zl:
            if home[v].x - plane > 0.03 * ell:
                _c, j, d = kd.find((2 * plane - home[v].x, home[v].y, home[v].z))
                o = zl[j]
                if d < 0.25 * reach[v] / 0.6 and o is not v:
                    o.co = Vector((2 * plane - v.co.x, v.co.y, v.co.z))
    rep["relaxed"] = len(zone)
    rep["squashed_before"] = len(bad)
    rep["squashed_after"] = sum(1 for f in bm.faces if squish(f) < 0.35)
    rep["open_edges"] = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.transform(mw.inverted())
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    if relax:
        log("quality: %d squashed quads relaxed to %d along the surface (%d vertices put back to keep the shape)" % (
            rep["squashed_before"], rep["squashed_after"], rep.get("put_back", 0)))
    if topology:
        log("quality: %d open edges closed%s, %d faces with more than four sides re-cut (%d open edges left)" % (
            rep["closed"], (", %d tangled holes drawn shut" % rep["drawn_shut"]) if rep["drawn_shut"] else "",
            rep["ngons"], rep["open_edges"]))
    return rep
