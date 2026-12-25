"""Exact mirror symmetry for the retopo input.

Quadriflow's own symmetry option only works if the input is already symmetric about the origin
plane. Real characters never are (a few mm of asymmetry, off-centre origin), and the result comes
out with an open, misaligned seam down the middle. Instead we make the *input* exactly symmetric:
cut the source on its centre plane, keep one half, mirror it and weld the seam. Quadriflow then
returns a topology that is mirrored exactly with a closed centre line. The real, asymmetric
source is still what gets baked from, so asymmetric detail survives in the maps.
"""
import numpy as np
import bpy
import bmesh

from . import config, detail


def centre_plane(V, axis=0):
    """Plane coordinate of the character's centre line (bounding-box middle on ``axis``)."""
    return float((V[:, axis].min() + V[:, axis].max()) / 2.0)


def _half_area(V, F, axis, plane):
    a = [0.0, 0.0]
    for f in F:
        p = V[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        ar = 0.5 * np.linalg.norm(n) if len(f) == 3 else 0.5 * np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1]))
        a[0 if p[:, axis].mean() >= plane else 1] += ar
    return a


def symmetrize(src, axis=0, keep="AUTO", log=config.log, snap=True):
    """Return (temp_object, info). The object is in world space shifted so the centre plane sits
    on the origin plane; ``info["plane"]`` is the shift to undo (add it back to ``axis``)."""
    V, F = detail.world_arrays(src)
    plane = centre_plane(V, axis)
    V = V.copy()
    V[:, axis] -= plane
    side = +1
    if keep == "AUTO":
        a = _half_area(V, F, axis, 0.0)
        side = +1 if a[0] >= a[1] else -1
    elif keep in ("-", "NEG"):
        side = -1
    bm = bmesh.new()
    verts = [bm.verts.new(tuple(p)) for p in V]
    for f in F:
        try:
            bm.faces.new([verts[i] for i in f])
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    # A cut through the middle of triangles leaves a rim of slivers, and the quad engine answers a ragged rim with
    # a strip of needle-thin quads all along the centre line. So first move every vertex that is close to the
    # plane ONTO it: the cut then runs along existing edges and the rim has edges of an even, normal length.
    def lay(v):
        """Put v on the plane unless that would flatten a whole face into it (which would tear a hole)."""
        old = v.co[axis]
        v.co[axis] = 0.0
        if any(all(o.co[axis] == 0.0 for o in f.verts) for f in v.link_faces):
            v.co[axis] = old
            return 0
        return 1

    snapped = 0
    if snap:
        near = sorted((v for v in bm.verts if v.co[axis] != 0.0 and v.link_edges
                       and abs(v.co[axis]) < 0.3 * min(e.calc_length() for e in v.link_edges)),
                      key=lambda v: abs(v.co[axis]))
        for v in near:
            snapped += lay(v)
        # edges that still cross the plane very unevenly would leave a short stub: slide the crossing to the nearer end
        for e in bm.edges[:]:
            a, b2 = e.verts
            xa, xb = a.co[axis], b2.co[axis]
            if xa * xb < 0.0:
                t = abs(xa) / (abs(xa) + abs(xb))
                if t < 0.18:
                    snapped += lay(a)
                elif t > 0.82:
                    snapped += lay(b2)
    no = [0.0, 0.0, 0.0]
    no[axis] = 1.0
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, 0), plane_no=tuple(no),
                           clear_inner=(side > 0), clear_outer=(side < 0), dist=1e-7)
    for v in bm.verts:
        if abs(v.co[axis]) < 1e-6:
            v.co[axis] = 0.0
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.mirror(bm, geom=geom, axis="XYZ"[axis], merge_dist=1e-6)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(config.TMP_PREFIX + "sym")
    bm.to_mesh(me)
    nb = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    ob = bpy.data.objects.new(config.TMP_PREFIX + "sym", me)
    bpy.context.scene.collection.objects.link(ob)
    log("symmetry: plane %s=%.4f, kept the %s half, %d faces, %d open edges" % (
        "XYZ"[axis], plane, "+" if side > 0 else "-", len(me.polygons), nb))
    return ob, {"plane": plane, "axis": axis, "side": side, "open_edges": nb}


def mirror_regions(regions, plane, axis=0, side=1, tol=0.02):
    """Regions in the shifted frame, made exactly symmetric: centre-line regions snapped onto the
    plane, side regions kept only on the kept side and mirrored onto the other."""
    out = []
    for r in regions:
        c = np.array(r["c"], float).copy()
        c[axis] -= plane
        out.append(dict(r, c=c))
    size = max((r["R"] for r in out), default=0.1)
    res = []
    for r in out:
        x = r["c"][axis]
        if abs(x) < tol * 3 + 0.25 * r["R"] and r["label"].startswith("head"):
            c = r["c"].copy()
            c[axis] = 0.0
            res.append(dict(r, c=c))
        elif x * side > 0:
            res.append(r)
            c = r["c"].copy()
            c[axis] = -c[axis]
            res.append(dict(r, c=c, label=r["label"] + " (mirror)"))
    return res


def _square_centre_line(cset, x0, side, tree, ell):
    """Slide the centre-line vertices along the line until each sits level with its neighbour to the side.

    The line is walked as chains. Every ordinary vertex on it (four edges: two along the line, one to each side)
    wants to be where its side neighbour, dropped straight onto the line, lands. All of them are moved together,
    kept in their order with at least a third of a normal step between them, so a whole run that sits a row too low
    (the V shapes from nose to mouth) moves up as one into the slack above it. Poles and chain ends stay put.
    Returns how many moved."""
    from mathutils import Vector

    def regular(c):
        on = [e.other_vert(c) for e in c.link_edges if e.other_vert(c) in cset]
        off = [e.other_vert(c) for e in c.link_edges if e.other_vert(c) not in cset]
        return (on, off) if len(c.link_edges) == 4 and len(on) == 2 and len(off) == 2 else None

    nbr = {c: [e.other_vert(c) for e in c.link_edges if e.other_vert(c) in cset] for c in cset}
    seen, chains = set(), []
    starts = [c for c in cset if len(nbr[c]) != 2] + list(cset)        # open chains from their ends first
    for c0 in starts:
        for n0 in nbr[c0]:
            if (c0, n0) in seen or (len(nbr[c0]) == 2 and c0 in {v for ch in chains for v in ch}):
                continue
            chain, prev, cur = [c0], c0, n0
            seen.add((c0, n0))
            while True:
                chain.append(cur)
                seen.add((cur, prev))
                if cur is c0 or len(nbr[cur]) != 2:
                    break
                nxt = nbr[cur][0] if nbr[cur][1] is prev else nbr[cur][1]
                seen.add((cur, nxt))
                prev, cur = cur, nxt
            if len(chain) >= 4:
                chains.append(chain)
    moved = 0
    turned = set()
    while chains:
        chain = chains.pop()
        closed = chain[0] is chain[-1]
        P = [v.co.copy() for v in chain]
        n = len(chain)
        s = [0.0]
        for a in range(1, n):
            s.append(s[-1] + (P[a] - P[a - 1]).length)
        if s[-1] < 1e-9:
            continue
        step = s[-1] / (n - 1)

        def at(t):
            t = max(0.0, min(s[-1], t))
            for a in range(1, n):
                if t <= s[a]:
                    f = (t - s[a - 1]) / max(s[a] - s[a - 1], 1e-12)
                    return P[a - 1].lerp(P[a], f)
            return P[-1].copy()

        want, free = list(s), [False] * n
        for a in range(1, n - 1):
            r = regular(chain[a])
            if not r:
                continue
            off = r[1]
            o = off[0] if (off[0].co.x - x0) * side > 0 else off[1]
            best = None                                   # the side neighbour dropped onto the line, near here
            for b in range(max(1, a - 3), min(n - 1, a + 3) + 1):
                d = P[b] - P[b - 1]
                L2 = d.length_squared
                if L2 < 1e-18:
                    continue
                f = max(0.0, min(1.0, (o.co - P[b - 1]).dot(d) / L2))
                q = P[b - 1] + d * f
                dist = (Vector((x0, o.co.y, o.co.z)) - q).length
                if best is None or dist < best[0]:
                    best = (dist, s[b - 1] + f * (s[b] - s[b - 1]))
            if best is not None:
                want[a], free[a] = best[1], True
        if closed and all(free[1:-1]) and id(chain[0]) not in turned:
            # a ring with no pole to hold on to: hold the vertex that is already the most level, by starting there
            k = min(range(1, n - 1), key=lambda a: abs(want[a] - s[a]))
            ring = chain[k:-1] + chain[:k]
            turned.add(id(ring[0]))
            chains.append(ring + [ring[0]])
            continue
        gap = step / 3.0
        t = list(want)
        for _sweep in range(12):
            for order in (range(1, n - 1), range(n - 2, 0, -1)):
                for a in order:
                    if free[a]:
                        lo, hi = t[a - 1] + min(gap, 0.45 * (s[a] - s[a - 1])), t[a + 1] - min(gap, 0.45 * (s[a + 1] - s[a]))
                        t[a] = want[a] if lo <= want[a] <= hi else (lo if want[a] < lo else hi) if lo <= hi else 0.5 * (lo + hi)
        for a in range(1, n - 1):
            if free[a] and abs(t[a] - s[a]) > 0.06 * step:
                q = at(t[a])
                hit = tree.find_nearest(q)[0]
                if hit is not None and (hit - q).length < 0.5 * ell:
                    q = hit
                chain[a].co = Vector((x0, q.y, q.z))
                moved += 1
    return moved


def resymmetrise(low, src_arrays, plane, log=config.log, rebuild=False):
    """Last step of a mirrored retopo: make the result EXACTLY mirror-symmetric about x = plane with one clean
    centre line, whatever the shaping steps did to it. The better half is kept whole (no face is cut), its
    open rim is laid onto the centre plane and evened out along it, and the half is mirrored across and welded.
    Returns a small report, or None when the mesh is not a mirrored one (nothing near the plane)."""
    import bmesh
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
    V, F = src_arrays
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    mw = low.matrix_world
    bm.transform(mw)
    if not bm.faces:
        bm.free()
        return None
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    x0 = float(plane)
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])

    def score(side):
        """Lower is better: how far this half sits from the source, plus its share of poor faces."""
        fs = [f for f in bm.faces if (f.calc_center_median().x - x0) * side > 0]
        if not fs:
            return 1e9
        pick = fs[:: max(1, len(fs) // 600)]
        d = float(np.mean([tree.find_nearest(f.calc_center_median())[3] for f in pick])) / max(ell, 1e-9)
        poor = sum(1 for f in fs if len(f.verts) != 4) / len(fs)
        return d + 2.0 * poor

    # ---- 1. The usual case: the mesh already IS a mirrored one (same faces left and right) whose two halves have
    # drifted a little apart. Pair every vertex with its mirror twin, keep the better half, copy it across.
    # Nothing is cut, so no face changes shape more than the drift itself.
    from mathutils.kdtree import KDTree
    vs = bm.verts[:]
    P = np.array([v.co[:] for v in vs])
    kd = KDTree(len(vs))
    for i, p in enumerate(P):
        kd.insert(tuple(p), i)
    kd.balance()
    local = np.array([min((e.calc_length() for e in v.link_edges), default=ell) for v in vs])
    # the mesh's own mirror plane can sit a fraction of a millimetre off the source's (it was mirrored from a healed
    # or parted copy): find it from the mesh itself, or thin parts would not pair up
    ar = np.arange(len(vs))
    for _round in range(4):
        twin = np.full(len(vs), -1)
        for i, p in enumerate(P):
            _c, j, d = kd.find((2 * x0 - p[0], p[1], p[2]))
            if d < 0.45 * local[i]:
                twin[i] = j
        ok = (twin >= 0) & (twin[np.clip(twin, 0, None)] == ar)                # each is the other's twin
        pr = np.nonzero(ok & (twin != ar))[0]
        if len(pr) < 50:
            break
        mid = float(np.median((P[pr, 0] + P[twin[pr], 0]) / 2.0))
        if abs(mid - x0) < 1e-6:
            break
        x0 = mid
    is_centre = ok & (twin == np.arange(len(vs)))
    paired = ok & ~is_centre
    if (ok.mean() if len(vs) else 0) > 0.9:
        low_tree = BVHTree.FromBMesh(bm)
        Vn = np.asarray(V)

        def fit(sd):
            """How well this half matches the source, both ways (missing pieces count as much as stray ones)."""
            idx = np.nonzero(paired & ((P[:, 0] - x0) * sd > 0))[0]
            idx = idx[:: max(1, len(idx) // 1200)]
            a = np.mean([tree.find_nearest(Vector(P[i].tolist()))[3] for i in idx]) if len(idx) else 1e9
            sidx = np.nonzero((Vn[:, 0] - x0) * sd > 0)[0]
            sidx = sidx[:: max(1, len(sidx) // 2500)]
            d = np.array([low_tree.find_nearest(Vector(Vn[i].tolist()))[3] for i in sidx]) if len(sidx) else np.array([1e9])
            return float(a) + float(d.mean()) + 2.0 * float(np.percentile(d, 99))

        side = 1.0 if fit(1.0) <= fit(-1.0) else -1.0
        moved = 0.0
        for i in np.nonzero(paired & ((P[:, 0] - x0) * side > 0))[0]:
            j = int(twin[i])
            q = Vector((2 * x0 - P[i][0], P[i][1], P[i][2]))
            moved = max(moved, (vs[j].co - q).length)
            vs[j].co = q
        for i in np.nonzero(is_centre)[0]:
            vs[i].co.x = x0
        # Chevrons: where a centre-line vertex sits half a quad up or down from its neighbours to the side, the
        # quads either side of the line lean into a V. Slide each such vertex along the line until the edge to
        # its side neighbour leaves the line square.
        cset = {vs[i] for i in np.nonzero(is_centre)[0]}
        straight = _square_centre_line(cset, x0, side, tree, ell)
        if straight:
            log("symmetry: %d centre-line vertices slid along the line so the quads beside it sit square" % straight)
        lost = int((~ok).sum())
        centre = int(is_centre.sum())
        opened = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        bm.transform(mw.inverted())
        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        me.update()
        log("symmetry: result made exactly mirrored about x=%.4f (the %s half copied across; largest correction "
            "%.2f mm, centre line of %d vertices, %d vertices without a twin left as they are)" % (
                x0, "+" if side > 0 else "-", moved * 1000, centre, lost))
        return dict(side=side, centre=centre, open_edges=opened, quads=quads, tris=tris, unpaired=lost)
    if not rebuild:
        log("symmetry: only %.0f%% of the vertices have a mirror twin; the result is left as it is" % (100 * ok.mean()))
        bm.free()
        return None
    log("symmetry: only %.0f%% of the vertices have a mirror twin; rebuilding one half from the other" % (100 * ok.mean()))
    # ---- 2. Fallback: cut and mirror. The retopo usually left a centre line of its own, possibly a little off the true plane (it mirrored a
    # parted or healed copy). Cut along THAT line, then carry it onto the plane, so no face is squeezed.
    xs = np.array([v.co.x for v in bm.verts])
    nearx = xs[np.abs(xs - x0) < 2.0 * ell]
    xc, own = x0, False
    if len(nearx) >= 20:
        h, edges = np.histogram(nearx, bins=max(8, int(4.0 * ell / 2e-5)))
        k = int(h.argmax())
        if h[k] >= 20 and h[k] >= 0.15 * len(nearx):
            xc, own = float((edges[k] + edges[k + 1]) / 2), True
    if own and abs(xc - x0) > 1e-7:
        reach = 8.0 * ell
        for v in bm.verts:
            a = abs(v.co.x - xc) / reach
            if a < 1.0:
                v.co.x += (x0 - xc) * (1 - a) ** 2 * (1 + 2 * a)
    side = 1.0 if score(1.0) <= score(-1.0) else -1.0
    before = len(bm.faces)
    slack = 0.02 if own else 0.25
    drop = [f for f in bm.faces if (f.calc_center_median().x - x0) * side < -slack * ell]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    rim = {v for e in bm.edges if len(e.link_faces) == 1 for v in e.verts if abs(v.co.x - x0) < 1.6 * ell}
    if len(rim) < 3:
        bm.free()
        return None
    for v in rim:
        v.co.x = x0
    for v in bm.verts:                                         # nothing of the kept half may poke through the plane
        if v not in rim and (v.co.x - x0) * side < 0.12 * ell:
            near = any(o in rim for e in v.link_edges for o in (e.other_vert(v),))
            if (v.co.x - x0) * side < 0 or near:
                v.co.x = x0 + side * 0.35 * ell if not near else x0 + side * max((v.co.x - x0) * side, 0.35 * ell)
    # faces squeezed flat onto the plane, and doubled rim vertices, go
    flat = [f for f in bm.faces if all(v in rim for v in f.verts)]
    if flat:
        bmesh.ops.delete(bm, geom=flat, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    rim = {v for v in rim if v.is_valid}
    bmesh.ops.remove_doubles(bm, verts=list(rim), dist=0.08 * ell)
    rim = {v for v in bm.verts if abs(v.co.x - x0) < 1e-9 and any(len(e.link_faces) == 1 for e in v.link_edges)}
    # even the rim out along the centre line and relax the two rings of vertices beside it, staying on the surface
    ring1 = {e.other_vert(v) for v in rim for e in v.link_edges} - rim
    ring2 = {e.other_vert(v) for v in ring1 for e in v.link_edges} - rim - ring1
    for _ in range(3):
        new = {}
        for v in rim:
            nb = [e.other_vert(v) for e in v.link_edges if len(e.link_faces) == 1 and e.other_vert(v) in rim]
            if len(nb) == 2:
                new[v] = (v.co + nb[0].co + nb[1].co) / 3.0
        for v in ring1 | ring2:
            nb = [e.other_vert(v) for e in v.link_edges]
            if nb:
                new[v] = v.co * 0.5 + sum((o.co for o in nb), Vector()) / len(nb) * 0.5
        for v, p in new.items():
            hit = tree.find_nearest(p)[0]
            if hit is None:
                continue
            if v in rim:
                v.co = Vector((x0, hit.y, hit.z))
            elif (hit.x - x0) * side > 0.2 * ell:
                v.co = hit
    for v in bm.verts:                                         # the rim sits on the plane to the last bit
        if abs(v.co.x - x0) < 1e-6:
            v.co.x = x0
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    dup = bmesh.ops.duplicate(bm, geom=geom)["geom"]
    for v in (g for g in dup if isinstance(g, bmesh.types.BMVert)):
        v.co.x = 2.0 * x0 - v.co.x
    bmesh.ops.reverse_faces(bm, faces=[g for g in dup if isinstance(g, bmesh.types.BMFace)])
    bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if v.co.x == x0], dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    centre = sum(1 for v in bm.verts if abs(v.co.x - x0) < 1e-7)
    opened = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(len(f.verts) - 2 for f in bm.faces)
    bm.transform(mw.inverted())
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    log("symmetry: result made exactly mirrored about x=%.4f (kept the %s half; %d -> %d faces, centre line of %d "
        "vertices, %d open edges)" % (x0, "+" if side > 0 else "-", before, len(me.polygons), centre, opened))
    return dict(side=side, centre=centre, open_edges=opened, quads=quads, tris=tris)


def mirror_error(V, F, plane, samples=3000):
    """How far the shape is from being its own mirror image about x = plane: the typical (95th percentile) distance
    from mirrored surface points back to the surface, as a fraction of the model's size. About 0 for a model made
    symmetric; a few thousandths and more for a pose, clothing or a face that differs left to right."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V = np.asarray(V, float)
    if len(V) == 0:
        return 1.0
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    idx = np.arange(len(V))[:: max(1, len(V) // samples)]
    d = [tree.find_nearest(Vector((2 * plane - V[i][0], V[i][1], V[i][2])))[3] for i in idx]
    return float(np.percentile(d, 95)) / max(float(np.linalg.norm(V.max(0) - V.min(0))), 1e-12)


def merge_seam_slivers(low, plane, log=config.log, ratio=0.66, min_run=3, passes=3):
    total = 0
    for _ in range(passes):
        n = _merge_seam_slivers(low, plane, lambda *a: None, ratio, min_run)
        total += n
        if not n:
            break
    if total:
        log("symmetry: needle-thin quads beside the centre line merged into their neighbours (%d edges dissolved)" % total)
    return total


def _merge_seam_slivers(low, plane, log=config.log, ratio=0.5, min_run=3):
    """Remove the column of needle-thin quads a quad engine sometimes lays right beside the centre line.
    Where a line of vertices runs parallel to the centre line much closer to it than to the next line out, that
    line is dissolved, so each thin quad joins its neighbour into one quad of normal width. Runs shorter than
    ``min_run`` edges are left alone. Returns the number of edges dissolved."""
    import bmesh
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    mw = low.matrix_world
    bm.transform(mw)
    if not bm.edges:
        bm.free()
        return 0
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    x0 = float(plane)
    centre = {v for v in bm.verts if abs(v.co.x - x0) < 0.03 * ell}
    marked = {}
    for c in centre:
        for e in c.link_edges:
            o = e.other_vert(c)
            if o in centre or o in marked or len(o.link_edges) != 4 or not all(len(f.verts) == 4 for f in o.link_faces):
                continue
            d = (c.co - o.co)
            if d.length < 1e-9:
                continue
            # the edge that carries on away from the centre line
            out = max((x for x in o.link_edges if x is not e), key=lambda x: -(x.other_vert(o).co - o.co).normalized().dot(d.normalized()))
            p = out.other_vert(o)
            if p in centre:
                continue
            along = [x.calc_length() for x in o.link_edges if x is not e and x is not out]
            # thin = much narrower than the quad is long (its edges along the centre line)
            if along and d.length < ratio * (sum(along) / len(along)) and (o.co.x - x0) * (p.co.x - x0) > 0:
                marked[o] = c
    loop = [e for e in bm.edges if e.verts[0] in marked and e.verts[1] in marked
            and len(e.link_faces) == 2 and (e.verts[0].co.x - x0) * (e.verts[1].co.x - x0) > 0
            and marked[e.verts[0]] is not marked[e.verts[1]]]
    # keep only runs of at least min_run edges
    by_vert = {}
    for e in loop:
        for v in e.verts:
            by_vert.setdefault(v, []).append(e)
    keep, seen = [], set()
    for e0 in loop:
        if e0 in seen:
            continue
        run, stack = [], [e0]
        seen.add(e0)
        while stack:
            e = stack.pop()
            run.append(e)
            for v in e.verts:
                for g in by_vert.get(v, ()):
                    if g not in seen:
                        seen.add(g)
                        stack.append(g)
        if len(run) >= min_run:
            keep += run
    n = len(keep)
    if n:
        ends = {v for e in keep for v in e.verts}
        bmesh.ops.dissolve_edges(bm, edges=keep, use_verts=True, use_face_split=False)
        # a run's two end vertices stay behind on the edge of a five-sided face: fold each into the centre line
        tm = {v: marked[v] for v in ends if v.is_valid and marked[v].is_valid and any(len(f.verts) > 4 for f in v.link_faces)}
        if tm:
            bmesh.ops.weld_verts(bm, targetmap=tm)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-9, edges=bm.edges[:])
        bm.transform(mw.inverted())
        bm.normal_update()
        bm.to_mesh(me)
        me.update()
        log("symmetry: a sliver column beside the centre line merged into its neighbours (%d edges dissolved)" % n)
    bm.free()
    return n


def even_seam_columns(low, src_arrays, plane, log=config.log, columns=4, rounds=12):
    """Even out the widths of the quad columns beside the centre line WITHOUT changing a single face.
    A needle-thin column next to the line can only be removed by ending it somewhere, and every such end is a
    new pair of poles. Sharing the width out instead (each vertex moves across the seam to the middle of its
    inner and outer neighbour, the centre line and everything ``columns`` away staying put) gets rid of the
    needles and adds no pole. Vertices stay on the source surface. Returns the number of vertices moved."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V, F = src_arrays
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    mw = low.matrix_world
    bm.transform(mw)
    if not bm.edges:
        bm.free()
        return 0
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    x0 = float(plane)
    centre = {v for v in bm.verts if abs(v.co.x - x0) < 0.03 * ell}
    depth = {v: 0 for v in centre}
    front = list(centre)
    for k in range(1, columns + 1):
        nxt = []
        for v in front:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in depth:
                    depth[o] = k
                    nxt.append(o)
        front = nxt
    ring = bm.verts.layers.int.get("rb_joint_ring")
    pairs = {}
    for v, k in depth.items():
        if k == 0 or k >= columns or len(v.link_edges) != 4 or not all(len(f.verts) == 4 for f in v.link_faces):
            continue
        inner = [e.other_vert(v) for e in v.link_edges if depth.get(e.other_vert(v), 99) == k - 1]
        outer = [e.other_vert(v) for e in v.link_edges if depth.get(e.other_vert(v), 99) == k + 1]
        # only in calm, regular rows: next to a pole, a triangle or a tight spot there is no "across" to speak of
        calm = all(len(o.link_edges) == 4 for e in v.link_edges for o in (e.other_vert(v),) if o not in centre)
        if len(inner) == 1 and len(outer) == 1 and calm:
            a, b = inner[0], outer[0]
            along = [e.calc_length() for e in v.link_edges if e.other_vert(v) not in (a, b)]
            if (b.co - a.co).length > 0.5 * (sum(along) / max(len(along), 1)):
                pairs[v] = (a, b)
    home = {v: v.co.copy() for v in pairs}
    reach = {v: 0.35 * (pairs[v][1].co - pairs[v][0].co).length for v in pairs}
    moved = set()
    for _ in range(rounds):
        new = {}
        for v, (a, b) in pairs.items():
            d = b.co - a.co
            if d.length < 1e-9:
                continue
            t = (v.co - a.co).dot(d) / d.length_squared               # where v sits between its inner and outer neighbour
            if abs(t - 0.5) < 0.04:
                continue
            new[v] = v.co + d * ((0.5 - t) * 0.6)                      # move only ACROSS the seam, part of the way
        if not new:
            break
        for v, q in new.items():
            hit = tree.find_nearest(q)[0]
            if hit is not None and (hit - q).length < ell:
                q = hit
            if (q - home[v]).length > reach[v]:
                continue
            if (q.x - x0) * (v.co.x - x0) > 0:                         # never across the centre line
                v.co = q
                moved.add(v)
    n = len(moved)
    if n:
        bm.transform(mw.inverted())
        bm.normal_update()
        bm.to_mesh(me)
        me.update()
        log("symmetry: column widths beside the centre line evened out (%d vertices moved, no face changed)" % n)
    bm.free()
    return n


def pole_report(low, plane=None):
    """Counts of irregular vertices (not four edges) and non-quad faces: {v3, v5, v6, tris, ngons, verts, seam6}."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(low.data)
    val = np.array([len(v.link_edges) for v in bm.verts]) if bm.verts else np.zeros(0, int)
    rep = dict(verts=len(val), v3=int((val == 3).sum()), v5=int((val == 5).sum()), v6=int((val >= 6).sum()),
               tris=sum(1 for f in bm.faces if len(f.verts) == 3), ngons=sum(1 for f in bm.faces if len(f.verts) > 4))
    bm.free()
    return rep
