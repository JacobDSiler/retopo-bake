"""Joint rings in the finished quad mesh.

Neither quadrangulator can be made to put an edge loop exactly on a joint, but on a limb both of them produce
closed loops that run around it. So after the quads exist, the closed edge loop nearest each joint plane is
found and slid along the surface onto that plane, with its neighbours eased along so the spacing stays even.
The topology is not changed: no faces are added, removed or split, so the mesh stays all-quad and manifold.
"""
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import config

LAST = []          # ring specs of the most recent run (world space), for tests


def _plane(L):
    """(centre, unit normal) of a loop spec; fitted to the real cross-section when there is one."""
    pts = L.get("pts")
    if pts is not None and len(pts) >= 3:
        pts = np.asarray(pts, float)
        c = pts.mean(0)
        n = np.linalg.svd(pts - c)[2][2]
        n0 = np.asarray(L["n"], float)
        if n @ n0 < 0:
            n = -n
        return c, n / np.linalg.norm(n)
    n = np.asarray(L["n"], float)
    return np.asarray(L["c"], float), n / np.linalg.norm(n)


def _walk(e0, v0, limit=800):
    """Follow the edge loop from edge e0 through vertex v0. Returns (verts, edges, closed)."""
    verts, edges, e, v = [v0], [e0], e0, v0
    while True:
        if len(v.link_edges) != 4:
            return verts, edges, False
        fs = set(e.link_faces)
        nxt = [x for x in v.link_edges if x is not e and not (set(x.link_faces) & fs)]
        if len(nxt) != 1:
            return verts, edges, False
        e = nxt[0]
        if e is e0:
            return verts, edges, True
        v = e.other_vert(v)
        verts.append(v)
        edges.append(e)
        if len(verts) > limit:
            return verts, edges, False


def _winding(P, c, n):
    """Turns that the closed polyline P makes around the axis (c, n)."""
    a = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(a) < 0.3:
        a = np.cross(n, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    d = P - c
    ang = np.arctan2(d @ b, d @ a)
    da = np.diff(np.concatenate([ang, ang[:1]]))
    da = (da + np.pi) % (2 * np.pi) - np.pi
    return float(da.sum() / (2 * np.pi))


def find_loop(bm, c, n, rho, ell, ring=None, max_tilt=None, avoid_x=None, exclude=None):
    """Closed edge loop that runs once around the limb at (c, n) and lies nearest the plane.
    Returns (verts, info) or (None, info)."""
    reach = max(3.0 * ell, 0.9 * rho)
    kd = None
    if ring is not None and len(ring) >= 3:
        ring = np.asarray(ring, float)
        dense = np.concatenate([ring + (np.roll(ring, -1, axis=0) - ring) * f for f in (0.0, 0.33, 0.66)])
        kd = KDTree(len(dense))
        for i, p in enumerate(dense):
            kd.insert(p, i)
        kd.balance()

    def near(co):
        p = np.array(co)
        t = float((p - c) @ n)
        if abs(t) > reach:
            return False
        if kd is not None:                                   # distance to the real section, ignoring the axial part
            q = p - t * n
            return kd.find(q)[2] < max(2.0 * ell, 0.35 * rho)
        r = float(np.linalg.norm((p - c) - t * n))
        return 0.3 * rho < r < 1.9 * rho

    tube = {v for v in bm.verts if near(v.co)}
    done, best, info = set(), None, dict(candidates=0, closed=0, around=0)
    for e in bm.edges:
        if e in done or e.verts[0] not in tube or e.verts[1] not in tube:
            continue
        d = np.array(e.verts[1].co - e.verts[0].co)
        L = np.linalg.norm(d)
        if L < 1e-12 or abs(d @ n) / L > 0.6:                # runs along the limb, not around it
            continue
        info["candidates"] += 1
        verts, edges, closed = _walk(e, e.verts[1])
        done.update(edges)
        if not closed:
            continue
        info["closed"] += 1
        P = np.array([v.co[:] for v in verts])
        if abs(abs(_winding(P, c, n)) - 1.0) > 0.15:
            continue
        if avoid_x is not None and np.abs(P[:, 0] - avoid_x).min() < 0.25 * ell:
            continue                                         # runs onto the centre line: not this limb's own loop
        t = (P - c) @ n
        if np.abs(t).max() > (max_tilt if max_tilt is not None else max(5.0 * ell, 1.2 * rho)):
            continue
        if sum(1 for v in verts if v in tube) < 0.8 * len(verts):
            continue
        if exclude and any(v in exclude for v in verts):
            continue
        info["around"] += 1
        score = float(np.abs(t).mean())
        if best is None or score < best[0]:
            best = (score, verts, float(np.abs(t).max()))
    if best is None:
        return None, info
    info.update(mean_off=best[0], max_off=best[2], n=len(best[1]))
    return best[1], info


def _ring_kd(ring):
    ring = np.asarray(ring, float)
    dense = np.concatenate([ring + (np.roll(ring, -1, axis=0) - ring) * f for f in (0.0, 0.33, 0.66)])
    kd = KDTree(len(dense))
    for i, p in enumerate(dense):
        kd.insert(p, i)
    kd.balance()
    return kd


def find_strip(bm, c, n, rho, ell, ring=None):
    """The band of quads the plane (c, n) passes through around the limb. Returns (faces, crossing edges, median
    crossing-edge length) when it is one closed strip of quads each crossed on two opposite edges, else None."""
    kd = _ring_kd(ring) if ring is not None and len(ring) >= 3 else None
    faces = []
    for f in bm.faces:
        t = [float((np.array(v.co) - c) @ n) for v in f.verts]
        if min(t) >= 0 or max(t) < 0:
            continue
        q = np.array(f.calc_center_median())
        q = q - float((q - c) @ n) * n
        if kd is not None:
            if kd.find(q)[2] > max(2.0 * ell, 0.35 * rho):
                continue
        else:
            r = float(np.linalg.norm(q - c))
            if not (0.3 * rho < r < 1.9 * rho):
                continue
        faces.append(f)
    if len(faces) < 4:
        return None
    fset, edges = set(faces), {}
    for f in faces:
        if len(f.verts) != 4:
            return None
        cr = [e for e in f.edges if (float((np.array(e.verts[0].co) - c) @ n) >= 0) != (float((np.array(e.verts[1].co) - c) @ n) >= 0)]
        if len(cr) != 2 or set(cr[0].verts) & set(cr[1].verts):
            return None
        for e in cr:
            edges.setdefault(e, []).append(f)
    if any(len(v) != 2 for v in edges.values()):             # every crossing edge shared by two strip faces
        return None
    # one closed strip: walk it
    f0 = faces[0]
    seen, f, e = {f0}, f0, next(x for x in edges if f0 in edges[x])
    while True:
        g = [x for x in edges[e] if x is not f][0]
        if g is f0:
            break
        if g in seen:
            return None
        seen.add(g)
        e = next(x for x in g.edges if x in edges and x is not e)
        f = g
    if len(seen) != len(fset):
        return None
    P = np.array([(np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2 for e in edges])
    if abs(abs(_winding_unordered(P, c, n)) - 1.0) > 0.2:
        return None
    return faces, list(edges), float(np.median([e.calc_length() for e in edges]))


def _winding_unordered(P, c, n):
    """1.0 when the points surround the axis (c, n) all the way round, by angular coverage."""
    a = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(a) < 0.3:
        a = np.cross(n, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    d = P - P.mean(0)
    ang = np.sort(np.arctan2(d @ b, d @ a))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
    return 1.0 if gaps.max() < np.pi / 2 else 0.0


def _onto(surf, q, c=None, n=None):
    """Nearest point on the surface; with a plane given, on the surface and on that plane."""
    q = np.asarray(q, float)
    for _ in range(3 if n is not None else 1):
        hit = surf.find_nearest(Vector(q))
        if hit[0] is None:
            break
        q = np.array(hit[0])
        if n is not None:
            q = q - n * float((q - c) @ n)
    return q


def cut_ring(bm, surf, c, n, rho, ell, ring=None):
    """Loop cut on the plane: every quad of the strip is split in two, giving a new closed edge loop exactly on
    the plane and nothing but quads. Returns the new ring's vertices or None when the strip is not clean."""
    st = find_strip(bm, c, n, rho, ell, ring)
    if st is None:
        return None
    faces, edges, _s = st
    geom = list({v for f in faces for v in f.verts}) + list({e for f in faces for e in f.edges}) + faces
    res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector(c), plane_no=Vector(n), dist=1e-7)
    new = [x for x in res["geom_cut"] if isinstance(x, bmesh.types.BMVert)]
    if len(new) < 4:
        return None
    for v in new:
        v.co = _onto(surf, v.co, c, n)
    return new


def even_out(bm, surf, max_aspect=2.2, budget=0.2, log=config.log):
    """Long thin quads: where a closed band of quads round a limb is much longer than wide, loop cuts divide it
    into roughly square ones. All-quad in, all-quad out. ``budget`` caps the added faces (fraction of the mesh)."""
    nf0 = len(bm.faces)
    visited, found = set(), []
    for e0 in sorted(bm.edges, key=lambda e: -e.calc_length()):
        if e0 in visited or len(e0.link_faces) != 2:
            continue
        ring, faces, e, f, closed = [e0], [], e0, e0.link_faces[0], False
        fseen = set()
        while len(faces) < 160:
            if len(f.verts) != 4 or f in fseen:
                break
            fseen.add(f)
            faces.append(f)
            op = next((x for x in f.edges if not (set(x.verts) & set(e.verts))), None)
            if op is None:
                break
            if op is e0:
                closed = True
                break
            ring.append(op)
            nxt = [g for g in op.link_faces if g is not f]
            if not nxt:
                break
            e, f = op, nxt[0]
        visited.update(ring)
        if not closed or len(faces) < 6:
            continue
        rs = set(ring)
        asp = []
        for g in faces:
            lon = [x.calc_length() for x in g.edges if x in rs]
            wid = [x.calc_length() for x in g.edges if x not in rs]
            asp.append(np.mean(lon) / max(np.mean(wid), 1e-12))
        if np.percentile(asp, 25) < max_aspect:
            continue
        found.append((float(np.median(asp)), ring, len(faces)))
    found.sort(key=lambda x: -x[0])
    added = strips = 0
    before = set(bm.verts)
    for med, ring, k in found:
        cuts = int(min(5, max(1, round(med / 1.5) - 1)))
        if added >= budget * nf0:                            # checked before, so a strip and its mirror stay together
            break
        ring = [e for e in ring if e.is_valid]
        try:
            bmesh.ops.subdivide_edgering(bm, edges=ring, cuts=cuts, interp_mode="LINEAR", smooth=0.0,
                                         profile_shape="LINEAR", profile_shape_factor=0.0)
        except Exception as ex:                              # an awkward ring: leave it as it was
            log("rings: could not divide a strip (%s)" % ex)
            continue
        added += cuts * k
        strips += 1
    new = list(set(bm.verts) - before)
    for v in new:
        v.co = _onto(surf, v.co)
    for _ in range(3):                                       # settle the new loops: slide toward the neighbours' mean
        tgt = {}
        for v in new:
            nb = [e.other_vert(v) for e in v.link_edges]
            if len(nb) == 4:
                m = np.mean([np.array(x.co) for x in nb], axis=0)
                tgt[v] = 0.5 * np.array(v.co) + 0.5 * m
        for v, q in tgt.items():
            v.co = _onto(surf, q)
    if strips:
        log("rings: %d long strips divided (+%d quads, %.0f%%) so limb quads are closer to square" % (
            strips, added, 100.0 * added / max(nf0, 1)))
    return dict(strips=strips, added=added)


def _decide(bm, c, n, rho, ell, ring, taken, avoid_x=None, snap_frac=0.5):
    """What to do for a ring on the plane (c, n): ("slide", verts, info), ("cut", None, info) or (None, None, info)."""
    verts, info = find_loop(bm, c, n, rho, ell, ring, avoid_x=avoid_x, exclude=taken)
    st = find_strip(bm, c, n, rho, ell, ring)
    spacing = st[2] if st is not None else None
    if verts is not None and (spacing is None or info["mean_off"] <= snap_frac * spacing):
        if spacing is not None or info["mean_off"] <= max(2.0 * ell, 0.4 * rho):
            return "slide", verts, info
    if st is not None:
        return "cut", None, info
    return None, None, info


def _slide(bm, surf, verts, c, n, ell, frozen, only=None):
    """Move a closed loop onto the plane along the surface; nearby vertices ease along so spacing stays even.
    ``only`` limits which vertices may move (one side of a mirrored mesh). Returns the largest move."""
    P0 = np.array([v.co[:] for v in verts])
    t0 = (P0 - c) @ n
    span = max(3.0 * ell, 2.5 * float(np.abs(t0).max()))
    kd = KDTree(len(verts))
    for i, p in enumerate(P0):
        kd.insert(p, i)
    kd.balance()
    loop_set = set(verts)
    for v in bm.verts:
        if v in loop_set or v in frozen or (only is not None and v not in only):
            continue
        p = np.array(v.co)
        _co, j, dist = kd.find(p)
        if dist > span * 1.5:
            continue
        a = abs(float((p - c) @ n) - t0[j]) / span
        if a >= 1.0:
            continue
        w = (1 - a) ** 2 * (1 + 2 * a)                        # smooth 1 -> 0
        if abs(t0[j] * w) < 1e-7:
            continue
        # follow the surface by the change in its nearest point, so a vertex keeps its own offset from the
        # surface (snapping straight onto it would pile neighbours up on a crease such as the centre line)
        v.co = p + (_onto(surf, p - n * t0[j] * w) - _onto(surf, p))
    moved = 0.0
    for v, p, t in zip(verts, P0, t0):
        if only is not None and v not in only:
            continue
        q = p + (_onto(surf, p - n * t) - _onto(surf, p))
        q = q - n * float((q - c) @ n)                        # exactly on the plane
        v.co = q
        moved = max(moved, float(np.linalg.norm(q - p)))
    return moved


def _mirror_map(bm, x0, ell, side):
    """({far-side vertex: its partner on ``side``}, centre-line vertices, unmatched count) of a mirrored mesh."""
    src = [v for v in bm.verts if (v.co.x - x0) * side > 1e-7]
    kd = KDTree(max(len(src), 1))
    for i, v in enumerate(src):
        kd.insert(v.co, i)
    kd.balance()
    pair, centre, lost, used = {}, set(), 0, set()
    for v in bm.verts:
        dx = (v.co.x - x0) * side
        if abs(dx) <= 1e-7:
            centre.add(v)
        elif dx < 0 and src:
            _co, j, d = kd.find((2 * x0 - v.co.x, v.co.y, v.co.z))
            if d < 0.05 * ell and j not in used:              # a true mirror image, and nobody else's partner
                pair[v] = src[j]
                used.add(j)
            else:
                lost += 1
    return pair, centre, lost


def enforce(low, loops, log=config.log, source=None, even=True, support=True, budget=0.2, mirror_x=None):
    """Finish the quad mesh for animation: divide long limb quads, put a closed edge loop on every joint plane
    (slide the nearest one, or loop-cut), and give knees and elbows a support loop on each side.
    ``loops`` are {c, n, rho, [pts], label} in world space; ``source`` is (V, F) world arrays of the surface new
    vertices are placed on (default: the low-poly itself). With ``mirror_x`` the mesh is mirror-symmetric about
    x = mirror_x and stays exactly so: both sides get the same cuts, one side is shaped, the other copies it.
    Returns per-ring results {label, ok, how, n}."""
    if not loops:
        return []
    me = low.data
    bm = bmesh.new()
    bm.from_mesh(me)
    mw = low.matrix_world
    bm.transform(mw)
    if source is not None:
        V, F = source
        surf = BVHTree.FromPolygons([tuple(float(x) for x in p) for p in np.asarray(V)],
                                    [tuple(int(i) for i in f) for f in F])
    else:
        surf = BVHTree.FromBMesh(bm)                         # the surface before any vertex moves
    if even:
        even_out(bm, surf, budget=budget, log=log)
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    x0 = None if mirror_x is None else float(mirror_x)

    def mir(c, n):
        return np.array([2 * x0 - c[0], c[1], c[2]]), np.array([-n[0], n[1], n[2]])

    def off_centre(c, rho):
        return x0 is not None and abs(c[0] - x0) > 0.5 * rho

    side = 1.0
    if x0 is not None:
        sx = [np.sign(_plane(L)[0][0] - x0) for L in loops
              if not L["label"].endswith("(mirror)") and off_centre(_plane(L)[0], float(L["rho"]))]
        side = -1.0 if sum(sx) < 0 else 1.0

    # ---- 1. decide every ring on the untouched mesh; make the cuts (both sides) now, remember the slides
    taken, out, slides, last = set(), [], [], None
    for L in loops:
        c, n = _plane(L)
        rho = float(L["rho"])
        kind = L["label"].split()[0]
        if x0 is not None and L["label"].endswith("(mirror)") and last is not None:
            r = dict(label=L["label"], ok=last["ok"], how=last.get("how"), n=last.get("n", 0))
            if last["ok"]:
                r["plane"] = mir(*last["plane"])
                if last["how"] == "cut":
                    new = cut_ring(bm, surf, r["plane"][0], r["plane"][1], rho, ell, None)
                    r["ok"] = bool(new)
                    taken.update(new or [])
            out.append(r)
            continue
        av = x0 if off_centre(c, rho) else None
        r = dict(label=L["label"], ok=False, how=None, n=0)
        tries = [(c, L.get("pts"), 0.0)]
        if kind in ("hip", "shoulder"):                       # poles crowd the top of a limb: try further down it
            tries += [(c + n * k * rho, None, k * rho) for k in (0.5, 1.0, 1.5)]
        info = {}
        for c_try, ring, along in tries:
            how, verts, info = _decide(bm, c_try, n, rho, ell, ring, taken, av)
            if how == "slide":
                taken.update(verts)
                slides.append((verts, c_try, n))
                r.update(ok=True, how="slid", n=len(verts), plane=(c_try, n))
            elif how == "cut":
                new = cut_ring(bm, surf, c_try, n, rho, ell, ring)
                if not new:
                    continue
                taken.update(new)
                r.update(ok=True, how="cut", n=len(new), plane=(c_try, n))
            if r["ok"]:
                if along:
                    log("rings: %s placed %.0f mm further along the limb" % (L["label"], along * 1000))
                break
        if not r["ok"]:
            log("rings: no clean loop possible at %s (%d candidate edges, %d closed loops)" % (
                L["label"], info.get("candidates", 0), info.get("closed", 0)))
        out.append(r)
        last = r
    # ---- 2. support loops beside knees and elbows, where no loop of its own already sits there
    sup = 0
    if support:
        for L, r in zip(loops, out):
            if not r["ok"] or L["label"].split()[0] not in ("knee", "elbow"):
                continue
            c, n = r["plane"]
            rho = float(L["rho"])
            for sgn in (-1.0, 1.0):
                c2 = c + n * sgn * 0.75 * rho
                verts, _i = find_loop(bm, c2, n, rho, ell, None, max_tilt=0.4 * rho, exclude=taken)
                if verts is not None:
                    taken.update(verts)
                    continue
                new = cut_ring(bm, surf, c2, n, rho, ell, None)
                if new:
                    taken.update(new)
                    sup += 1
        if sup:
            log("rings: %d support loops added beside knees and elbows" % sup)
    # ---- 3. shape: slide the chosen loops onto their planes (one side only when mirrored), then copy across
    pair, centre, only = {}, set(), None
    if x0 is not None:
        pair, centre, lost = _mirror_map(bm, x0, ell, side)
        if lost:
            log("rings: %d vertices have no mirror partner (left where they are)" % lost)
        only = {v for v in bm.verts if (v.co.x - x0) * side > 1e-7} | centre
    frozen = set()
    for verts, c, n in slides:
        _slide(bm, surf, verts, c, n, ell, frozen, only)
        frozen.update(verts)
    if x0 is not None:
        for v in centre:
            v.co.x = x0
        for v, p in pair.items():
            v.co = (2 * x0 - p.co.x, p.co.y, p.co.z)
    # ---- 4. verify and mark
    marked = set()
    for L, r in zip(loops, out):
        if not r["ok"]:
            continue
        c, n = r.pop("plane")
        verts, info = find_loop(bm, c, n, float(L["rho"]), ell, None)
        if verts is not None and info["max_off"] < 0.05 * ell:
            marked.update(verts)
            r["n"] = len(verts)
            log("rings: %s -> closed loop of %d edges on the joint plane (%s)" % (
                L["label"], len(verts), "new loop cut in" if r["how"] == "cut" else "existing loop slid"))
        else:
            r["ok"] = False
            log("rings: %s did not end up as a clean loop on its plane" % L["label"])
    bm.verts.index_update()
    ring_verts = sorted(v.index for v in marked if v.is_valid)
    bm.transform(mw.inverted())
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    # remember the rings on the mesh (an integer point attribute: 1 on ring vertices)
    if ring_verts:
        at = me.attributes.get("rb_joint_ring") or me.attributes.new("rb_joint_ring", "INT", "POINT")
        vals = np.zeros(len(me.vertices), np.int32)
        vals[ring_verts] = 1
        at.data.foreach_set("value", vals)
    return out


def check(low, loops, tol=0.05):
    """For each loop spec: is there a closed edge loop around the limb lying on the plane (within tol * edge length)?"""
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bm.transform(low.matrix_world)
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    res = []
    for L in loops:
        c, n = _plane(L)
        verts, info = find_loop(bm, c, n, float(L["rho"]), ell, L.get("pts"))
        ok = verts is not None and info["max_off"] <= tol * ell
        res.append(dict(label=L["label"], ok=bool(ok), found=verts is not None,
                        max_off=info.get("max_off"), n=info.get("n", 0), ell=ell))
    bm.free()
    return res
