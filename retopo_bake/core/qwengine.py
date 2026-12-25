"""QuadWild engine glue (bpy side): export, run, import, and the deformation-derived direction field."""
import os
import time
import shutil
import tempfile

import bmesh
import bpy
import numpy as np

from . import config, quadwild


def available():
    return quadwild.find_binaries() is not None


def deform_field(src, min_strength=0.12, conf_min=0.0, log=config.log):
    """Source-face centroids, unit directions and strength (anisotropy, ln) from the humanoid rig analysis.
    Returns None when the analysis fails (not a standing biped, ...)."""
    from . import deform, detail
    try:
        V, F = detail.world_arrays(src)
        tri = [(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)]
        T = np.array(tri, dtype=int)
        res = deform.analyse(V, T, log=lambda *a: log("field: " + " ".join(str(x) for x in a)))
    except Exception as e:
        log("field: deformation analysis failed (%s); using QuadWild's own field" % e)
        return None
    C = V[T].mean(1)
    S = np.asarray(res["dir_strength"], float) * (np.asarray(res["dir_conf"]) >= conf_min)
    # steer limbs only (arms, legs, hands, feet); torso/head keep QuadWild's own curvature field, where
    # conflicting stress directions made folds
    try:
        names = list(res["skeleton"].names)
        idx = res["weights"][0]
        limb = np.array([any(k in n for k in ("arm", "hand", "thigh", "shin", "foot")) for n in names])
        S = S * limb[idx[T[:, 0], 0]]
    except Exception as e:
        log("field: limb mask unavailable (%s)" % e)
    return C, np.asarray(res["dir"], float), S, T


def smooth_cross(V, F, n, d0, lock, iters=60, self_w=0.6, lock_w=1.5):
    """Smooth a 4-RoSy (cross) field over the triangle graph. Neighbouring directions are carried across the
    shared edge, snapped to the nearest quarter turn, and averaged; faces with ``lock`` > 0 are pulled back
    towards their measured direction. Without this the per-face stress directions are noise, QuadWild sees
    thousands of singularities and cannot go below a very high quad count."""
    nF = len(F)
    ek = {}
    A, B = [], []
    for fi in range(nF):
        for k in range(3):
            a, b = int(F[fi, k]), int(F[fi, (k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            if key in ek:
                fj = ek[key]
                A += [fi, fj]; B += [fj, fi]
            else:
                ek[key] = fi
    A = np.array(A, int); B = np.array(B, int)
    if len(A) == 0:
        return d0
    # transport b -> a: rotation taking n[b] to n[a] (about n[b] x n[a])
    ax = np.cross(n[B], n[A])
    sn = np.linalg.norm(ax, axis=1)
    cs = np.einsum("ij,ij->i", n[B], n[A])
    ax = ax / np.maximum(sn, 1e-12)[:, None]
    def transport(vec):
        # Rodrigues rotation of vec by angle atan2(sn, cs) about ax
        return (vec * cs[:, None] + np.cross(ax, vec) * sn[:, None] + ax * np.einsum("ij,ij->i", ax, vec)[:, None] * (1 - cs[:, None]))
    d = d0.copy()
    for _ in range(iters):
        t = transport(d[B])
        da = d[A]; na = n[A]
        ang = np.arctan2(np.einsum("ij,ij->i", np.cross(na, da), t), np.einsum("ij,ij->i", da, t))
        k = np.round(ang / (np.pi / 2))
        th = -k * (np.pi / 2)
        c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
        t = t * c + np.cross(na, t) * s_ + na * np.einsum("ij,ij->i", na, t)[:, None] * (1 - c)
        acc = np.zeros_like(d)
        np.add.at(acc, A, t)
        acc += self_w * d + lock_w * lock[:, None] * d0      # d0 of unlocked faces is QuadWild's own field
        acc -= n * np.einsum("ij,ij->i", n, acc)[:, None]
        L = np.linalg.norm(acc, axis=1)
        d = np.where(L[:, None] > 1e-9, acc / np.maximum(L, 1e-12)[:, None], d)
    return d


class FieldSource:
    """The deformation analysis, computed once per retopo and turned into a QuadWild field hook per attempt
    (the remesh may run on a warped copy, so the lookup positions are warped the same way)."""

    def __init__(self, src, min_strength=0.12, log=config.log):
        self.data = deform_field(src, min_strength, log=log)
        self.min_strength, self.log = min_strength, log

    def __bool__(self):
        return self.data is not None

    def fn(self, warp=None):
        C, D, S, _T = self.data
        if warp is not None and warp.regions:
            C = warp.apply(C)
        return make_field_fn(C, D, S, self.min_strength, self.log)


def make_field_fn(C, D, S, min_strength=0.12, log=config.log, iters=60):
    from mathutils import kdtree
    kd = kdtree.KDTree(len(C))
    for i, c in enumerate(C):
        kd.insert(tuple(float(x) for x in c), i)
    kd.balance()
    stats = {}
    # nearly every triangle bends a little in some pose; only the clearly directional third drives the field
    min_strength = max(min_strength, float(np.percentile(S[S > 0], 40)) if (S > 0).any() else 1.0)

    def fn(V, F, lines):
        V = np.asarray(V, float)
        F = np.asarray([f[:3] for f in F], int)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        cen = V[F].mean(1)
        out = list(lines[:2])
        base = np.array([[float(x) for x in l.split()] for l in lines[2:2 + len(F)]])
        d0 = base.copy()
        lock = np.zeros(len(F))
        for i in range(len(F)):
            _co, j, _d = kd.find(tuple(float(x) for x in cen[i]))
            if S[j] < min_strength:
                continue
            d = D[j] - n[i] * float(D[j] @ n[i])
            L = np.linalg.norm(d)
            if L < 1e-6:
                continue
            d0[i] = d / L
            lock[i] = min(1.0, S[j] / (3 * min_strength))
        new = smooth_cross(V, F, n, d0, lock, iters=iters)
        stats["used"], stats["faces"] = int((lock > 0).sum()), len(F)
        log("field: deformation direction on %d of %d faces (smoothed)" % (stats["used"], len(F)))
        out += ["%f %f %f" % tuple(r) for r in new]
        return out
    fn.stats = stats
    return fn


def _export_obj(me_obj, path):
    me = me_obj.data
    with open(path, "w") as f:
        for v in me.vertices:
            f.write("v %.9g %.9g %.9g\n" % tuple(v.co))
        for p in me.polygons:
            f.write("f " + " ".join(str(i + 1) for i in p.vertices) + "\n")


def _import_obj(path, ob):
    V, F = quadwild.read_obj(path)
    me = bpy.data.meshes.new(ob.data.name + "_qw")
    me.from_pydata(V, [], F)
    me.update()
    old = ob.data
    ob.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    # QuadWild leaves a few unreferenced / duplicate vertices at patch borders
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    ext = max(max(v.co[i] for v in bm.verts) - min(v.co[i] for v in bm.verts) for i in range(3)) if bm.verts else 1.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(1e-7, ext * 1e-5))
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _cut_loops(V, F, rosy_lines, loops, log=config.log):
    """Cut each hot-spot ring into QuadWild's remeshed triangles and return (V, F, rosy lines, sharp edge list).
    The ring is the real cross-section of the source (``pts``); triangles near it are snapped to its plane
    where they are close, cut along it, and the cut edges become sharp features, so the patch layout, and so
    the quads, must run a ring there."""
    import bmesh as _bm
    from mathutils.kdtree import KDTree
    V = np.asarray(V, float)
    F = np.asarray([f[:3] for f in F], int)
    old_rosy = np.array([[float(x) for x in l.split()] for l in rosy_lines[2:2 + len(F)]])
    old_cen = V[F].mean(1)
    ell = float(np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))
    bm = _bm.new()
    vs = [bm.verts.new(tuple(p)) for p in V]
    for f in F:
        try:
            bm.faces.new([vs[i] for i in f])
        except ValueError:
            pass
    ring_edges = []          # list of (plane_co, plane_no, ring pts, basis)
    done = 0
    for L in loops:
        P = np.asarray(L["pts"], float)
        if len(P) < 8:
            continue
        c = P.mean(0)
        u, sv, vt = np.linalg.svd(P - c, full_matrices=False)
        n = vt[2]
        # densify the ring so the distance lookup is smooth
        Pd = [P[i] + (P[(i + 1) % len(P)] - P[i]) * t for i in range(len(P)) for t in np.linspace(0, 1, max(1, int(np.linalg.norm(P[(i + 1) % len(P)] - P[i]) / (ell * 0.4))), endpoint=False)]
        kd = KDTree(len(Pd))
        for i, p in enumerate(Pd):
            kd.insert(tuple(p), i)
        kd.balance()
        bm.verts.ensure_lookup_table()
        near_v = [v for v in bm.verts if kd.find(tuple(v.co))[2] < 1.5 * ell]
        if not near_v:
            continue
        near_set = set(near_v)
        faces = [f for f in bm.faces if all(v in near_set for v in f.verts)]
        edges = list({e for f in faces for e in f.edges})
        verts = list({v for f in faces for v in f.verts})
        if not faces:
            continue
        res = _bm.ops.bisect_plane(bm, geom=verts + edges + faces, plane_co=tuple(c), plane_no=tuple(n), dist=0.12 * ell)
        cut_set = {x for x in res["geom_cut"] if isinstance(x, _bm.types.BMEdge)}
        ring_edges.append((c, n, kd, vt[0], vt[1], cut_set, float(np.linalg.norm(P - c, axis=1).mean())))
        done += 1
    _bm.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    bm.faces.index_update()
    V2 = np.array([tuple(v.co) for v in bm.verts])
    F2 = np.array([[v.index for v in f.verts] for f in bm.faces], int)
    # direction field for the new triangles: nearest old triangle's direction, projected into the new plane
    kdf = KDTree(len(old_cen))
    for i, p in enumerate(old_cen):
        kdf.insert(tuple(p), i)
    kdf.balance()
    nn = np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]])
    nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-20)[:, None]
    cen2 = V2[F2].mean(1)
    R2 = np.zeros((len(F2), 3))
    for i, p in enumerate(cen2):
        d = old_rosy[kdf.find(tuple(p))[1]]
        d = d - nn[i] * float(d @ nn[i])
        L2 = np.linalg.norm(d)
        R2[i] = d / L2 if L2 > 1e-9 else np.cross(nn[i], [0.0, 0.0, 1.0])
    # around each ring the field is turned to run along / around the limb, fading out over about a limb radius,
    # so the quads there form closed loops parallel to the ring instead of crossing it on a diagonal
    if os.environ.get("RING_FIELD", "1") != "0":
        for c, n, kd, bu, bv, cut_set, rho in ring_edges:
            t = (cen2 - c) @ n
            band = np.nonzero(np.abs(t) < 1.8 * rho)[0]
            for i in band:
                q = cen2[i] - t[i] * n
                if kd.find(tuple(q))[2] > 0.5 * rho:
                    continue
                tgt = n - nn[i] * float(n @ nn[i])
                lt = np.linalg.norm(tgt)
                if lt < 0.2:                                  # face nearly square-on to the limb axis: leave it
                    continue
                tgt /= lt
                a = abs(t[i]) / rho
                w = 1.0 if a < 0.7 else max(0.0, 1.0 - (a - 0.7) / 1.1)
                d = R2[i]
                best = max((d, np.cross(nn[i], d), -d, -np.cross(nn[i], d)), key=lambda x: float(x @ tgt))
                m = best * (1 - w) + tgt * w
                lm = np.linalg.norm(m)
                if lm > 1e-9:
                    R2[i] = m / lm
    sharp = []
    cut_edges = 0
    gap = float(os.environ.get("RING_GAP", "0")) * 2 * np.pi
    for c, n, kd, bu, bv, cut_set, _rho in ring_edges:
        for e in cut_set:
            if not e.is_valid or len(e.link_faces) != 2:
                continue
            a, b = e.verts
            mid = (np.array(a.co) + np.array(b.co)) / 2
            if kd.find(tuple(mid))[2] > 1.5 * ell:
                continue
            for f in e.link_faces:
                vi = [v.index for v in f.verts]
                for k in range(3):
                    if {vi[k], vi[(k + 1) % 3]} == {a.index, b.index}:
                        sharp.append("%s,%d,%d" % (os.environ.get("RING_KIND", "1"), f.index, k))
            cut_edges += 1
    bm.free()
    if os.environ.get("RING_NOSHARP"):
        sharp = []
    log("loops: %d rings cut in, %d ring edges marked sharp (%d triangles)" % (done, cut_edges, len(F2)))
    rl = list(rosy_lines[:2])
    rl[0] = str(len(F2))
    rl += ["%f %f %f" % tuple(r) for r in R2]
    return V2, F2, rl, sharp


# Combing the field along the centre line was tried as a way to keep poles off the seam (bands of 1.5 to 5 quads,
# with and without re-smoothing): in every variant it ADDED poles on and near the seam (38 -> 56..70 on the test
# character), because the combed band fights the natural flow next to it. It stays here, off, for experiments only.
OPTIONS = {"pole_guard": True, "comb_seam": os.environ.get("RB_SEAM_COMB", "0") == "1",
           "cap": os.environ.get("RB_QW_CAP", "0") == "1"}


def _align_seam(V, F, lines, target, tol, log=config.log):
    """Poles are where the direction field turns. Beside the centre line the field is combed to run straight
    along the line (full strength next to it, fading out over a few quads), so it has nowhere to turn there:
    the quads come out as plain rows and columns along the seam and the poles settle further out."""
    V = np.asarray(V, float)
    F3 = np.asarray([f[:3] for f in F], int)
    n = np.cross(V[F3[:, 1]] - V[F3[:, 0]], V[F3[:, 2]] - V[F3[:, 0]])
    area2 = np.linalg.norm(n, axis=1)
    n /= np.maximum(area2, 1e-20)[:, None]
    cen = V[F3].mean(1)
    cap = (np.abs(V[:, 0]) < tol)[F3].all(1)
    surf = float(area2[~cap].sum()) / 2.0
    ell = (surf / max(target / 2.0, 1.0)) ** 0.5                      # the quad size this half will get
    band = float(os.environ.get("RB_SEAM_BAND", "3.0")) * ell
    lock = np.zeros(len(F3))
    R = np.array([[float(x) for x in l.split()] for l in lines[2:2 + len(F3)]])
    xh = np.array([1.0, 0.0, 0.0])
    done = 0
    for i in np.nonzero(~cap & (np.abs(cen[:, 0]) < band))[0]:
        tgt = np.cross(n[i], xh)                                      # along the seam, in the surface
        lt = np.linalg.norm(tgt)
        if lt < 0.35:                                                 # surface lying flat against the plane: no seam direction
            continue
        tgt /= lt
        a = abs(cen[i, 0]) / band
        w = 1.0 if a < 0.4 else (1.0 - (a - 0.4) / 0.6) ** 2
        d = R[i] - n[i] * float(R[i] @ n[i])
        ld = np.linalg.norm(d)
        d = d / ld if ld > 1e-9 else tgt
        best = max((d, np.cross(n[i], d), -d, -np.cross(n[i], d)), key=lambda x: float(x @ tgt))
        m = best * (1 - w) + tgt * w
        lm = np.linalg.norm(m)
        if lm > 1e-9:
            R[i] = m / lm
            lock[i] = w
            done += 1
    it = int(os.environ.get("RB_SEAM_SMOOTH", "25"))
    if it > 0 and done:                                               # let the rest of the field settle against the combed band
        R = smooth_cross(V, F3, n, R, lock, iters=it)
    log("field: combed straight along the centre line on %d faces (a band of %.0f mm) to keep poles off the seam" % (
        done, band * 1000))
    return list(lines[:2]) + ["%f %f %f" % tuple(r) for r in R] + list(lines[2 + len(F3):])


def make_refine(loops, plane_tol=None, field_fn=None, log=config.log, target=None):
    """Combined refine hook for quadwild.run: field override, ring cuts, and (half mode) the seam rim."""
    def fn(V, F, rosy_lines, sharp_lines):
        lines = rosy_lines
        if field_fn is not None:
            lines = field_fn(V, F, lines) or lines
        sharp = []
        if loops:
            V, F, lines, sharp = _cut_loops(V, F, lines, loops, log)
            F = [list(map(int, t)) for t in F]
        if plane_tol is not None and target and OPTIONS.get("comb_seam", False):
            try:
                lines = _align_seam(V, F, lines, target, plane_tol, log)
            except Exception as e:
                log("field: seam combing skipped (%s)" % e)
        if plane_tol is not None:
            ps = _plane_sharp(plane_tol)(V, F, lines)
            sharp += ps[1:]
        return V, np.asarray(F, int), lines, [str(len(sharp))] + sharp
    return fn


def _plane_sharp(tol):
    """Hook for quadwild.run: mark the rim of the flat cap on the x=0 plane as a sharp feature so the quads
    line up with the seam (the file lists "kind,face,edge-in-face")."""
    def fn(V, F, lines):
        V = np.asarray(V, float)
        F = np.asarray([f[:3] for f in F], int)
        on = np.abs(V[:, 0]) < tol
        cap = on[F].all(1)
        out = []
        edge_faces = {}
        for fi, f in enumerate(F):
            for k in range(3):
                a, b = int(f[k]), int(f[(k + 1) % 3])
                edge_faces.setdefault((min(a, b), max(a, b)), []).append((fi, k))
        for (a, b), fl in edge_faces.items():
            if on[a] and on[b] and len(fl) == 2 and cap[fl[0][0]] != cap[fl[1][0]]:
                for fi, k in fl:
                    out.append("1,%d,%d" % (fi, k))
        return [str(len(out))] + out
    return fn


def quadrangulate_half(work, target, field_fn=None, seed=7, log=config.log, loops=()):
    """X-symmetric QuadWild: quadrangulate the +X half of the (already symmetric, centre plane at x=0) mesh, mirror
    it and weld. Returns (ok, info); ``work`` is untouched on failure.

    The half is handed over OPEN, its cut edge a plain border. It used to be closed with a flat cap whose rim was
    marked as a sharp feature; the engine then had to mesh a razor edge all along the centre line, and it answered
    with bundles of needle-thin columns beside the line, a knot at the throat and a braid over the crown. With an
    open border it simply runs its rows straight up to the edge. The capped way is kept as the fallback."""
    if OPTIONS.get("cap", False):
        return _quadrangulate_half(work, target, field_fn, seed, log, loops, True)
    ok, info = _quadrangulate_half(work, target, field_fn, seed, log, loops, False)
    if not ok:
        log("quadwild: open-border half failed; trying the capped half")
        ok, info = _quadrangulate_half(work, target, field_fn, seed, log, loops, True)
    return ok, info


SEAM_OK = 0.25


def seam_bunching(me, plane=0.0, matrix=None):
    """How much of the centre line (plane x=``plane``) has thin columns bunched up beside it: the line is cut into
    stretches (by height, front and back apart) and the answer is the share of stretches where most of the quads
    within a face and a half of the line are over twice as long as wide. Tidy results score under 0.2."""
    V = np.array([(matrix @ v.co)[:] if matrix is not None else v.co[:] for v in me.vertices], float)
    Q = np.array([p.vertices[:] for p in me.polygons if len(p.vertices) == 4], int)
    if len(Q) < 50:
        return 0.0
    P = V[Q]
    e = np.linalg.norm(P - np.roll(P, -1, 1), axis=2)
    a, b = (e[:, 0] + e[:, 2]) / 2, (e[:, 1] + e[:, 3]) / 2
    asp = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-12)
    C = P.mean(1)
    strip = np.abs(C[:, 0] - plane) < 1.5 * float(np.median(e))
    if strip.sum() < 40:
        return 0.0
    C, thin, P = C[strip], asp[strip] > 2.0, P[strip]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    z0, z1 = C[:, 2].min(), C[:, 2].max()
    key = np.minimum(((C[:, 2] - z0) / max(z1 - z0, 1e-9) * 14).astype(int), 13) * 2 + (n[:, 1] > 0)
    bad = tot = 0
    for k in np.unique(key):
        m = key == k
        if m.sum() >= 8:
            tot += 1
            bad += thin[m].mean() > 0.5
    return bad / float(max(tot, 1))


def _quadrangulate_half(work, target, field_fn, seed, log, loops, capped):
    d = tempfile.mkdtemp(prefix="rb_qwh_")
    try:
        bm = bmesh.new()
        bm.from_mesh(work.data)
        ext = max(max(v.co[i] for v in bm.verts) - min(v.co[i] for v in bm.verts) for i in range(3))
        tol = ext * 1e-4
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0),
                               plane_no=(1, 0, 0), clear_inner=True, dist=1e-7)
        for v in bm.verts:
            if abs(v.co[0]) < 1e-6:
                v.co[0] = 0.0
        if sum(1 for v in bm.verts if v.co[0] < -tol) or not bm.faces:
            raise RuntimeError("could not cut the mesh at x=0")
        be = [e for e in bm.edges if e.is_boundary]
        if not be:
            # nothing crosses the centre plane (a pair of boots, gloves, earrings): the half is a closed shape of
            # its own, so it is quadrangulated as it stands and mirrored
            log("quadwild: nothing crosses the centre line; one side is retopologised and mirrored")
        if capped and be:
            cap = bmesh.ops.holes_fill(bm, edges=be, sides=100000)["faces"]
            bmesh.ops.triangulate(bm, faces=cap)
        me = bpy.data.meshes.new("rb_half")
        bm.to_mesh(me)
        bm.free()
        half = bpy.data.objects.new("rb_half", me)
        _export_obj(half, os.path.join(d, "in.obj"))
        bpy.data.objects.remove(half)
        bpy.data.meshes.remove(me)
        side = [L for L in loops if np.mean(np.asarray(L["pts"])[:, 0]) > -tol * 50]       # +X half (and centred rings)
        out, info = quadwild.run(os.path.join(d, "in.obj"), d, target=max(100, target // 2),
                                 refine=make_refine(side, plane_tol=tol, field_fn=field_fn, log=log, target=target), seed=seed, log=log)
        V, F = quadwild.read_obj(out)
        V = np.asarray(V, float)
        on = np.abs(V[:, 0]) < tol
        keep = [f for f in F if not all(on[i] for i in f)]
        rb = bmesh.new()
        vs = [rb.verts.new(tuple(p)) for p in V]
        for f in keep:
            try:
                rb.faces.new([vs[i] for i in f])
            except ValueError:
                pass
        # the pipeline's snap_plane welds everything within 2e-4 of the diagonal of the plane: keep surface
        # vertices that are only close to it (a crotch or a neck gap) clear of that, so they are not fused
        full = float(np.linalg.norm([2 * max(abs(v.co[0]) for v in rb.verts)] + [max(v.co[i] for v in rb.verts) - min(v.co[i] for v in rb.verts) for i in (1, 2)]))
        keep_clear = 3.2e-4 * full
        for v in rb.verts:
            if abs(v.co[0]) < tol:
                v.co[0] = 0.0
            elif abs(v.co[0]) < keep_clear:
                v.co[0] = keep_clear if v.co[0] > 0 else -keep_clear
        rb.verts.ensure_lookup_table()
        bmesh.ops.delete(rb, geom=[v for v in rb.verts if not v.link_faces], context="VERTS")
        bmesh.ops.mirror(rb, geom=rb.verts[:] + rb.edges[:] + rb.faces[:], axis="X", merge_dist=1e-6)
        bmesh.ops.remove_doubles(rb, verts=rb.verts[:], dist=max(1e-7, tol * 0.05))
        for _ in range(3):              # pinched seam spots (an edge shared by 3+ faces): drop those faces, refill below
            bad = {f for e in rb.edges if len(e.link_faces) > 2 for f in e.link_faces}
            if not bad:
                break
            bmesh.ops.delete(rb, geom=list(bad), context="FACES")
            bmesh.ops.delete(rb, geom=[v for v in rb.verts if not v.link_faces], context="VERTS")
        be = [e for e in rb.edges if len(e.link_faces) == 1]
        if be:                          # small holes where QuadWild failed to quantise a patch
            new = bmesh.ops.holes_fill(rb, edges=be, sides=200)["faces"]
            tris = [f for f in new if len(f.verts) == 3]
            if tris:
                bmesh.ops.join_triangles(rb, faces=tris, angle_face_threshold=1.2, angle_shape_threshold=1.2)
        bmesh.ops.recalc_face_normals(rb, faces=rb.faces[:])
        loose = sum(1 for e in rb.edges if not e.link_faces)
        nonman = sum(1 for e in rb.edges if len(e.link_faces) > 2)
        bnd = sum(1 for e in rb.edges if len(e.link_faces) == 1)
        info.update(loose=loose, nonmanifold=nonman, boundary=bnd, half=True)
        if loose or nonman or bnd:
            xs = sorted(abs(v.co[0]) for e in rb.edges if len(e.link_faces) != 2 for v in e.verts)
            msg = "mirrored result is not closed (%d open, %d non-manifold edges; open-edge |x| %s, tol %.2g, %d cap faces dropped)" % (
                bnd, nonman, ["%.2g" % x for x in xs[:3] + xs[-3:]], tol, len(F) - len(keep))
            rb.free()
            raise RuntimeError(msg)
        me2 = bpy.data.meshes.new(work.data.name + "_qw")
        rb.to_mesh(me2)
        rb.free()
        old = work.data
        work.data = me2
        if old.users == 0:
            bpy.data.meshes.remove(old)
        return True, info
    except Exception as e:
        log("quadwild (half) failed: %s" % e)
        return False, {"error": str(e)}
    finally:
        if os.environ.get("QW_KEEP"):
            log("quadwild: kept " + d)
        else:
            shutil.rmtree(d, ignore_errors=True)


def _mend(bm):
    """Repair the small defects QuadWild can leave. Returns (loose, non-manifold, open edges, how many were mended)."""
    def counts():
        return (sum(1 for e in bm.edges if not e.link_faces), sum(1 for e in bm.edges if len(e.link_faces) > 2),
                sum(1 for e in bm.edges if len(e.link_faces) == 1))
    first = counts()
    if not any(first):
        return first + (0,)
    def fill():
        be = [e for e in bm.edges if len(e.link_faces) == 1]
        if be:
            new = bmesh.ops.holes_fill(bm, edges=be, sides=200)["faces"]
            big = [f for f in new if len(f.verts) > 4]
            if big:
                new = [f for f in new if len(f.verts) <= 4] + bmesh.ops.triangulate(bm, faces=big)["faces"]
            tris = [f for f in new if f.is_valid and len(f.verts) == 3]
            if tris:
                bmesh.ops.join_triangles(bm, faces=tris, angle_face_threshold=1.2, angle_shape_threshold=1.2)
    if not first[0] and not first[1]:     # plain pin-holes: fill them and cut nothing away
        fill()
        if not any(counts()):
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            return counts() + (sum(first),)
    for _ in range(4):
        le = [e for e in bm.edges if not e.link_faces]
        if le:
            bmesh.ops.delete(bm, geom=le, context="EDGES")
        bad = {f for e in bm.edges if len(e.link_faces) > 2 for f in e.link_faces}
        # a vertex where the border passes twice (two holes touching at a point) cannot be filled: open it up
        for v in bm.verts:
            if sum(1 for e in v.link_edges if len(e.link_faces) == 1) > 2:
                bad.update(v.link_faces)
        if bad:
            bmesh.ops.delete(bm, geom=list(bad), context="FACES")
        lv = [v for v in bm.verts if not v.link_faces]
        if lv:
            bmesh.ops.delete(bm, geom=lv, context="VERTS")
        fill()
        if not any(counts()):
            break
    if counts()[1]:                       # a fin that would not mend: cut it out and leave the hole to the quality pass
        bad = {f for e in bm.edges if len(e.link_faces) > 2 for f in e.link_faces}
        bmesh.ops.delete(bm, geom=list(bad), context="FACES")
    le = [e for e in bm.edges if not e.link_faces]
    if le:
        bmesh.ops.delete(bm, geom=le, context="EDGES")
    lv = [v for v in bm.verts if not v.link_edges]
    if lv:
        bmesh.ops.delete(bm, geom=lv, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return counts() + (sum(first),)


GIVEN_UP = {}        # surfaces QuadWild failed on after real effort, this run: {signature: why}. Cleared per retopo.


def _signature(ob):
    me = ob.data
    try:
        bb = tuple(round(c, 4) for v in ob.bound_box for c in v)
    except Exception:
        bb = ()
    return (len(me.vertices), len(me.polygons), bb)


def quadrangulate(work, target, field_fn=None, seed=7, log=config.log, loops=()):
    """Replace the mesh of ``work`` (a clean, manifold, world-space object) by QuadWild's quads.
    Returns (ok, info). The object is left untouched on failure."""
    sig = _signature(work)
    if sig in GIVEN_UP:
        # the slow part (field and patches) does not depend on the face count asked for: a surface it could not
        # draw a moment ago it cannot draw now, and trying again cost ten minutes a time on a tangled hair mesh
        log("quadwild: not tried again on this surface (%s)" % GIVEN_UP[sig])
        return False, {"error": GIVEN_UP[sig]}
    t0 = time.time()
    d = tempfile.mkdtemp(prefix="rb_qw_")
    try:
        _export_obj(work, os.path.join(d, "in.obj"))
        if loops:
            out, info = quadwild.run(os.path.join(d, "in.obj"), d, target=target, refine=make_refine(list(loops), field_fn=field_fn, log=log), seed=seed, log=log)
        else:
            out, info = quadwild.run(os.path.join(d, "in.obj"), d, target=target, field=field_fn, seed=seed, log=log)
        keep = work.data
        keep.use_fake_user = True              # survives the swap so a rejected result can be undone
        _import_obj(out, work)
        bm = bmesh.new()
        bm.from_mesh(work.data)
        # QuadWild sometimes leaves a few small defects where a patch failed to quantise (a pin-hole, a fin of
        # faces sharing one edge, a pinched vertex): mend them rather than throw a whole good quad mesh away
        loose, nonman, bnd, mended = _mend(bm)
        if mended:
            bm.to_mesh(work.data)
            work.data.update()
            log("quadwild: mended %d small defects in the quad mesh (%d open edges left)" % (mended, bnd))
        n_edges = max(len(bm.edges), 1)
        bm.free()
        if not loose and not nonman and bnd <= max(40, 0.004 * n_edges):
            bnd = 0                            # a last pin-hole or two is closed by the quality pass downstream
        info.update(loose=loose, nonmanifold=nonman, boundary=bnd)
        if loose or nonman or bnd:
            work.data, bad = keep, work.data
            bpy.data.meshes.remove(bad)
            keep.use_fake_user = False
            raise RuntimeError("QuadWild output is not a clean surface (%d loose, %d non-manifold, %d open edges)" % (loose, nonman, bnd))
        keep.use_fake_user = False
        if keep.users == 0:
            bpy.data.meshes.remove(keep)
        return True, info
    except Exception as e:
        log("quadwild failed: %s" % e)
        if time.time() - t0 > 45 and not loops and "not a clean surface" not in str(e):
            GIVEN_UP[sig] = str(e)[:80]
        return False, {"error": str(e)}
    finally:
        if os.environ.get("QW_KEEP"):
            log("quadwild: kept " + d)
        else:
            shutil.rmtree(d, ignore_errors=True)
