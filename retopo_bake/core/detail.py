"""Detail-aware retopology: spend quads where the character has small, important features.

Quadriflow has one global edge length. To give hands, feet and the face more density without a
sizing field, we magnify those regions with a monotone radial warp, run the normal remesh on the
warped copy, then invert the warp exactly (bisection) so the result lands back on the real shape.
Fingers that are narrower than the global edge length are no longer narrower after magnification,
so they stay separate instead of merging into a paddle.

Regions come from the armature (hand/finger, foot/toe, head bones); no rig -> no regions yet.
"""
import re
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config, rig

HEAD_STANDIN = 1.0   # density of a head that is only a stand-in: the same as the body, no pocket of its own (see regions_for)
M_MAX = 3.1          # Gaussian r*f(r) is monotone only up to m ~ 3.2
CUT = 3.0            # falloff radius in units of R


def _prof(r, R, m):
    e = np.exp(-CUT * CUT)
    g = (np.exp(-(r / R) ** 2) - e) / (1.0 - e)
    return 1.0 + (m - 1.0) * np.clip(g, 0.0, None)


def _warp_one(P, c, R, m):
    d = P - c
    r = np.linalg.norm(d, axis=1)
    f = np.where(r < CUT * R, _prof(r, R, m), 1.0)
    return c + d * f[:, None]


def _unwarp_one(P, c, R, m):
    d = P - c
    rp = np.linalg.norm(d, axis=1)
    lo = np.zeros_like(rp)
    hi = rp.copy()
    for _ in range(60):
        mid = (lo + hi) / 2
        v = mid * np.where(mid < CUT * R, _prof(mid, R, m), 1.0)
        lo = np.where(v < rp, mid, lo)
        hi = np.where(v >= rp, mid, hi)
    r = (lo + hi) / 2
    return np.where((rp > 1e-12)[:, None], c + d * (r / np.maximum(rp, 1e-12))[:, None], P)


class Warp:
    """Sequence of radial magnifications. Later centres are expressed in already-warped space so
    overlapping regions compose and invert correctly."""
    def __init__(self, regions):
        self.regions = [dict(rg, m=min(rg["m"], M_MAX)) for rg in regions]
        self._wc = []
        for i, rg in enumerate(self.regions):
            c = np.array([rg["c"]], float)
            for j in range(i):
                rj = self.regions[j]
                c = _warp_one(c, self._wc[j], rj["R"], rj["m"])
            self._wc.append(c[0])

    def apply(self, P):
        P = np.array(P, float)
        for rg, c in zip(self.regions, self._wc):
            P = _warp_one(P, c, rg["R"], rg["m"])
        return P

    def invert(self, P):
        P = np.array(P, float)
        for rg, c in reversed(list(zip(self.regions, self._wc))):
            P = _unwarp_one(P, c, rg["R"], rg["m"])
        return P


# ---------------------------------------------------------------- regions from the rig
def _descendants(bone):
    out = []
    for c in bone.children:
        out.append(c)
        out += _descendants(c)
    return out


def _leaf_tails(bone, mw):
    leaves = [b for b in [bone] + _descendants(bone) if not b.children]
    return [np.array(mw @ b.tail_local) for b in leaves]


_HAND = re.compile(r"(^|[._\-])hand([._\-]|$)|hand", re.I)
_FOOT = re.compile(r"foot|ankle", re.I)
_HEAD = re.compile(r"^head$|[._\-]head([._\-]|$)|^head[._\-]", re.I)


def regions_from_rig(arm, hand_mag=3.0, foot_mag=1.0, head_mag=2.2):
    """Magnification regions (centre, radius, mag, label, bone names) from an armature."""
    mw = arm.matrix_world
    bones = [b for b in arm.data.bones if b.use_deform or True]
    out = []

    def add(label, root, mag, grow, cfrac):
        tails = _leaf_tails(root, mw)
        h = np.array(mw @ root.head_local)
        if not tails:
            return
        R = max(np.linalg.norm(t - h) for t in tails) * grow
        c = h + cfrac * (np.mean(tails, 0) - h)
        names = [root.name] + [b.name for b in _descendants(root)]
        out.append(dict(c=c, R=float(R), m=float(mag), label=label, bones=names))

    seen = set()
    for b in bones:
        n = b.name
        low = n.lower()
        if "twist" in low or "ik" in low.split("_")[0:1]:
            continue
        if re.search(r"hand", low) and "handle" not in low and b.children and not any(
                re.search(r"hand", p.name.lower()) for p in ([b.parent] if b.parent else [])):
            if n in seen:
                continue
            seen.add(n)
            add("hand " + n, b, hand_mag, 1.2, 0.45)
        elif re.search(r"(foot)", low) and b.children and not any(
                re.search(r"foot", p.name.lower()) for p in ([b.parent] if b.parent else [])):
            if n in seen:
                continue
            seen.add(n)
            add("foot " + n, b, foot_mag, 1.25, 0.55)
    # head: head bone only (hair/accessory children are excluded on purpose)
    for b in bones:
        if b.name.lower() in ("head", "head_m", "head.x") or re.fullmatch(r"head[._]?\w?", b.name.lower() or ""):
            h = np.array(mw @ b.head_local)
            t = np.array(mw @ b.tail_local)
            L = np.linalg.norm(t - h)
            if L > 1e-6:
                out.append(dict(c=(h + t) / 2, R=float(L * 0.8), m=float(head_mag), label="head " + b.name,
                                bones=[b.name]))
            break
    else:                                                    # e.g. CC_Base_Head, mixamorig:Head
        for b in bones:
            low = b.name.lower().split(":")[-1]
            if _HEAD.search(low) and "twist" not in low and "top" not in low and "end" not in low:
                h = np.array(mw @ b.head_local)
                t = np.array(mw @ b.tail_local)
                L = np.linalg.norm(t - h)
                if L > 1e-6:
                    out.append(dict(c=(h + t) / 2, R=float(L * 0.8), m=float(head_mag), label="head " + b.name,
                                    bones=[b.name]))
                break
    return out


def _fit_head(src, rg):
    """Refit the head region to the vertices skinned to the head bone (the bone alone is short)."""
    import numpy as np
    vg = src.vertex_groups.get(rg["bones"][0])
    if vg is None:
        return rg
    mw = src.matrix_world
    pts = [mw @ v.co for v in src.data.vertices
           if any(g.group == vg.index and g.weight > 0.5 for g in v.groups)]
    if len(pts) < 20:
        return rg
    P = np.array([tuple(p) for p in pts])
    c = (P.min(0) + P.max(0)) / 2
    c[2] = P.min(0)[2] + 0.45 * (P.max(0)[2] - P.min(0)[2])      # centre on the face, below the crown
    R = float(np.max(np.linalg.norm(P - c, axis=1)) * 1.3)
    return dict(rg, c=c, R=R)


def _fit_skin(src, rg, log=config.log):
    """Check a hand/foot region against the skin its bones carry. Imported rigs (glTF, 0.01-scale FBX) can have
    bone tails metres long, which would make the region swallow the whole model; then the skin decides."""
    idx = {src.vertex_groups[n].index for n in rg["bones"] if n in src.vertex_groups}
    if not idx:
        return rg
    mw = src.matrix_world
    P = np.array([tuple(mw @ v.co) for v in src.data.vertices if any(g.group in idx and g.weight > 0.3 for g in v.groups)])
    if len(P) < 20:
        return rg
    c = P.mean(0)
    R = float(np.percentile(np.linalg.norm(P - c, axis=1), 98)) * 1.2
    if rg["R"] > 1.6 * R or rg["R"] < R / 1.6 or np.linalg.norm(np.asarray(rg["c"]) - c) > R:
        log("detail: region %s refitted to its skin (rig gave R=%.3f, skin R=%.3f)" % (rg["label"], rg["R"], R))
        return dict(rg, c=c, R=R)
    return rg


def regions_from_shape(src, s=None, log=config.log):
    """Hands and head of a standing figure that has NO rig, found from its shape alone, so an unrigged character
    gets the same extra quads there as a rigged one. Hands: the far end of whatever sticks out furthest to each
    side (works in a T-pose and an A-pose). Head: the top of the figure around its centre line. Each is checked
    for a believable size and simply left out if it fails - a wrong region is worse than none."""
    V, _F = world_arrays(src)
    V = np.asarray(V, float)
    if len(V) < 200:
        return []
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    H = z1 - z0
    if H <= 0:
        return []
    xc = float(np.median(V[:, 0]))
    swap = bool(getattr(s, "head_replace", False))
    hand_m = float(getattr(s, "detail_hand", 3.0))
    head_m = HEAD_STANDIN if swap else float(getattr(s, "detail_head", 2.2))
    out = []
    for sgn, name in ((1.0, "left"), (-1.0, "right")):
        xs = sgn * (V[:, 0] - xc)
        reach = float(xs.max())
        if reach < 0.2 * H:                                    # arms flat against the body: no telling hand from hip
            continue
        P = V[xs > reach - 0.11 * H]
        if len(P) < 20:
            continue
        size = float(np.linalg.norm(P.max(0) - P.min(0)))
        if size > 0.26 * H or P[:, 2].mean() < z0 + 0.3 * H:   # too big to be a hand, or down by the feet
            continue
        c = P.mean(0)
        Rr = float(np.percentile(np.linalg.norm(P - c, axis=1), 98)) * 1.2
        out.append(dict(c=c, R=Rr, m=hand_m, label="hand %s (from shape)" % name, bones=[]))
    P = V[(V[:, 2] > z1 - 0.13 * H) & (np.abs(V[:, 0] - xc) < 0.1 * H)]
    if len(P) >= 30:
        lo, hi = P.min(0), P.max(0)
        c = (lo + hi) / 2
        c[2] = lo[2] + 0.45 * (hi[2] - lo[2])
        Rr = min(float(np.max(np.linalg.norm(P - c, axis=1)) * 1.3), 0.13 * H)
        if 0.04 * H < Rr:
            out.append(dict(c=c, R=Rr, m=head_m, label="head (from shape)", bones=[]))
    out = [r for r in out if abs(r["m"] - 1.0) > 0.05 or (swap and r["label"].startswith("head"))]
    if not swap:
        try:
            out += thin_parts(src, [r for r in out if r["label"].startswith("head")], log=log)
        except Exception as e:
            log("detail: thin-part search skipped (%s)" % e)
    for r in out:
        log("detail: region %s centre %s R=%.3f x%.1f" % (r["label"], np.round(r["c"], 3), r["R"], r["m"]))
    return out


def regions_for(src, s=None, log=config.log):
    arm = rig.find_armature(src)
    if not arm:
        return regions_from_shape(src, s, log) if getattr(s, "intent_humanoid", False) else []
    kw = {}
    swap = bool(getattr(s, "head_replace", False))
    if s is not None:
        # a head that will be swapped for another one (a MetaHuman, say) is only a stand-in: it gets FEWER quads
        # than the body, not more, and what it would have had goes to the rest of the character
        kw = dict(hand_mag=s.detail_hand, foot_mag=s.detail_foot, head_mag=HEAD_STANDIN if swap else s.detail_head)
    rs = [_fit_head(src, r) if r["label"].startswith("head") else _fit_skin(src, r, log)
          for r in regions_from_rig(arm, **kw)
          if abs(r["m"] - 1.0) > 0.05 or (swap and r["label"].startswith("head"))]   # a stand-in head still marks its place
    if swap:
        log("detail: the head will be replaced - kept simple, no extra quads for the face or ears")
    else:
        try:
            rs += thin_parts(src, [r for r in rs if r["label"].startswith("head")], log=log)
        except Exception as e:
            log("detail: thin-part search skipped (%s)" % e)
    for r in rs:
        log("detail: region %s centre %s R=%.3f x%.1f" % (r["label"], np.round(r["c"], 3), r["R"], r["m"]))
    return rs


def thin_parts(src, heads, mag=2.0, log=config.log, max_parts=4):
    """Ears (and horns, fins, anything else thin that sticks out of the head): each gets a small region of extra
    density of its own. A head's share of quads is enough for a face but leaves an ear as a dozen faces, which
    cannot hold its shape - it comes out as a melted bump. Found by measuring how thick the model is at each
    vertex of the head and grouping the thin ones."""
    if not heads:
        return []
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V, F = world_arrays(src)
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    limit = 0.006 * diag                                       # "thin": under about 8 mm on a 1.4 m figure
    out = []
    for h in heads:
        c0, R0 = np.asarray(h["c"], float), float(h["R"])
        near = np.nonzero(np.linalg.norm(V - c0, axis=1) < 1.25 * R0)[0]
        if len(near) < 30:
            continue
        sel = np.zeros(len(V), bool)
        sel[near] = True
        Fh = F[sel[F].all(1)]
        if not len(Fh):
            continue
        n = np.zeros_like(V)
        fn = np.cross(V[Fh[:, 1]] - V[Fh[:, 0]], V[Fh[:, 2]] - V[Fh[:, 0]])
        for k in range(3):
            np.add.at(n, Fh[:, k], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        tree = BVHTree.FromPolygons([tuple(p) for p in V.tolist()], [tuple(int(i) for i in f) for f in Fh.tolist()])
        thin = np.zeros(len(V), bool)
        for i in near:
            p, d = Vector(V[i].tolist()), Vector((-n[i]).tolist())
            hit = tree.ray_cast(p + d * (1e-4 * diag), d, limit)
            if hit[0] is not None:
                thin[i] = True
        # group thin vertices that are joined by edges
        parent = {int(i): int(i) for i in np.nonzero(thin)[0]}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for f in Fh:
            t = [int(i) for i in f if thin[i]]
            for a, b2 in zip(t, t[1:]):
                parent[find(a)] = find(b2)
        groups = {}
        for i in parent:
            groups.setdefault(find(i), []).append(i)
        parts = []
        for g in groups.values():
            if len(g) < 12:
                continue
            P = V[g]
            c = P.mean(0)
            R = float(np.percentile(np.linalg.norm(P - c, axis=1), 90)) * 1.5
            if c[2] < c0[2] - 0.3 * R0:                       # below the jaw: a collar or scarf, not part of the head
                continue
            if 0.004 * diag < R < 0.6 * R0 and np.linalg.norm(c - c0) > 0.35 * R0:   # sticks out; is not the whole head
                parts.append((len(g), c, R))
        parts.sort(key=lambda t: -t[0])
        chosen = []
        for _n, c, R in parts:                                  # one region per part: drop pieces inside a bigger one
            if any(np.linalg.norm(c - c2) < R2 for _m, c2, R2 in chosen):
                continue
            chosen.append((_n, c, R))
        for k, (_n, c, R) in enumerate(chosen[:max_parts]):
            out.append(dict(c=c, R=R, m=float(mag), label="thin part %d" % (len(out) + 1), bones=list(h.get("bones", []))))
    return out


# ---------------------------------------------------------------- warped copy + un-warp
def world_arrays(src):
    """World-space vertices and TRIANGLES of ``src`` with its modifiers applied."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = src.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        mw = ev.matrix_world
        V = np.array([tuple(mw @ v.co) for v in me.vertices], float)
        # always triangles: everything downstream treats F as an (n, 3) array, and a source made of quads or
        # n-gons (most FBX files) otherwise stops it dead. Vertex numbering is unchanged.
        me.calc_loop_triangles()
        F = [tuple(t.vertices) for t in me.loop_triangles]
    finally:
        ev.to_mesh_clear()
    return V, F


def make_warped_copy(src, warp):
    V, F = world_arrays(src)
    W = warp.apply(V)
    me = bpy.data.meshes.new(config.TMP_PREFIX + "warped")
    me.from_pydata([tuple(p) for p in W], [], F)
    me.update()
    ob = bpy.data.objects.new(config.TMP_PREFIX + "warped", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def unwarp_object(low, warp):
    me = low.data
    mw = low.matrix_world
    P = np.array([tuple(mw @ v.co) for v in me.vertices], float)
    U = warp.invert(P)
    inv = mw.inverted()
    for v, p in zip(me.vertices, U):
        v.co = inv @ Vector(p.tolist())
    me.update()


# ---------------------------------------------------------------- verification report
_DIRS = [Vector(v).normalized() for v in [(1, .1, .2), (-.3, 1, .1), (.2, -.2, 1), (-1, -.4, -.3), (.1, -1, .5)]]


def _inside(tree, p, dirs=_DIRS):
    votes = 0
    for d in dirs:
        o = Vector(p)
        n = 0
        for _ in range(50):
            h = tree.ray_cast(o, d)
            if h[0] is None:
                break
            n += 1
            o = h[0] + d * 1e-6
        votes += n % 2
    return votes * 2 > len(dirs)


def verify(src, low, regions, log=config.log):
    """Per-region check on the final low-poly against the source: surface deviation and, for hands
    and feet, how many narrow gaps (between fingers/toes) stay open. Returns a list of dicts."""
    V, F = world_arrays(src)
    mw = low.matrix_world
    LV = [tuple(mw @ v.co) for v in low.data.vertices]
    LF = [tuple(p.vertices) for p in low.data.polygons]
    ltree = BVHTree.FromPolygons(LV, LF)
    stree = BVHTree.FromPolygons([tuple(v) for v in V.tolist()], [tuple(int(a) for a in f) for f in F])
    fn = np.zeros_like(V)
    for f in F:
        n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        for k in f:
            fn[k] += n
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    out = []
    for rg in regions:
        sel = np.nonzero(np.linalg.norm(V - rg["c"], axis=1) < rg["R"])[0]
        if len(sel) == 0:
            continue
        sub = sel[::max(1, len(sel) // 600)]
        d = np.array([ltree.find_nearest(Vector(V[i].tolist()))[3] for i in sub])
        info = dict(label=rg["label"], dev_mean=float(d.mean()), dev_p90=float(np.percentile(d, 90)),
                    dev_max=float(d.max()), radius=rg["R"], gaps=0, bridged=0)
        if rg["label"].startswith(("hand", "foot")):
            maxg = 0.07 * rg["R"]
            ming = 0.007 * rg["R"]
            for i in sel[::2]:
                h = stree.ray_cast(Vector((V[i] + fn[i] * 1e-5).tolist()), Vector(fn[i].tolist()), maxg)
                if h[0] is None or h[3] < ming:
                    continue
                a = V[i]
                b = V[i] + fn[i] * h[3]
                info["gaps"] += 1
                bad = sum(1 for s_ in (.25, .5, .75) if _inside(ltree, tuple(a + (b - a) * s_)))
                if bad >= 2:
                    info["bridged"] += 1
        out.append(info)
        log("detail: %s dev mean %.2f p90 %.2f mm; gaps %d, bridged %d" % (
            info["label"], 1000 * info["dev_mean"], 1000 * info["dev_p90"], info["gaps"], info["bridged"]))
    return out


def shift_object(low, axis, delta):
    for v in low.data.vertices:
        v.co[axis] += delta
    low.data.update()


def snap_plane(low, axis, rel=2e-4):
    """Put centre-line vertices exactly on the mirror plane and weld the pairs that Quadriflow
    left a hair apart on either side of it, so the seam is one closed edge loop."""
    import bmesh
    me = low.data
    xs = [v.co for v in me.vertices]
    if not xs:
        return 0
    lo = [min(c[i] for c in xs) for i in range(3)]
    hi = [max(c[i] for c in xs) for i in range(3)]
    diag = sum((h - l) ** 2 for h, l in zip(hi, lo)) ** 0.5
    tol = rel * diag
    for v in me.vertices:
        if abs(v.co[axis]) < tol:
            v.co[axis] = 0.0
    bm = bmesh.new()
    bm.from_mesh(me)
    on = [v for v in bm.verts if v.co[axis] == 0.0]
    bmesh.ops.remove_doubles(bm, verts=on, dist=tol)
    bm.to_mesh(me)
    bm.free()
    me.update()


def open_edges(low):
    """Boundary edges after welding coincident vertices (0 = closed, seamless surface)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    n = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    return n


def force_symmetry(tmp, Q, axis=0, rel=1e-5):
    """Make a warped copy exactly mirror-symmetric again. Radial warps do not commute, so a blob and its mirror
    image warp a symmetric mesh into a slightly lopsided one; Quadriflow's symmetry needs an exact mirror. ``Q`` are
    the (symmetric) vertex positions before warping: every vertex on the negative side takes the mirrored position
    of its partner on the positive side, and centre-plane vertices are kept on the plane."""
    from mathutils.kdtree import KDTree
    me = tmp.data
    P = np.array([tuple(v.co) for v in me.vertices])
    diag = float(np.linalg.norm(Q.max(0) - Q.min(0)))
    tol = rel * diag
    kd = KDTree(len(Q))
    for i, q in enumerate(Q):
        kd.insert(tuple(q), i)
    kd.balance()
    lost = 0
    for i, q in enumerate(Q):
        if abs(q[axis]) <= tol:
            P[i, axis] = 0.0
        elif q[axis] < 0:
            m = np.array(q)
            m[axis] = -m[axis]
            _, j, d = kd.find(tuple(m))
            if d <= 50 * tol:
                p = P[j].copy()
                p[axis] = -p[axis]
                P[i] = p
            else:
                lost += 1
    for v, p in zip(me.vertices, P):
        v.co = p.tolist()
    me.update()
    return lost
