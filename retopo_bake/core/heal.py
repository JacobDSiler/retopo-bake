"""Heal: close the narrow slits, thin double walls and tiny holes that make Quadriflow punch holes.

The source is never changed. Healing builds a *proxy* mesh that is used only as the retopo input:
a voxel remesh (which fuses anything thinner than the voxel) is kept inside the areas marked in the
``RB_Heal`` vertex group, and everywhere else the proxy is snapped back onto the real surface. The
bake still reads the untouched source, so its textures come through unchanged.
"""
import re
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import config, detail, rig

GROUP = "RB_Heal"
_KEEP = re.compile(r"hand|finger|thumb|index|middle|ring|pinky|toe|ball|head|jaw|eye|neck", re.I)


def _vertex_normals(V, F):
    n = np.zeros_like(V)
    for f in F:
        c = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        for k in f:
            n[k] += c
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# Where the fine parts are on a model that has NO rig to say so: spheres (centre, radius, kind) in world space, kind
# "thin" for hands and feet (fingers, toes) and "keep" for a head. Set by the pipeline from the regions it found
# from the shape; ignored whenever the model has a rig.
ZONES = []


def _zone_mask(src, kinds):
    me = src.data
    mask = np.zeros(len(me.vertices), bool)
    zs = [(np.asarray(c, float), float(r)) for c, r, k in ZONES if k in kinds]
    if not zs:
        return mask
    mw = src.matrix_world
    P = np.array([tuple(mw @ v.co) for v in me.vertices])
    for c, r in zs:
        mask |= np.linalg.norm(P - c, axis=1) < r
    return mask


def _protected(src):
    """Per-vertex mask of areas that must never be healed (fingers, toes, head): their gaps are real."""
    ob_arm = rig.find_armature(src)
    me = src.data
    mask = np.zeros(len(me.vertices), bool)
    if not ob_arm:
        return _zone_mask(src, ("thin", "keep"))
    keep = {vg.index for vg in src.vertex_groups if _KEEP.search(vg.name)}
    for v in me.vertices:
        if sum(g.weight for g in v.groups if g.group in keep) > 0.3:
            mask[v.index] = True
    return mask


_THIN = __import__("re").compile(r"thumb|index|middle|ring|pinky|little|finger|toe", __import__("re").I)


def _protected_thin(src):
    """Per-vertex mask of the thin parts of a rigged character (fingers, toes)."""
    mask = np.zeros(len(src.data.vertices), bool)
    if not rig.find_armature(src):
        return _zone_mask(src, ("thin",))
    keep = {vg.index for vg in src.vertex_groups if _THIN.search(vg.name)}
    for v in src.data.vertices:
        if sum(g.weight for g in v.groups if g.group in keep) > 0.5:
            mask[v.index] = True
    return mask


def _reachable(adj, start_verts, targets, limit):
    """Bounded Dijkstra over the surface graph: is any vertex of ``targets`` within ``limit`` along the surface?"""
    import heapq
    dist = {int(s): 0.0 for s in start_verts}
    heap = [(0.0, int(s)) for s in start_verts]
    tg = set(int(t) for t in targets)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, 1e18):
            continue
        if u in tg:
            return True
        for v, w in adj[u]:
            nd = d + w
            if nd <= limit and nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return False


_REL = {}


def _limb_ids(src, n):
    """Per vertex, the index (into the armature's bone list) of the bone that moves it most, twist helpers counted
    as the limb bone they hang off. None when the mesh is not skinned."""
    from . import rig
    arm = rig.find_armature(src)
    if arm is None or not src.vertex_groups or len(src.data.vertices) != n:
        return None
    bones = list(arm.data.bones)
    idx = {b.name: i for i, b in enumerate(bones)}

    def main(b):
        while b.parent is not None and "twist" in b.name.lower():
            b = b.parent
        return idx[b.name]

    g2b = {vg.index: main(arm.data.bones[vg.name]) for vg in src.vertex_groups if vg.name in idx}
    out = np.full(n, -1, int)
    for v in src.data.vertices:
        best, bw = -1, 0.0
        for g in v.groups:
            if g.weight > bw and g.group in g2b:
                best, bw = g2b[g.group], g.weight
        out[v.index] = best
    par = [-1] * len(bones)
    for i, b in enumerate(bones):
        q = b.parent
        while q is not None and "twist" in q.name.lower():
            q = q.parent
        par[i] = idx[q.name] if q is not None else -1
    _REL[src.name] = par
    return out


def _related(src, a, b):
    """Same bone, or parent and child: skin that belongs together across a joint."""
    par = _REL.get(src.name)
    return a == b or par is None or par[a] == b or par[b] == a


def detect(src, gap_pct=0.4, protect=True, log=config.log, keep_apart=True):
    """Find vertices that sit on a narrow slit (two surfaces facing each other closer than ``gap_pct``
    % of the model size) or in a thin wall (the far side is that close behind). Returns (weights, info)
    with weights per source vertex (1 = heal), grown a little so the whole problem area is covered."""
    V, F = detail.world_arrays(src)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    G = diag * gap_pct / 100.0
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    N = _vertex_normals(V, F)
    slit = np.zeros(len(V), bool)
    wall = np.zeros(len(V), bool)
    hit_face = {}
    for i, (p, n) in enumerate(zip(V, N)):
        pv, nv = Vector(p.tolist()), Vector(n.tolist())
        h = tree.ray_cast(pv + nv * 1e-5, nv, G)
        if h[0] is not None and h[1].dot(nv) < -0.2 and h[3] > 1e-4:
            slit[i] = True
            hit_face[i] = h[2]
        h = tree.ray_cast(pv - nv * 1e-5, -nv, G)
        if h[0] is not None and h[1].dot(nv) < -0.2 and h[3] > 1e-4:
            wall[i] = True
    apart = np.zeros(len(V), bool)
    adj = None
    if keep_apart:
        # a slit whose two sides are far apart ALONG the surface is a gap between separate parts (the inner
        # thighs, an arm against the torso, a coat hanging over a leg), not a crack: it must stay open
        adj = [[] for _ in range(len(V))]
        seen = set()
        for f in F:
            for a, b in zip(f, list(f[1:]) + list(f[:1])):
                a, b = int(a), int(b)
                if (a, b) in seen or (b, a) in seen:
                    continue
                seen.add((a, b))
                w_ = float(np.linalg.norm(V[a] - V[b]))
                adj[a].append((b, w_))
                adj[b].append((a, w_))
        limit = 12.0 * G
        limb = _limb_ids(src, len(V))
        by_rig = 0
        for i, fi in (hit_face.items() if slit.any() else []):
            if limb is not None:
                # with a rig the answer is known: skin that follows different limbs (left leg / right leg, an arm /
                # the torso, two fingers) is two parts, however close to the fork the gap is
                fb = limb[list(F[fi])]
                fb = fb[fb >= 0]
                a, b = limb[i], (int(np.bincount(fb).argmax()) if len(fb) else -1)
                if a >= 0 and b >= 0 and not _related(src, a, b):
                    apart[i] = True
                    by_rig += 1
                    continue
            if not _reachable(adj, [i], F[fi], limit):
                apart[i] = True
        if by_rig:
            log("heal: %d slit vertices face skin of a different limb and stay open" % by_rig)
    hit = (slit & ~apart) | wall
    prot = _protected(src) if protect else np.zeros(len(V), bool)
    hit &= ~prot
    w = np.zeros(len(V))
    if hit.any():
        R = 3.0 * G
        if keep_apart:
            # grow the marked area ALONG the surface, so it cannot jump across a gap onto the other part
            import heapq
            dist = {int(i): 0.0 for i in np.nonzero(hit)[0]}
            heap = [(0.0, i) for i in dist]
            heapq.heapify(heap)
            while heap:
                d, u = heapq.heappop(heap)
                if d > dist.get(u, 1e18):
                    continue
                for v, w_ in adj[u]:
                    nd = d + w_
                    if nd <= R and nd < dist.get(v, 1e18):
                        dist[v] = nd
                        heapq.heappush(heap, (nd, v))
            for j in dist:
                w[j] = 1.0
        else:
            kd = KDTree(len(V))
            for i, p in enumerate(V):
                kd.insert(tuple(p), i)
            kd.balance()
            for i in np.nonzero(hit)[0]:
                for _, j, _d in kd.find_range(tuple(V[i]), R):
                    w[j] = 1.0
        w[prot] = 0.0
        w[apart] = 0.0
        limb = _limb_ids(src, len(V)) if keep_apart else None
        if limb is not None:
            # the healed proxy is built from voxels, which would bridge any gap narrower than a voxel inside the
            # marked area: so nothing is marked where skin of a different limb is that close across open space
            kd = KDTree(len(V))
            for i, p in enumerate(V):
                kd.insert(tuple(p), i)
            kd.balance()
            reach, cleared = 2.5 * G, 0
            for i in np.nonzero(w > 0.5)[0]:
                a = limb[i]
                if a < 0:
                    continue
                for _co, j, _d in kd.find_range(tuple(V[i]), reach):
                    b = limb[j]
                    if b >= 0 and not _related(src, a, b):
                        w[i] = 0.0
                        cleared += 1
                        break
            if cleared:
                log("heal: %d marked vertices unmarked because another limb's skin is within %.1f mm" % (cleared, reach * 1000))
    info = {"slit": int(slit.sum()), "wall": int(wall.sum()), "protected": int(prot.sum()),
            "marked": int((w > 0.5).sum()), "kept_apart": int(apart.sum()), "apart": apart, "gap_mm": G * 1000.0, "diag": diag}
    log("heal: %d slit + %d thin-wall vertices found, %d marked (%.1f mm reach; %d protected; %d left open as separate parts)" % (
        info["slit"], info["wall"], info["marked"], G * 1000.0, info["protected"], info["kept_apart"]))
    return w, info


def write_group(src, w):
    vg = src.vertex_groups.get(GROUP) or src.vertex_groups.new(name=GROUP)
    vg.remove(list(range(len(src.data.vertices))))
    for i in np.nonzero(w > 0)[0]:
        vg.add([int(i)], float(w[i]), "REPLACE")
    return vg


def read_group(src):
    vg = src.vertex_groups.get(GROUP)
    if vg is None:
        return None
    w = np.zeros(len(src.data.vertices))
    for v in src.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
    return w


def _part_limbs(src, V, F, voxel, log=config.log):
    """Vertex positions for the voxel pass, with different limbs eased apart. Voxels join anything closer than a
    voxel, and once the legs (or an arm and the torso) are joined in the proxy the inner surfaces are gone for
    good. So where a rig says two close surfaces belong to different limbs, each is drawn in along its normal
    until the gap is wider than a voxel. The proxy's vertices are put back on the real surface afterwards, so
    this only decides what is connected to what, not the shape."""
    limb = _limb_ids(src, len(V))
    rigfree = False
    if limb is None:
        zm = _zone_mask(src, ("thin",))
        if not zm.any() or len(zm) != len(V):
            return V
        # no rig: inside the hand and foot zones every vertex counts as the same part, and only the "facing each
        # other across air" test below decides what is held apart
        limb = np.where(zm, 0, -1)
        rigfree = True
    kd = KDTree(len(V))
    for i, p in enumerate(V):
        kd.insert(tuple(p), i)
    kd.balance()
    reach = 1.8 * voxel
    amt = np.zeros(len(V))
    # Between the fingers (and toes) the skin at the base belongs to the hand bone on both sides, so the rig alone
    # does not say "two parts" there, and the voxels web the knuckles together. In that zone, two surfaces that
    # FACE each other across a sliver of air are treated the same way as two limbs.
    zone = set()
    try:
        if rigfree:
            raise LookupError
        from . import rig
        arm = rig.find_armature(src)
        names = [b_.name for b_ in arm.data.bones]
        par = _REL.get(src.name) or []
        for k, nm in enumerate(names):
            if _THIN.search(nm):
                zone.add(k)
                if k < len(par) and par[k] >= 0:
                    zone.add(par[k])
    except Exception:
        zone = {0} if rigfree else set()
    N0 = _vertex_normals(V, np.asarray(F)) if zone else None
    for i in range(len(V)):
        a = limb[i]
        if a < 0:
            continue
        best = None
        in_zone = a in zone
        for _co, j, d in kd.find_range(tuple(V[i]), reach):
            b = limb[j]
            if b < 0 or j == i:
                continue
            if not rigfree and not _related(src, a, b):
                if best is None or d < best:
                    best = d
            elif in_zone and d > 1e-9 and float(N0[i] @ N0[j]) < -0.3 and float((V[j] - V[i]) @ N0[i]) > 0.3 * d:
                if best is None or d < best:                 # facing each other across air, not across the finger
                    best = d
        if best is not None:
            amt[i] = min(0.9 * voxel, (reach - best) / 2 + 0.15 * voxel)
    n = int((amt > 0).sum())
    if not n:
        return V
    nb = [[] for _ in range(len(V))]
    for f in F:
        for a, b in zip(f, list(f[1:]) + list(f[:1])):
            nb[int(a)].append(int(b))
            nb[int(b)].append(int(a))
    for _ in range(4):                                       # fade the inset out over a few edges: no step in the surface
        new = amt.copy()
        for i in range(len(V)):
            if nb[i]:
                new[i] = max(amt[i], 0.6 * float(np.mean(amt[nb[i]])))
        amt = new
    log("heal: %d vertices where %s come within %.1f mm are held apart while the proxy is built" % (
        n, "fingers or toes" if rigfree else "different limbs", reach * 1000))
    return V - _vertex_normals(V, F) * amt[:, None]


def thin_weights(V, F, coarse, tree=None):
    """Per vertex, 1 where the model is thin or intricate at the scale ``coarse`` (fingers, toes, ears, straps: less
    than about two ``coarse`` thick), 0 where it is broad, with a soft edge that reaches a little past the thin part."""
    V = np.asarray(V, float)
    if tree is None:
        tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    N = _vertex_normals(V, np.asarray(F))
    far = 3.6 * coarse
    t = np.full(len(V), far)
    for i in range(len(V)):
        p, n = Vector(V[i].tolist()), Vector(N[i].tolist())
        h = tree.ray_cast(p - n * (0.02 * coarse), -n, far)
        if h[0] is not None:
            t[i] = (h[0] - p).length
    keep = np.clip((3.4 * coarse - t) / (1.2 * coarse), 0.0, 1.0)
    nb = [[] for _ in range(len(V))]
    for f in F:
        k = len(f)
        for a in range(k):
            nb[int(f[a])].append(int(f[(a + 1) % k]))
            nb[int(f[(a + 1) % k])].append(int(f[a]))
    for _ in range(2):                                       # a lone thin reading is noise: take the neighbourhood's view
        keep = np.array([0.5 * keep[i] + 0.5 * float(np.mean(keep[nb[i]])) if nb[i] else keep[i] for i in range(len(V))])
    for _ in range(4):                                       # reach a few edges past the thin part (knuckles, ear roots)
        keep = np.array([max(keep[i], 0.8 * float(np.max(keep[nb[i]]))) if nb[i] else keep[i] for i in range(len(V))])
    return keep


def _calm(ob, coarse, fine, log=config.log):
    """The quad engines draw clean, even edge flow on a calm surface and a jumble on a busy one. A proxy fine
    enough to keep the fingers is far busier than the body needs (every wrinkle of the sculpt is in it), so thin
    it out again everywhere EXCEPT the thin, intricate parts: broad areas go back to about ``coarse`` spacing,
    fingers, toes and ears keep the fine one."""
    import bmesh
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    n0 = len(me.polygons)
    V = np.array([tuple(v.co) for v in me.vertices])
    F = [tuple(p.vertices) for p in me.polygons]
    keep = thin_weights(V, F, coarse)
    A = np.array([p.area for p in me.polygons])
    kf = np.array([float(np.mean(keep[list(f)])) for f in F])
    L = coarse * (1.0 - kf) + 1.15 * fine * kf                 # wanted edge length per face
    want = float(np.sum(A / (0.433 * L * L)))
    ratio = want / max(n0, 1)
    if ratio > 0.85:
        return keep
    vg = ob.vertex_groups.new(name="rb_calm")
    for i, k in enumerate(keep):
        vg.add([i], float(1.0 - k), "REPLACE")
    sm = ob.modifiers.new("rb_calm_s", "SMOOTH")               # take out what broad areas cannot hold at that spacing
    sm.factor = 0.5
    sm.iterations = int(min(30, max(2, round((coarse / max(fine, 1e-9)) ** 2))))
    sm.vertex_group = vg.name
    m = ob.modifiers.new("rb_calm", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = max(ratio, 0.02)
    m.vertex_group = vg.name
    m.vertex_group_factor = 2.0
    m.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.remove(m)
    ob.modifiers.remove(sm)
    ob.vertex_groups.clear()
    old = ob.data
    new.name = old.name
    ob.data = new
    bpy.data.meshes.remove(old)
    log("heal: surface calmed for cleaner edge flow (%d -> %d faces: about %.1f mm on broad areas, %.1f mm kept on "
        "%.0f%% that is thin or intricate)" % (n0, len(new.polygons), coarse * 1000, fine * 1000, 100 * float((kf > 0.5).mean())))
    return keep


def make_proxy(src, w, gap_pct=0.4, name=None, scope="MARKED", voxel_pct=0.0, log=config.log):
    """Healed copy of ``src`` for retopo (world space, identity transform). Inside the marked areas the
    voxel surface (which has the slits closed) is kept; elsewhere it is snapped back to the real surface."""
    from . import retopo
    if scope == "ALL":
        # whole mesh: voxel everywhere except fingers/toes/head of a rigged character, which keep the real surface
        w = np.where(_protected(src), 0.0, 1.0)
        try:                      # gaps between separate parts stay open even when the whole mesh is voxelised
            _w, _inf = detect(src, gap_pct, True, log, keep_apart=True)
            w = np.where(_inf["apart"], 0.0, w)
        except Exception as e:
            log("heal: separate-part check failed (%s)" % e)
    V, F = detail.world_arrays(src)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    voxel = diag * gap_pct / 100.0 * 1.25
    if voxel_pct > 0:
        voxel = diag * voxel_pct / 100.0
    coarse = voxel                                             # the spacing broad areas are happy with
    # keep the voxel surface to a size Quadriflow can take (about 1.2 million faces at most)
    area = sum(0.5 * np.linalg.norm(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])) for f in F[:: max(1, len(F) // 20000)]) \
        * max(1, len(F) // 20000)
    # Fingers and toes must come through the voxel surface whole: a voxel wider than about a third of the thinnest
    # of them eats them (and what is left is then dropped as crumbs). Measure them and stay under that.
    if voxel_pct <= 0:
        try:
            prot = np.nonzero(_protected_thin(src))[0]
            if len(prot) >= 30:
                tr0 = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
                N = _vertex_normals(V, np.asarray(F))
                th = []
                for i in prot[:: max(1, len(prot) // 600)]:
                    p, n = Vector(V[i].tolist()), Vector(N[i].tolist())
                    h = tr0.ray_cast(p - n * (1e-4 * diag), -n, 0.1 * diag)
                    if h[0] is not None:
                        th.append((h[0] - p).length)
                if len(th) >= 20:
                    thin = float(np.percentile(th, 15))
                    cap = max(thin / 3.5, diag * 0.0012)
                    if cap < voxel:
                        log("heal: voxels narrowed from %.1f to %.1f mm so fingers and toes (%.1f mm thick) survive" % (
                            voxel * 1000, cap * 1000, thin * 1000))
                        voxel = cap
        except Exception as e:
            log("heal: thin-part check skipped (%s)" % e)
    voxel = max(voxel, (area / 600000.0) ** 0.5)
    coarse = max(coarse, voxel)
    Vvox = _part_limbs(src, V, F, voxel, log)
    me = bpy.data.meshes.new(name or (config.TMP_PREFIX + "heal"))
    me.from_pydata([tuple(float(c) for c in v) for v in Vvox], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    retopo._voxel_remesh(ob, voxel)
    P = np.array([tuple(v.co) for v in ob.data.vertices])
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    kd = KDTree(len(V))
    for i, p in enumerate(V):
        kd.insert(tuple(p), i)
    kd.balance()
    snapped = 0
    for vtx, p in zip(ob.data.vertices, P):
        _, j, _d = kd.find(tuple(p))
        if w[j] < 0.5:
            loc, _n, _i, _dist = tree.find_nearest(Vector(p.tolist()))
            if loc is not None:
                vtx.co = loc
                snapped += 1
    ob.data.update()
    # The voxel surface bridges every gap narrower than a voxel. Outside the marked areas those bridges are
    # exactly what must NOT survive (the gap between the thighs, an arm against the torso): their vertices have
    # been snapped back onto the two real surfaces, so the faces that join them no longer lie on the source.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    thr = 0.22 * voxel
    cut = []
    for f in bm.faces:
        if all(w[kd.find(tuple(v.co))[1]] < 0.5 for v in f.verts):
            c = f.calc_center_median()
            loc, _n, _i, dist = tree.find_nearest(c)
            if loc is not None and dist > thr:
                cut.append(f)
    if cut:
        bmesh.ops.delete(bm, geom=cut, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        # leave a surface the retopo can take: drop the crumbs the cuts left behind, close the holes, and where a
        # hole's rim is too ragged to close, trim it back one ring of faces and close it again
        seen, small = set(), []
        for f in bm.faces:
            if f in seen:
                continue
            comp, st = [f], [f]
            seen.add(f)
            while st:
                c = st.pop()
                for e in c.edges:
                    for g in e.link_faces:
                        if g not in seen:
                            seen.add(g)
                            st.append(g)
                            comp.append(g)
            if len(comp) < 0.01 * len(bm.faces):
                small += comp
        if small:
            bmesh.ops.delete(bm, geom=small, context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        left = 0
        for rnd in range(4):
            rim = [e for e in bm.edges if len(e.link_faces) == 1]
            if not rim:
                break
            bmesh.ops.holes_fill(bm, edges=rim, sides=96)
            rim = [e for e in bm.edges if len(e.link_faces) == 1]
            left = len(rim)
            if not rim or rnd == 3:
                break
            ragged = list({f for e in rim for v in e.verts for f in v.link_faces})
            bmesh.ops.delete(bm, geom=ragged, context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        log("heal: proxy holes closed (%d crumb faces dropped, %d open edges left)" % (len(small), left))
        bm.to_mesh(ob.data)
        ob.data.update()
    bm.free()
    log("heal: removed %d bridging faces outside the marked areas" % len(cut))
    log("heal: proxy built (%.1f mm voxels, %d faces, %d vertices restored to the source surface)" % (
        voxel * 1000, len(ob.data.polygons), snapped))
    if voxel < 0.8 * coarse:
        try:
            _calm(ob, coarse, voxel, log)
        except Exception as e:
            log("heal: calming skipped (%s)" % e)
    return ob
