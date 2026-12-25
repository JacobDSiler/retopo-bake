"""Artist-style island splitting.

After the normal-cone segmentation some islands are still awkward: a torso with arms attached, a
tube that unrolls into a banana, a pocket that wastes atlas space. A texture artist fixes those by
adding a cut, and chooses it by three rules: (1) the cut should make the pieces simpler and flatter,
(2) it should be as short as possible, (3) it should sit where nobody looks (underside, inner side of
limbs, back, in a fold or along a crease).

This module does the same, with no change to the mesh topology (no booleans, no new vertices):

* every edge gets a *visibility* cost (how exposed it is to the outside, and how much it faces the
  front) and a *crease* discount (cutting along a fold is cheaper than across a smooth surface);
* for an island, candidate cuts are cheapest interior paths between boundary points, starting at the
  island's concave "pockets" (where the unwrapped outline caves in, i.e. where an artist would
  continue the cut);
* each candidate is judged by really unwrapping the two pieces: shape quality (convexity and
  rectangularity, which is what packs well) and stretch, against the cost of the seam;
* the best cut that clearly pays for itself is applied; repeat until nothing does.
"""
import heapq
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config, compat, uv_pack

TMP_NAME = config.TMP_PREFIX + "split"


# ---------------------------------------------------------------- edge costs

def _hemisphere_dirs(n):
    """~n roughly even directions on the unit +Z hemisphere (golden spiral)."""
    out = []
    for i in range(n):
        z = (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        a = i * 2.399963229728653
        out.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    return out


def edge_costs(bm, front=(0.0, -1.0, 0.0), rays=14):
    """Per-edge cost for a seam: length x (floor + visibility) x crease discount."""
    bm.normal_update()
    bm.edges.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm, epsilon=1e-6)
    diag = max((Vector(v.co) for v in bm.verts), key=lambda v: v.length).length if bm.verts else 1.0
    dirs = _hemisphere_dirs(rays)
    front = Vector(front).normalized()
    cost = np.zeros(len(bm.edges))
    vis = np.zeros(len(bm.edges))
    for e in bm.edges:
        faces = e.link_faces
        L = e.calc_length()
        if not faces:
            cost[e.index] = L
            continue
        n = sum((f.normal for f in faces), Vector()).normalized() if len(faces) > 1 else faces[0].normal.copy()
        if n.length < 1e-9:
            n = faces[0].normal.copy()
        mid = (e.verts[0].co + e.verts[1].co) * 0.5
        # tangent frame around n
        t = n.cross(Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))).normalized()
        b = n.cross(t)
        esc = 0
        for d in dirs:
            w = t * d.x + b * d.y + n * d.z
            hit = bvh.ray_cast(mid + n * (diag * 1e-4), w, diag * 4.0)
            if hit[0] is None:
                esc += 1
        exposure = esc / float(len(dirs))                 # 0 = enclosed (armpit, crotch), 1 = open
        facing = max(0.0, n.dot(front))                  # 1 = looking straight at the viewer
        upward = max(0.0, n.z)                           # seen from above (shoulders, arm tops)
        v = exposure * (0.30 + 0.45 * facing + 0.25 * upward)
        # crease: dihedral angle between the two faces (0 = flat)
        crease = 0.0
        if len(faces) == 2:
            crease = math.acos(max(-1.0, min(1.0, faces[0].normal.dot(faces[1].normal))))
        disc = 1.0 / (1.0 + 2.5 * crease / (math.pi * 0.5))
        vis[e.index] = v
        cost[e.index] = L * (0.12 + v) * disc
    return cost, vis


# ---------------------------------------------------------------- seam relocation

def _seam_chains(bm):
    """Seam edges grouped into chains running junction -> junction. Closed loops are skipped."""
    adj = {}
    for e in bm.edges:
        if e.seam:
            for v in e.verts:
                adj.setdefault(v.index, []).append(e)
    seen = set()
    chains = []
    for vi, es in adj.items():
        if len(es) == 2:
            continue
        for e in es:
            if e.index in seen:
                continue
            edges = [e]
            seen.add(e.index)
            w = e.other_vert(bm.verts[vi])
            last = e
            while len(adj[w.index]) == 2:
                nx = [x for x in adj[w.index] if x is not last][0]
                if nx.index in seen:
                    break
                edges.append(nx)
                seen.add(nx.index)
                w = nx.other_vert(w)
                last = nx
            chains.append((vi, w.index, edges))
    return chains


def _components(bm):
    seen = [False] * len(bm.faces)
    n = 0
    for f0 in bm.faces:
        if seen[f0.index]:
            continue
        n += 1
        seen[f0.index] = True
        st = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                if e.seam:
                    continue
                for g in e.link_faces:
                    if not seen[g.index]:
                        seen[g.index] = True
                        st.append(g)
    return n


def relocate_seams(bm, cost, corridor=0.10, turn=0.7, min_edges=4, log=config.log):
    """Re-route every seam chain between the same two junctions along a cheaper path.

    cost: per-edge seam cost (hidden / folded edges are cheap). The new path is straighter (a turning
    penalty removes the mesh staircase), stays within ``corridor`` x model diagonal of the old one,
    and may not touch any other seam, so the island layout (which regions touch which) is unchanged.
    """
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    diag = max((v.co - bm.verts[0].co).length for v in bm.verts) or 1.0
    D = corridor * diag
    avg_len = sum(e.calc_length() for e in bm.edges) / max(len(bm.edges), 1)
    base_components = _components(bm)
    chains = _seam_chains(bm)
    chains.sort(key=lambda c: -len(c[2]))
    moved = 0
    old_cost = new_cost = 0.0
    why = {"short": 0, "nopath": 0, "same": 0, "topology": 0}
    for a, b, edges in chains:
        if len(edges) < min_edges or a == b:
            why["short"] += 1
            continue
        chain_verts = set()
        for e in edges:
            chain_verts.add(e.verts[0].index)
            chain_verts.add(e.verts[1].index)
        others = set()
        for e in bm.edges:
            if e.seam and e not in edges:
                others.add(e.verts[0].index)
                others.add(e.verts[1].index)
        others -= {a, b}
        # corridor: vertices within D of the old chain
        near = {v: 0.0 for v in chain_verts}
        heap = [(0.0, v) for v in chain_verts]
        heapq.heapify(heap)
        while heap:
            d0, u = heapq.heappop(heap)
            if d0 > near.get(u, 1e30):
                continue
            for e in bm.verts[u].link_edges:
                w = e.other_vert(bm.verts[u]).index
                nd = d0 + e.calc_length()
                if nd <= D and nd < near.get(w, 1e30):
                    near[w] = nd
                    heapq.heappush(heap, (nd, w))
        # Dijkstra over directed edges with a turning penalty
        start = (a, -1)
        dist = {start: 0.0}
        par = {}
        heap = [(0.0, a, -1)]
        goal = None
        while heap:
            d0, u, pu = heapq.heappop(heap)
            if d0 > dist.get((u, pu), 1e30):
                continue
            if u == b:
                goal = (u, pu)
                break
            uv = bm.verts[u]
            for e in uv.link_edges:
                w = e.other_vert(uv).index
                if w not in near or (w in others and w != b):
                    continue
                if w == pu:
                    continue
                c = cost[e.index]
                if pu >= 0:
                    v_in = (uv.co - bm.verts[pu].co).normalized()
                    v_out = (bm.verts[w].co - uv.co).normalized()
                    c += turn * avg_len * (1.0 - v_in.dot(v_out)) * 0.5
                nd = d0 + c
                key = (w, u)
                if nd < dist.get(key, 1e30):
                    dist[key] = nd
                    par[key] = (u, pu)
                    heapq.heappush(heap, (nd, w, u))
        if goal is None:
            why["nopath"] += 1
            continue
        path_v = [goal[0]]
        k = goal
        while k in par:
            k = par[k]
            path_v.append(k[0])
        path_v.reverse()
        if len(path_v) < 2 or path_v[0] != a:
            continue
        new_edges = []
        ok = True
        for x, y in zip(path_v[:-1], path_v[1:]):
            f = None
            for e in bm.verts[x].link_edges:
                if e.other_vert(bm.verts[x]).index == y:
                    f = e
                    break
            if f is None:
                ok = False
                break
            new_edges.append(f)
        if not ok or {e.index for e in new_edges} == {e.index for e in edges}:
            why["same"] += 1
            continue
        prev_c = sum(cost[e.index] for e in edges)
        snap = [e.index for e in bm.edges if e.seam]
        for e in edges:
            e.seam = False
        for e in new_edges:
            e.seam = True
        if _components(bm) != base_components:     # topology of the layout changed: undo
            for e in bm.edges:
                e.seam = False
            for i in snap:
                bm.edges[i].seam = True
            why["topology"] += 1
            continue
        moved += 1
        old_cost += prev_c
        new_cost += sum(cost[e.index] for e in new_edges)
    rep = {"chains": len(chains), "moved": moved, "skipped": why,
           "cost_before": round(float(old_cost), 3), "cost_after": round(float(new_cost), 3)}
    log("seam relocation:", rep)
    return rep


# ---------------------------------------------------------------- island helpers

def _islands(bm):
    seen = set()
    out = []
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        seen.add(f0.index)
        st = [f0]
        fs = []
        while st:
            f = st.pop()
            fs.append(f.index)
            for e in f.edges:
                if e.seam:
                    continue
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        st.append(g)
        out.append(fs)
    return out


def _hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 9))))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo = []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    up = []
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def _poly_area(h):
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) * 0.5


def _min_bbox_area(h):
    best = 1e30
    for i in range(len(h)):
        d = h[(i + 1) % len(h)] - h[i]
        L = math.hypot(d[0], d[1])
        if L < 1e-12:
            continue
        c, s = d[0] / L, d[1] / L
        x = h[:, 0] * c + h[:, 1] * s
        y = -h[:, 0] * s + h[:, 1] * c
        best = min(best, (x.max() - x.min()) * (y.max() - y.min()))
    return best if best < 1e29 else _poly_area(h)


class _Scratch:
    """One reusable scratch mesh/object for trial unwraps."""

    def __init__(self):
        self.me = bpy.data.meshes.new(TMP_NAME)
        self.ob = bpy.data.objects.new(TMP_NAME, self.me)
        bpy.context.scene.collection.objects.link(self.ob)

    def free(self):
        try:
            bpy.data.objects.remove(self.ob, do_unlink=True)
            bpy.data.meshes.remove(self.me)
        except Exception:
            pass

    def unwrap(self, bm, faces, cut_edges, method="CONFORMAL"):
        """Unwrap just ``faces`` of ``bm`` with ``cut_edges`` extra seams. Returns list of
        (3D area, uv points ndarray, per-face density array) per resulting island."""
        t = bmesh.new()
        vm = {}
        fset = set(faces)
        for fi in faces:
            f = bm.faces[fi]
            vs = []
            for v in f.verts:
                nv = vm.get(v.index)
                if nv is None:
                    nv = vm[v.index] = t.verts.new(v.co)
                vs.append(nv)
            try:
                t.faces.new(vs)
            except ValueError:
                pass
        t.verts.index_update()
        t.edges.ensure_lookup_table()
        cutset = {frozenset(c) for c in cut_edges}
        inv = {nv.index: ov for ov, nv in vm.items()}
        for e in t.edges:
            a, b = inv[e.verts[0].index], inv[e.verts[1].index]
            if frozenset((a, b)) in cutset:
                e.seam = True
        for f in t.faces:
            f.select = True
        for e in t.edges:
            e.select = True
        for v in t.verts:
            v.select = True
        t.to_mesh(self.me)
        t.free()
        self.me.update()
        for uv in list(self.me.uv_layers):
            self.me.uv_layers.remove(uv)
        self.me.uv_layers.new(name="UVMap")
        ob = self.ob
        compat.set_active_only(ob)
        ts = bpy.context.scene.tool_settings
        old = ts.use_uv_select_sync
        ts.use_uv_select_sync = True
        try:
            with compat.object_override(ob):
                bpy.ops.object.mode_set(mode="EDIT")
                compat.call_op(bpy.ops.uv.unwrap, method=method, fill_holes=True, correct_aspect=True,
                               use_subsurf_data=False, margin_method="SCALED", margin=0.0)
                bpy.ops.object.mode_set(mode="OBJECT")
        finally:
            ts.use_uv_select_sync = old
            if ob.mode != "OBJECT":
                with compat.object_override(ob):
                    bpy.ops.object.mode_set(mode="OBJECT")
        me = self.me
        nl = len(me.loops)
        uv = np.empty(nl * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2).astype(np.float64)
        a3 = np.empty(len(me.polygons), np.float32)
        me.polygons.foreach_get("area", a3)
        ls = np.empty(len(me.polygons), np.int32)
        lt = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        nxt = np.arange(nl) + 1
        nxt[ls + lt - 1] = ls
        cr = uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1]
        poly_of = np.repeat(np.arange(len(ls)), lt)
        fuv = np.abs(np.bincount(poly_of, weights=cr, minlength=len(ls))) * 0.5     # uv area per face
        fdens = np.sqrt(fuv / np.maximum(a3, 1e-14))
        tb = bmesh.new()
        tb.from_mesh(me)
        tb.faces.ensure_lookup_table()
        seen = [False] * len(tb.faces)
        res = []
        for f0 in tb.faces:
            if seen[f0.index]:
                continue
            seen[f0.index] = True
            st = [f0]
            fl = []
            while st:
                f = st.pop()
                fl.append(f.index)
                for e in f.edges:
                    if e.seam:
                        continue
                    for g in e.link_faces:
                        if not seen[g.index]:
                            seen[g.index] = True
                            st.append(g)
            fl = np.array(fl)
            loops = np.concatenate([np.arange(ls[i], ls[i] + lt[i]) for i in fl])
            res.append((float(a3[fl].sum()), uv[loops], fdens[fl], len(fl), float(fuv[fl].sum())))
        tb.free()
        return res


def _quality(pieces):
    """Area-weighted packability + stretch of unwrapped pieces. Higher is better (max ~1)."""
    tot = sum(p[0] for p in pieces) or 1.0
    q = 0.0
    cv_pen = 0.0
    for a3, pts, dens, nf, uva in pieces:
        h = _hull(pts)
        ha = _poly_area(h)
        solidity = min(1.0, uva / ha) if ha > 0 else 0.0
        bb = _min_bbox_area(h)
        rect = min(1.0, uva / bb) if bb > 0 else 0.0
        q += a3 * (0.5 * solidity + 0.5 * rect)
        d = dens[dens > 0]
        cv = float(d.std() / d.mean()) if len(d) > 2 and d.mean() > 0 else 0.0
        cv_pen += a3 * min(cv, 1.0)
    return q / tot, cv_pen / tot


# ---------------------------------------------------------------- candidate cuts

def _boundary_loops(bm, fset):
    """Boundary vertex indices of the island ``fset`` as ordered loops."""
    nxt = {}
    for fi in fset:
        f = bm.faces[fi]
        for e in f.edges:
            if e.seam or len(e.link_faces) < 2 or any(g.index not in fset for g in e.link_faces):
                nxt.setdefault(e.verts[0].index, []).append(e.verts[1].index)
                nxt.setdefault(e.verts[1].index, []).append(e.verts[0].index)
    loops = []
    used = set()
    for s in list(nxt):
        if s in used:
            continue
        loop = [s]
        used.add(s)
        prev, cur = None, s
        while True:
            cand = [w for w in nxt[cur] if w != prev and w not in used]
            if not cand:
                break
            prev, cur = cur, cand[0]
            loop.append(cur)
            used.add(cur)
        loops.append(loop)
    return loops, set(nxt)


def _pockets(bm, fset, scratch, n=4):
    """Boundary vertices at the deepest concavities of the island's unwrapped outline."""
    faces = sorted(fset)
    # unwrap with no extra cuts to see the outline; need per-vertex uv: re-run via scratch mesh
    pieces = scratch.unwrap(bm, faces, [])
    if not pieces:
        return []
    # map scratch loops back to bm vertices is awkward through the ops API; recompute outline from the
    # scratch mesh directly (vertex order = insertion order of the sorted faces)
    me = scratch.me
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    vuv = {}
    vorig = {}
    # reconstruct: scratch verts were created in the order faces were visited
    order = []
    seen = set()
    for fi in faces:
        for v in bm.faces[fi].verts:
            if v.index not in seen:
                seen.add(v.index)
                order.append(v.index)
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            if vi not in vuv:
                vuv[vi] = uv[li]
    loops, bverts = _boundary_loops(bm, fset)
    pts = []
    ids = []
    for sv, ov in enumerate(order):
        if ov in bverts and sv in vuv:
            pts.append(vuv[sv])
            ids.append(ov)
    if len(pts) < 6:
        return []
    allpts = np.array(list(vuv.values()))
    h = _hull(allpts)
    if len(h) < 3:
        return []
    pts = np.array(pts)
    # distance of every boundary vertex to the hull boundary
    d = np.full(len(pts), 1e30)
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        ab = b - a
        L2 = float(ab @ ab) or 1e-12
        t = np.clip(((pts - a) @ ab) / L2, 0, 1)
        proj = a + t[:, None] * ab
        d = np.minimum(d, np.hypot(*(pts - proj).T))
    size = math.sqrt(_poly_area(h)) or 1.0
    order_i = np.argsort(-d)
    chosen = []
    for k in order_i:
        if d[k] < 0.05 * size:
            break
        if all(np.hypot(*(pts[k] - pts[c])) > 0.18 * size for c in chosen):
            chosen.append(k)
        if len(chosen) >= n:
            break
    return [ids[k] for k in chosen]


def _interior_path(bm, a, b, cost, forbid_verts):
    """Cheapest edge path a->b that uses only interior vertices (except the endpoints)."""
    dist = {a: 0.0}
    prev = {}
    heap = [(0.0, a)]
    while heap:
        dcur, u = heapq.heappop(heap)
        if dcur > dist.get(u, 1e30):
            continue
        if u == b:
            break
        for e in bm.verts[u].link_edges:
            if e.seam:
                continue
            w = e.other_vert(bm.verts[u]).index
            if w != b and w in forbid_verts:
                continue
            nd = dcur + cost[e.index]
            if nd < dist.get(w, 1e30):
                dist[w] = nd
                prev[w] = u
                heapq.heappush(heap, (nd, w))
    if b not in prev:
        return None, 0.0
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    path.reverse()
    return list(zip(path[:-1], path[1:])), dist[b]


def _best_cut(bm, fs, scratch, cost, total_area, min_piece_pct, lam, min_gain, log):
    """Best cut of island ``fs`` that clearly pays for itself, or None."""
    a3 = sum(bm.faces[i].calc_area() for i in fs)
    q0, c0 = _quality(scratch.unwrap(bm, fs, []))
    fset = set(fs)
    loops, bverts = _boundary_loops(bm, fset)
    if not loops:
        return None
    notches = _pockets(bm, fset, scratch)
    if not notches:
        return None
    targets = list(notches)
    for lp in loops:
        step = max(1, len(lp) // 8)
        targets += lp[::step]
    best = None
    for p in notches:
        for q in targets:
            if q == p or (q in notches and q < p):
                continue
            path, pc = _interior_path(bm, p, q, cost, bverts)
            if not path or len(path) < 2:
                continue
            pieces = scratch.unwrap(bm, fs, path)
            if len(pieces) < 2:
                continue
            if min(pc_[0] for pc_ in pieces) < total_area * min_piece_pct / 100.0:
                continue
            q1, c1 = _quality(pieces)
            gain = (q1 - q0) + 0.5 * (c0 - c1)
            score = gain - lam * pc / math.sqrt(a3)
            if best is None or score > best["score"]:
                best = {"score": score, "path": path, "q0": q0, "q1": q1, "c0": c0, "c1": c1,
                        "a3": a3, "faces": len(fs)}
    if config.DEBUG_SPLIT:
        log("  island", len(fs), "q0", round(q0, 3), "best", None if not best else round(best["score"], 3))
    return best if best and best["score"] > min_gain else None


# ---------------------------------------------------------------- driver

def split_islands(me, front=(0.0, -1.0, 0.0), max_cuts=20, min_piece_pct=0.8, lam=0.4, min_gain=0.02,
                  min_faces=60, log=config.log, deadline=None):
    """Add artist-style cuts to the seams of ``me``. Returns a report dict."""
    import time
    t0 = time.time()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    cost, vis = edge_costs(bm, front)
    total_area = sum(f.calc_area() for f in bm.faces) or 1.0
    scratch = _Scratch()
    cuts = []
    memo = {}                     # island key -> best candidate dict or None (islands rarely change)
    try:
        for _round in range(max_cuts):
            if deadline and time.time() > deadline:
                break
            isl = _islands(bm)
            live = set()
            for fs in isl:
                if len(fs) < min_faces:
                    continue
                key = (len(fs), min(fs), max(fs), sum(fs))
                live.add(key)
                if key in memo:
                    continue
                memo[key] = _best_cut(bm, fs, scratch, cost, total_area, min_piece_pct, lam, min_gain, log)
            best_all = None
            for key in live:
                r = memo.get(key)
                if r is not None and (best_all is None or r["score"] * r["a3"] > best_all["score"] * best_all["a3"]):
                    best_all = r
            if best_all is None:
                break
            for a, b in best_all["path"]:
                for e in bm.verts[a].link_edges:
                    if e.other_vert(bm.verts[a]).index == b:
                        e.seam = True
            ev = [vis[e.index] for a, b in best_all["path"] for e in bm.verts[a].link_edges
                  if e.other_vert(bm.verts[a]).index == b]
            cuts.append({"faces": best_all["faces"], "edges": len(best_all["path"]),
                         "shape": (round(best_all["q0"], 2), round(best_all["q1"], 2)),
                         "stretch": (round(best_all["c0"], 2), round(best_all["c1"], 2)),
                         "exposure": round(float(np.mean(ev)), 2), "score": round(best_all["score"], 3)})
            log("split:", cuts[-1])
        bm.to_mesh(me)
    finally:
        scratch.free()
        bm.free()
    me.update()
    rep = {"split_cuts": len(cuts), "split_seconds": round(time.time() - t0, 1)}
    log("split report:", rep)
    return rep
