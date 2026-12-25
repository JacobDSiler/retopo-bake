"""Auto UV: normal-cone seam segmentation -> unwrap -> equal texel density -> tight pack.

Seams: faces are grown into regions whose normals stay inside a cone (and do not turn sharply
between neighbours), tiny regions are merged into their best neighbour, region borders become
seams. User-marked seams are respected as hard borders. Optional X-mirror of the seam set.
"""
from collections import deque

import bmesh
import bpy
import numpy as np
from mathutils import Vector, kdtree

from . import config, compat


# ---------------------------------------------------------------- seams

def relief_cuts(bm, defect_deg=110.0, max_hops=60):
    """Cut a seam from every interior 'cone' vertex (large angle defect) to the nearest existing seam /
    boundary. Flattening a cone without a cut collapses it into a fan with huge stretch; the cut gives
    the unwrapper a place to open it. Returns the number of cuts made."""
    import heapq
    import math
    bm.verts.ensure_lookup_table()
    thr = math.radians(defect_deg)
    cand = []
    for v in bm.verts:
        if v.is_boundary or any(e.seam for e in v.link_edges):
            continue
        d = abs(2.0 * math.pi - sum(l.calc_angle() for l in v.link_loops))
        if d > thr:
            cand.append((d, v.index))
    cand.sort(reverse=True)
    cuts = 0
    for _, vi in cand:
        v0 = bm.verts[vi]
        if v0.is_boundary or any(e.seam for e in v0.link_edges):
            continue                                  # an earlier cut already reaches it
        dist = {vi: 0.0}
        prev = {}
        heap = [(0.0, vi, 0)]
        goal = None
        while heap:
            dcur, ui, hops = heapq.heappop(heap)
            if dcur > dist.get(ui, 1e30):
                continue
            u = bm.verts[ui]
            if ui != vi and (u.is_boundary or any(e.seam for e in u.link_edges)):
                goal = ui
                break
            if hops >= max_hops:
                continue
            for e in u.link_edges:
                w = e.other_vert(u)
                nd = dcur + e.calc_length()
                if nd < dist.get(w.index, 1e30):
                    dist[w.index] = nd
                    prev[w.index] = (ui, e)
                    heapq.heappush(heap, (nd, w.index, hops + 1))
        if goal is None:
            continue
        cur = goal
        while cur != vi:
            pu, e = prev[cur]
            e.seam = True
            cur = pu
        cuts += 1
    return cuts


def compute_seams(me, angle_deg=58.0, crease_deg=48.0, min_island_pct=0.8, merge_angle_deg=80.0,
                  respect_user_seams=True, mirror_axis=None, smooth_iters=6, cone_cut_deg=120.0,
                  hide_seams=True, split=True, front=(0.0, -1.0, 0.0), log=config.log):
    """Mark seams on ``me`` (Mesh, object mode). Returns a report dict.

    hide_seams: re-route every seam chain along a straighter, better hidden path (core.uv_split).
    split: afterwards add artist-style cuts to islands that would pack or unwrap badly."""
    import math
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    if not respect_user_seams:
        for e in bm.edges:
            e.seam = False
    F = len(bm.faces)
    n = [f.normal.copy() for f in bm.faces]
    area = [f.calc_area() for f in bm.faces]
    cos_cone = math.cos(math.radians(angle_deg))
    cos_local = math.cos(math.radians(crease_deg))

    region = [-1] * F
    acc = []                       # area-weighted normal sum per region
    rarea = []
    for seed in sorted(range(F), key=lambda i: -area[i]):
        if region[seed] >= 0:
            continue
        rid = len(acc)
        region[seed] = rid
        a = n[seed] * area[seed]
        ra = area[seed]
        q = deque([seed])
        while q:
            fi = q.popleft()
            f = bm.faces[fi]
            for e in f.edges:
                if e.seam:
                    continue
                for g in e.link_faces:
                    gi = g.index
                    if region[gi] >= 0:
                        continue
                    avg = a.normalized() if a.length > 1e-12 else n[seed]
                    if n[gi].dot(avg) >= cos_cone and n[gi].dot(n[fi]) >= cos_local:
                        region[gi] = rid
                        a += n[gi] * area[gi]
                        ra += area[gi]
                        q.append(gi)
        acc.append(a)
        rarea.append(ra)
    n_initial = len(acc)

    # merge tiny regions into the neighbour sharing the longest border (cone permitting)
    total = sum(rarea) or 1.0
    parent = list(range(len(acc)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cos_merge = math.cos(math.radians(merge_angle_deg))
    min_area = total * min_island_pct / 100.0
    for _ in range(6):
        border = {}
        for e in bm.edges:
            if e.seam or len(e.link_faces) != 2:
                continue
            ra_, rb_ = find(region[e.link_faces[0].index]), find(region[e.link_faces[1].index])
            if ra_ != rb_:
                border[(ra_, rb_)] = border.get((ra_, rb_), 0.0) + e.calc_length()
                border[(rb_, ra_)] = border.get((rb_, ra_), 0.0) + e.calc_length()
        nb = {}
        for (x, y), L in border.items():
            nb.setdefault(x, []).append((L, y))
        changed = False
        roots = sorted({find(i) for i in range(len(acc))}, key=lambda r: rarea[r])
        for r in roots:
            if find(r) != r or rarea[r] >= min_area:
                continue
            cands = sorted(((L, find(y)) for L, y in nb.get(r, []) if find(y) != r), reverse=True)
            for L, y in cands:
                comb = acc[r] + acc[y]
                if comb.length > 1e-12 and acc[y].length > 1e-12:
                    # the merged region's mean normal must not stray too far from the big one's
                    if comb.normalized().dot(acc[y].normalized()) >= cos_merge:
                        parent[r] = y
                        acc[y] = comb
                        rarea[y] += rarea[r]
                        changed = True
                        break
        if not changed:
            break
    final = [find(r) for r in region]

    # boundary smoothing: majority vote among edge-neighbours removes ragged region borders
    # (ragged borders pack badly and lengthen the seams)
    for _ in range(smooth_iters):
        new = list(final)
        moved = 0
        for f in bm.faces:
            cnt = {}
            for e in f.edges:
                if e.seam:                      # user seams stay hard borders
                    continue
                for g in e.link_faces:
                    if g is not f:
                        cnt[final[g.index]] = cnt.get(final[g.index], 0) + 1
            if not cnt:
                continue
            best_r, best_c = max(cnt.items(), key=lambda kv: kv[1])
            cur = final[f.index]
            if best_r != cur and best_c > cnt.get(cur, 0) and best_c >= 2:
                # only move if the face still fits the target region's cone
                ra = acc[best_r] if best_r < len(acc) else None
                if ra is not None and ra.length > 1e-12 and n[f.index].dot(ra.normalized()) < cos_merge:
                    continue
                new[f.index] = best_r
                moved += 1
        final = new
        if not moved:
            break

    count = 0
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if final[e.link_faces[0].index] != final[e.link_faces[1].index]:
                e.seam = True
        if e.seam:
            count += 1

    reloc = None
    if hide_seams:
        from . import uv_split
        cost, _vis = uv_split.edge_costs(bm, front)
        reloc = uv_split.relocate_seams(bm, cost, log=log)
    cuts = relief_cuts(bm, cone_cut_deg) if cone_cut_deg else 0
    count = sum(1 for e in bm.edges if e.seam)

    mirrored = 0
    if mirror_axis in ("X", "Y", "Z"):
        ax = "XYZ".index(mirror_axis)
        kd = kdtree.KDTree(len(bm.edges))
        mids = []
        for i, e in enumerate(bm.edges):
            m = (e.verts[0].co + e.verts[1].co) * 0.5
            mids.append(m)
            kd.insert(m, i)
        kd.balance()
        avg_len = sum(e.calc_length() for e in bm.edges) / max(len(bm.edges), 1)
        for i, e in enumerate(list(bm.edges)):
            if e.seam and len(e.link_faces) == 2:
                m = mids[i].copy()
                m[ax] = -m[ax]
                co, j, d = kd.find(m)
                if d is not None and d < avg_len * 0.5 and not bm.edges[j].seam:
                    bm.edges[j].seam = True
                    mirrored += 1

    bm.to_mesh(me)
    bm.free()
    me.update()
    rep = {"regions_initial": n_initial, "regions": len({*final}), "seam_edges": count + mirrored, "cone_cuts": cuts}
    if reloc:
        rep["seams_moved"] = reloc["moved"]
    if split and mirror_axis is None:           # trial cuts would break a symmetric seam set
        from . import uv_split
        rep.update(uv_split.split_islands(me, front=front, log=log))
    log("seams:", rep)
    return rep


# ---------------------------------------------------------------- unwrap + pack

def _active_uv(me, name="UVMap"):
    uv = me.uv_layers.get(name) or (me.uv_layers[0] if len(me.uv_layers) else me.uv_layers.new(name=name))
    me.uv_layers.active = uv
    return uv


def unwrap_and_pack(ob, method="ANGLE_BASED", margin=0.002, rotate=True, uv_name="UVMap",
                    engine="TIGHT", pack_res=768, log=config.log):
    """Unwrap every seam-bounded island, equalise texel density, pack.

    engine: 'TIGHT' (core.uv_pack, interlocking outline packer) or 'BLENDER' (built-in packer).
    """
    me = ob.data
    for uv in list(me.uv_layers):          # fresh layer: the source UVs are never reused for the low-poly
        me.uv_layers.remove(uv)
    me.uv_layers.new(name=uv_name)
    me.uv_layers.active = me.uv_layers[uv_name]
    ts = bpy.context.scene.tool_settings
    old_sync = ts.use_uv_select_sync
    ts.use_uv_select_sync = True
    compat.set_active_only(ob)
    try:
        with compat.object_override(ob):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="SELECT")
            compat.call_op(bpy.ops.uv.unwrap, method=method, fill_holes=True, correct_aspect=True,
                           use_subsurf_data=False, margin_method="SCALED", margin=0.0)
            compat.call_op(bpy.ops.uv.average_islands_scale, scale_uv=False, shear=False)
            if engine != "TIGHT":
                compat.call_op(bpy.ops.uv.pack_islands, udim_source="CLOSEST_UDIM", rotate=rotate,
                               rotate_method="ANY", scale=True, merge_overlap=False,
                               margin_method="FRACTION", margin=margin, pin=False, shape_method="CONCAVE")
            bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        ts.use_uv_select_sync = old_sync
        if ob.mode != "OBJECT":
            with compat.object_override(ob):
                bpy.ops.object.mode_set(mode="OBJECT")
    prep = None
    if engine == "TIGHT":
        from . import uv_pack
        prep = uv_pack.pack(me, margin=margin, resolution=pack_res, uv_name=uv_name)
        if not prep.get("ok"):
            log("tight packer failed (%s); falling back to Blender's packer" % prep.get("reason"))
            return unwrap_and_pack(ob, method, margin, rotate, uv_name, "BLENDER", pack_res, log=log)
    rep = uv_report(me)
    rep["engine"] = engine
    return rep


def uv_report(me):
    """Utilisation (sum of UV face area / 1x1 tile), texel-density spread, overlap proxy."""
    if not len(me.uv_layers) or not len(me.polygons):
        return {"utilisation": 0.0}
    uv = me.uv_layers.active.data
    nl = len(me.loops)
    arr = np.empty(nl * 2, np.float32)
    uv.foreach_get("uv", arr)
    arr = arr.reshape(-1, 2).astype(np.float64)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    # polygon shoelace
    nxt = np.arange(nl)
    nxt[:-1] += 1
    poly_of = np.repeat(np.arange(len(ls)), lt)
    last = ls + lt - 1
    nxt[last] = ls
    cross = arr[:, 0] * arr[nxt, 1] - arr[nxt, 0] * arr[:, 1]
    uv_area = np.abs(np.bincount(poly_of, weights=cross, minlength=len(ls))) * 0.5
    area3d = np.empty(len(me.polygons), np.float32)
    me.polygons.foreach_get("area", area3d)
    good = area3d > np.median(area3d) * 1e-3          # ignore degenerate faces in the statistics
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.sqrt(uv_area[good] / area3d[good])
    dens = dens[np.isfinite(dens) & (dens > 0)]
    out_of_tile = float(((arr < -1e-4) | (arr > 1 + 1e-4)).any(axis=1).mean())
    rep = {"utilisation": float(uv_area.sum()),
           "density_cv": float(dens.std() / dens.mean()) if len(dens) else 0.0,
           "uv_outside_tile": out_of_tile}
    config.log("uv:", rep)
    return rep


def auto_uv(ob, angle_deg=40.0, crease_deg=48.0, min_island_pct=0.3, respect_user_seams=True,
            mirror_axis=None, method="ANGLE_BASED", margin=0.002, rotate=True, engine="TIGHT",
            pack_res=768, hide_seams=True, split=True, front=(0.0, -1.0, 0.0)):
    srep = compute_seams(ob.data, angle_deg, crease_deg, min_island_pct, 80.0, respect_user_seams, mirror_axis,
                         hide_seams=hide_seams, split=split, front=front)
    urep = unwrap_and_pack(ob, method, margin, rotate, "UVMap", engine, pack_res)
    urep.update(srep)
    return urep
