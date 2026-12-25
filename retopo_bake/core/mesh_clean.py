"""Pre-clean for AI-generated / scanned meshes. Works on a COPY; the source is never touched.

Typical input problems handled: vertices split along UV seams / hard normals (glTF, FBX),
tiny holes, 3+ faces sharing an edge, bow-tie vertices, floating specks, flipped normals.
"""
import bmesh
import bpy
from mathutils import Matrix

from . import config


def evaluated_world_mesh(obj, depsgraph=None):
    """New Mesh datablock: modifiers applied, transformed to world space."""
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(depsgraph)
    me = bpy.data.meshes.new_from_object(eo, preserve_all_data_layers=True, depsgraph=depsgraph)
    me.transform(obj.matrix_world)
    me.update()
    return me


def bbox_diag(me):
    if not me.vertices:
        return 0.0
    import numpy as np
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return float(((co.max(0) - co.min(0)) ** 2).sum() ** 0.5)


def _boundary_edges(bm):
    return [e for e in bm.edges if e.is_boundary]


def _components(bm):
    """Face islands -> list of (faces, area)."""
    seen = set()
    out = []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack = [f]
        seen.add(f.index)
        comp = []
        area = 0.0
        while stack:
            x = stack.pop()
            comp.append(x)
            area += x.calc_area()
            for e in x.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        out.append((comp, area))
    return out


def _flipped_edges(bm):
    """Edges whose two faces run the same direction (inconsistent winding)."""
    out = []
    for e in bm.edges:
        ll = e.link_loops
        if len(ll) == 2 and ll[0].vert == ll[1].vert:
            out.append(e)
    return out


def count_problems(bm):
    over = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    bnd = sum(1 for e in bm.edges if e.is_boundary)
    loose = sum(1 for v in bm.verts if not v.link_edges)
    bow = sum(1 for v in bm.verts if v.link_edges and not v.is_manifold and not v.is_boundary)
    return {"over_shared_edges": over, "boundary_edges": bnd, "loose_verts": loose,
            "bowtie_verts": bow, "flipped_edges": len(_flipped_edges(bm))}


def is_closed_manifold(bm):
    p = count_problems(bm)
    return not any(p.values()) and all(e.is_manifold for e in bm.edges)


def is_sheet_manifold(bm):
    """Open surface that is otherwise clean: every edge on one or two faces, consistent winding."""
    p = count_problems(bm)
    return not (p["over_shared_edges"] or p["loose_verts"] or p["bowtie_verts"] or p["flipped_edges"])


def clean_bmesh(bm, weld_dist=1e-5, fill_holes=True, min_island_pct=0.05, max_passes=8, log=config.log, open_ok=False):
    """In-place clean. Returns a report dict. ``open_ok``: the surface is meant to be an open sheet (cloth),
    so boundaries are kept and never filled."""
    if open_ok:
        fill_holes = False
    rep = {"input": {"verts": len(bm.verts), "faces": len(bm.faces)}}
    bm.verts.ensure_lookup_table()
    bm.edges.index_update()
    bm.faces.index_update()

    # 1. weld
    n0 = len(bm.verts)
    if weld_dist > 0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=weld_dist)
    rep["welded_verts"] = n0 - len(bm.verts)

    # 2. degenerate faces / loose
    bad = [f for f in bm.faces if f.calc_area() < 1e-14]
    if bad:
        bmesh.ops.delete(bm, geom=bad, context="FACES")
    rep["degenerate_faces"] = len(bad)
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")

    # 3. floating specks
    bm.faces.index_update()
    comps = _components(bm)
    total = sum(a for _, a in comps) or 1.0
    removed = 0
    if min_island_pct > 0 and len(comps) > 1:
        kill = [f for faces, a in comps if a / total * 100.0 < min_island_pct for f in faces]
        if kill and len(kill) < len(bm.faces):
            bmesh.ops.delete(bm, geom=kill, context="FACES")
            removed = len(kill)
    rep["speck_faces_removed"] = removed
    rep["islands"] = len(comps)

    # 4. manifold repair loop (what Blender's Quadriflow precheck demands: every edge on <=2 faces,
    #    consistent winding, no wire edges)
    holes_filled = 0
    for p in range(max_passes):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.edges.index_update()
        kill = set()
        for e in bm.edges:
            if len(e.link_faces) > 2:
                kill.update(e.link_faces)
        for e in _flipped_edges(bm):
            kill.update(e.link_faces)
        for v in bm.verts:
            if v.link_faces and not v.is_manifold and not v.is_boundary:
                kill.update(v.link_faces)
        if kill:
            bmesh.ops.delete(bm, geom=list(kill), context="FACES")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
        if fill_holes:
            be = _boundary_edges(bm)
            if be and p >= 3 and len(be) <= 400:
                # the same few holes keep coming back (the fill makes faces the checks above delete again):
                # widen each by one ring of faces so the rim is clean, then fill
                ragged = list({f for e in be for v in e.verts for f in v.link_faces})
                bmesh.ops.delete(bm, geom=ragged, context="FACES")
                bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
                be = _boundary_edges(bm)
            if be:
                res = bmesh.ops.holes_fill(bm, edges=be, sides=64)
                new = res.get("faces", [])
                if new:
                    bmesh.ops.triangulate(bm, faces=new)
                holes_filled += len(new)
                be = _boundary_edges(bm)
                if be:
                    res = bmesh.ops.triangle_fill(bm, use_beauty=True, edges=be)
                    holes_filled += len(res.get("geom", []))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.edges.index_update()
        pr = count_problems(bm)
        if not pr["over_shared_edges"] and not pr["flipped_edges"] and not pr["bowtie_verts"] and (
                not fill_holes or not pr["boundary_edges"]):
            break
    rep["holes_filled_faces"] = holes_filled
    rep["repair_passes"] = p + 1

    # 5. final report
    rep["after"] = count_problems(bm)
    rep["manifold"] = is_sheet_manifold(bm) if open_ok else is_closed_manifold(bm)
    rep["output"] = {"verts": len(bm.verts), "faces": len(bm.faces)}
    log("clean:", rep)
    return rep


def clean_object_to_mesh(src, weld_dist=1e-5, fill_holes=True, min_island_pct=0.05, depsgraph=None, open_ok=False):
    """Return (clean Mesh in world space, report). Source untouched."""
    me = evaluated_world_mesh(src, depsgraph)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    rep = clean_bmesh(bm, weld_dist, fill_holes, min_island_pct, open_ok=open_ok)
    out = bpy.data.meshes.new(config.TMP_PREFIX + "clean")
    bm.to_mesh(out)
    bm.free()
    for p in out.polygons:
        p.use_smooth = True      # lesson: temporary copies must be smooth-shaded
    out.update()
    return out, rep
