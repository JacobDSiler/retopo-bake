"""Silhouette / surface deviation report, low-poly vs high-poly (two-way nearest distance)."""
import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import config
from .mesh_clean import evaluated_world_mesh, bbox_diag


def _bvh_from_mesh(me):
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _sample_points(me, max_pts=40000, seed=1):
    """Vertices + face centres (+ edge midpoints), capped."""
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    pts = [co]
    if len(me.polygons):
        cen = np.empty(len(me.polygons) * 3, dtype=np.float32)
        me.polygons.foreach_get("center", cen)
        pts.append(cen.reshape(-1, 3))
    if len(me.edges):
        ev = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        pts.append((co[ev[:, 0]] + co[ev[:, 1]]) * 0.5)
    p = np.concatenate(pts)
    if len(p) > max_pts:
        rng = np.random.default_rng(seed)
        p = p[rng.choice(len(p), max_pts, replace=False)]
    return p


def _dists(tree, pts):
    from mathutils import Vector
    d = np.empty(len(pts), dtype=np.float32)
    for i, p in enumerate(pts):
        loc, nor, idx, dist = tree.find_nearest(Vector(p))
        d[i] = dist if dist is not None else np.inf
    return d


def measure(low_obj, high_obj, depsgraph=None):
    """Return dict: max/p95/mean distance in scene units and as % of the high-poly bbox diagonal.

    ``fwd``: low -> high (is the low-poly floating off the surface?)
    ``rev``: high -> low (did the low-poly lose features / limbs / thin parts?)
    """
    lo = evaluated_world_mesh(low_obj, depsgraph)
    hi = evaluated_world_mesh(high_obj, depsgraph)
    diag = bbox_diag(hi) or 1.0
    t_hi = _bvh_from_mesh(hi)
    t_lo = _bvh_from_mesh(lo)
    fwd = _dists(t_hi, _sample_points(lo))
    rev = _dists(t_lo, _sample_points(hi))
    bpy.data.meshes.remove(lo)
    bpy.data.meshes.remove(hi)

    def stats(d):
        return {"max": float(d.max()), "p95": float(np.percentile(d, 95)), "mean": float(d.mean()),
                "max_pct": float(d.max() / diag * 100), "p95_pct": float(np.percentile(d, 95) / diag * 100),
                "mean_pct": float(d.mean() / diag * 100)}

    rep = {"diag": diag, "fwd": stats(fwd), "rev": stats(rev)}
    rep["worst_pct"] = max(rep["fwd"]["max_pct"], rep["rev"]["max_pct"])
    rep["p95_pct"] = max(rep["fwd"]["p95_pct"], rep["rev"]["p95_pct"])
    config.log("deviation: fwd(max %.3f%% p95 %.3f%%) rev(max %.3f%% p95 %.3f%%) of bbox diag %.3f" % (
        rep["fwd"]["max_pct"], rep["fwd"]["p95_pct"], rep["rev"]["max_pct"], rep["rev"]["p95_pct"], diag))
    return rep
