"""Wrap the retopo'd mesh onto the source surface (a guarded shrinkwrap) before baking.

Quadriflow output sits close to the source but not on it; snapping the vertices to the nearest
source surface point tightens the silhouette and shrinks the bake's cage distance. Guards keep it
from doing harm: moves are capped, a vertex only snaps to a surface facing the same way it does
(so it can't jump across a finger gap), and mirror-plane vertices stay on the plane.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config, detail


def wrap_to_source(low, src_arrays, factor=1.0, max_pct=1.5, lock_axis=None, normal_dot=0.35, log=config.log):
    """Move ``low``'s vertices towards the nearest point of the source surface.

    ``src_arrays`` is (V, F) in the same world frame as ``low``. ``max_pct`` caps a move to that
    percentage of the bounding-box diagonal. ``lock_axis`` keeps vertices that lie on that mirror
    plane (coordinate 0) on it. Returns a small report with mean deviation before/after."""
    V, F = src_arrays
    tree = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    cap = diag * max_pct / 100.0
    me = low.data
    mw = low.matrix_world
    inv = mw.inverted()
    me.calc_normals() if hasattr(me, "calc_normals") else None
    # The normal guard below only makes sense if both surfaces agree on which way is out. Repair steps can leave
    # the low-poly, or patches of it, inside-out; every vertex there would be refused. So first turn each face
    # that plainly faces against the surface it lies on.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    m3 = mw.to_3x3()
    bm.normal_update()
    state = {}                                                 # face -> +1 keep / -1 turn
    for f in bm.faces:                                         # faces that lie right ON the surface know which way is out
        c = mw @ f.calc_center_median()
        loc, nrm, idx, dist = tree.find_nearest(c)
        if loc is None:
            continue
        size = max(e.calc_length() for e in f.edges)
        d = nrm.dot((m3 @ f.normal).normalized())
        if dist < 0.25 * size and abs(d) > 0.3:
            state[f] = 1 if d > 0 else -1
    frontier = list(state)
    while frontier:                                            # the rest (inside healed gaps, at thin walls) follow their neighbours
        f = frontier.pop()
        for lf in f.loops:
            e = lf.edge
            if len(e.link_faces) != 2:
                continue
            g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            if g in state:
                continue
            lg = next(l for l in g.loops if l.edge is e)
            same_winding = lf.vert is not lg.vert              # well-wound neighbours run a shared edge opposite ways
            state[g] = state[f] if same_winding else -state[f]
            frontier.append(g)
    flip = [f for f, sgn in state.items() if sgn < 0]
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip)
        bm.to_mesh(me)
        me.update()
        log("wrap: %d of %d faces were inside-out and have been turned the right way round" % (len(flip), len(bm.faces)))
    bm.free()
    before = []
    after = []
    why = [0, 0, 0]
    moved = skipped = 0
    new = []
    for v in me.vertices:
        p = mw @ v.co
        n = (mw.to_3x3() @ v.normal).normalized()
        loc, nrm, idx, dist = tree.find_nearest(p)
        if loc is None:
            new.append(None)
            continue
        before.append(dist)
        if dist > cap or nrm.dot(n) < normal_dot:
            skipped += 1
            why[0 if dist > cap else (1 if nrm.dot(n) < -normal_dot else 2)] += 1
            new.append(None)
            after.append(dist)
            continue
        q = p + (loc - p) * factor
        if lock_axis is not None and abs(p[lock_axis]) < 1e-9:
            q[lock_axis] = 0.0
        new.append(q)
        moved += 1
        after.append(tree.find_nearest(q)[3])
    for v, q in zip(me.vertices, new):
        if q is not None:
            v.co = inv @ q
    me.update()
    rep = {"moved": moved, "skipped": skipped, "dev_before": float(np.mean(before)) if before else 0.0,
           "dev_after": float(np.mean(after)) if after else 0.0}
    log("wrap: %d vertices moved, %d left (guards: %d too far, %d facing the other way, %d side-on); mean distance "
        "%.2f -> %.2f mm" % (moved, skipped, why[0], why[1], why[2], 1000 * rep["dev_before"], 1000 * rep["dev_after"]))
    return rep
