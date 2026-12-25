"""Intent: where the topology should spend its quads, derived from how the model will be used.

The map (one number 0..1 per source vertex) comes from, in order of authority:
  1. the ``RB_Detail`` vertex group, if the artist painted or edited one (used exactly as painted);
  2. otherwise the deformation map: the rig is put through its stress poses and every vertex gets the worst
     stretch/compression of the edges around it (elbows, knees, shoulders, hips, wrists, neck light up);
     with no rig, an optional humanoid estimate (core/deform.py) does the same from a fitted skeleton.
The map becomes a few blobs (centre, radius, magnification) for the density warp in core/detail.py, the same
exact, monotone mechanism that already keeps fingers apart, so no new retopo back end is involved.
"""
import numpy as np
import bpy

from . import config, detail, rig, skin_check

GROUP = "RB_Detail"


# ---------------------------------------------------------------- map sources
def read_painted(src):
    vg = src.vertex_groups.get(GROUP)
    if vg is None:
        return None
    w = np.zeros(len(src.data.vertices))
    for v in src.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
    return w if w.any() else None


def write_group(src, w):
    vg = src.vertex_groups.get(GROUP) or src.vertex_groups.new(name=GROUP)
    vg.remove(list(range(len(src.data.vertices))))
    for i in np.nonzero(w > 0.02)[0]:
        vg.add([int(i)], float(min(1.0, w[i])), "REPLACE")
    return vg


def _edges(F):
    e = set()
    for f in F:
        for a, b in zip(f, list(f[1:]) + [f[0]]):
            e.add((a, b) if a < b else (b, a))
    return np.array(sorted(e), dtype=int) if e else np.zeros((0, 2), int)


def rig_strain(src, arm, log=config.log):
    """Per-vertex worst edge stretch/compression (|ln length ratio|, averaged around the vertex) over the rig's
    stress poses. Returns (strain, {pose: p99}). The rest pose is restored."""
    saved = {pb.name: (pb.rotation_mode, pb.rotation_quaternion.copy(), pb.location.copy()) for pb in arm.pose.bones}
    prev = arm.data.pose_position
    arm.data.pose_position = "POSE"
    best, per = None, {}
    try:
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1, 0, 0, 0)
        bpy.context.view_layer.update()
        V0, F = skin_check._eval_world(src)
        V0 = np.array(V0)
        E = _edges(F)
        l0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
        ok = l0 > 1e-9
        cnt = np.maximum(np.bincount(E[:, 0], minlength=len(V0)) + np.bincount(E[:, 1], minlength=len(V0)), 1)
        best = np.zeros(len(V0))
        for name, ops in skin_check.stress_poses(arm):
            for pb in arm.pose.bones:
                pb.rotation_quaternion = (1, 0, 0, 0)
            for pb, axis, deg in ops:
                pb.rotation_quaternion = skin_check._world_rot(arm, pb, axis, deg)
            bpy.context.view_layer.update()
            V1 = np.array(skin_check._eval_world(src)[0])
            l1 = np.linalg.norm(V1[E[:, 0]] - V1[E[:, 1]], axis=1)
            s = np.where(ok, np.abs(np.log(np.maximum(l1, 1e-12) / np.maximum(l0, 1e-12))), 0.0)
            acc = np.bincount(E[:, 0], s, minlength=len(V0)) + np.bincount(E[:, 1], s, minlength=len(V0))
            vs = acc / cnt
            best = np.maximum(best, vs)
            per[name] = float(np.percentile(vs, 99))
    finally:
        for pb in arm.pose.bones:
            m, q, loc = saved[pb.name]
            pb.rotation_mode = m
            pb.rotation_quaternion = q
            pb.location = loc
        arm.data.pose_position = prev
        bpy.context.view_layer.update()
    log("intent: rig strain over %d poses (p99 per pose: %s)" % (
        len(per), ", ".join("%s %.2f" % (k, v) for k, v in per.items())))
    return best, per


def humanoid_strain(src, max_faces=60000, log=config.log):
    """Rig-free estimate through core/deform.py: fit a humanoid skeleton to the mesh and skin it through
    joint-limit poses. Only sensible for standing human-like characters. Returns per-vertex strain."""
    from . import deform
    V, F = detail.world_arrays(src)
    tri = []
    for f in F:
        for k in range(1, len(f) - 1):
            tri.append((f[0], f[k], f[k + 1]))
    T = np.array(tri, dtype=int)
    res = deform.analyse(V, T, log=lambda *a: log("intent: " + " ".join(str(x) for x in a)))
    need = np.asarray(res["need"], float)            # per triangle 0..1
    vs = np.zeros(len(V))
    cnt = np.zeros(len(V))
    for k in range(3):
        np.add.at(vs, T[:, k], need)
        np.add.at(cnt, T[:, k], 1.0)
    return vs / np.maximum(cnt, 1.0)


def normalise(strain, floor=0.03):
    """Strain -> 0..1: below ``floor`` the surface is effectively rigid, the p98 maps to 1."""
    p = float(np.percentile(strain, 98))
    if p <= floor:
        return np.zeros_like(strain)
    return np.clip((strain - floor) / (p - floor), 0.0, 1.0)


def complexity_map(src, target_faces, log=config.log):
    """Where the shape is too intricate for the quads it is about to get (0..1 per vertex).
    Chop space into boxes about one and a half quads wide and look at which way the surface faces inside each
    box. On a broad, smooth area it all faces one way. Where a box holds a whole finger, an ear, a strap, a
    buckle or a hard crease, the surface in it faces many ways - one quad could never hold that, so that is
    where more quads should go. Needs nothing but the mesh: works on a prop, a scan or an unrigged figure,
    and costs a fraction of a second even on a million triangles."""
    V, F = detail.world_arrays(src)
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    if len(F) < 20 or not target_faces:
        return None
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * 0.5       # area-weighted normals
    area = np.linalg.norm(fn, axis=1)
    total = float(area.sum())
    if total <= 0:
        return None
    ell = (total / float(target_faces)) ** 0.5
    cell = 1.6 * ell
    cen = V[F].mean(1)
    rough_v = np.zeros(len(V))
    for off in (0.0, 0.5):                                     # two grids half a box apart, so nothing hides on a border
        keys = np.floor(cen / cell + off).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        vec = np.zeros((len(uniq), 3))
        np.add.at(vec, inv, fn)
        tot = np.zeros(len(uniq))
        np.add.at(tot, inv, area)
        rough = 1.0 - np.linalg.norm(vec, axis=1) / np.maximum(tot, 1e-20)
        rough[tot < 0.15 * cell * cell] = 0.0                  # a sliver of surface clipping a box says nothing
        index = {tuple(k): i for i, k in enumerate(uniq.tolist())}
        vk = np.floor(V / cell + off).astype(np.int64)
        rv = np.array([rough[index[t]] if t in index else 0.0 for t in map(tuple, vk.tolist())])
        rough_v = np.maximum(rough_v, rv)
    # Relative, not absolute: at a small budget nearly everything is "too intricate", and a map that says
    # "everywhere" says nothing. Only what stands out from the rest of this model counts - at most its top tenth.
    lo = max(0.10, float(np.percentile(rough_v, 90)))
    hi = max(lo + 0.15, float(np.percentile(rough_v, 99)))
    w = np.clip((rough_v - lo) / (hi - lo), 0.0, 1.0)
    log("complexity: %.1f%% of the surface is too intricate for %.1f mm quads (fingers, ears, straps, creases)" % (
        100.0 * float((w > 0.35).mean()), ell * 1000))
    return w


def build_map(src, s, log=config.log, shape=True):
    """The importance map (0..1 per vertex) or None. Painted group wins; else what bends (from the rig) and,
    with ``shape``, what is intricate (from the mesh itself), whichever asks for more at each vertex.
    Joint loops ask with shape=False: an ear is intricate but it is not a joint."""
    w = read_painted(src)
    if w is not None:
        log("intent: using the painted %s group (%d vertices)" % (GROUP, int((w > 0.05).sum())))
        return w
    w = None
    if getattr(s, "intent", False) and getattr(s, "intent_deform", True):
        arm = rig.find_armature(src)
        if arm is not None:
            strain, _ = rig_strain(src, arm, log)
            w = normalise(strain)
        elif getattr(s, "intent_humanoid", False):
            w = normalise(humanoid_strain(src, log=log), floor=0.0)
    if shape and getattr(s, "complexity", False):
        try:
            c = complexity_map(src, getattr(s, "target_faces", 0), log)
        except Exception as e:
            c = None
            log("complexity: map skipped (%s)" % e)
        if c is not None:
            w = c if w is None or len(w) != len(c) else np.maximum(w, c)
    return w


# ---------------------------------------------------------------- blobs for the warp
def _split(P, W, rcap, depth=0):
    """Recursively split a weighted point cloud (2-means) until each part fits in ``rcap``."""
    c = (P * W[:, None]).sum(0) / max(W.sum(), 1e-9)
    r = float(np.max(np.linalg.norm(P - c, axis=1)))
    if r <= rcap or len(P) < 8 or depth > 6:
        return [(P, W)]
    d = P - c
    u, sv, vt = np.linalg.svd(d * np.sqrt(W[:, None]), full_matrices=False)
    ax = vt[0]
    side = d @ ax > 0
    if side.all() or (~side).all():
        return [(P, W)]
    return _split(P[side], W[side], rcap, depth + 1) + _split(P[~side], W[~side], rcap, depth + 1)


def blobs(V, w, diag, strength=2.0, min_w=0.35, cell_pct=2.5, rcap_pct=9.0, rmin_pct=1.2, max_blobs=24):
    """Cluster the high-importance vertices into radial blobs {c, R, m, label}. Weighted by importance;
    elongated clusters (a whole forearm) are split so no blob is bigger than ``rcap_pct`` of the model."""
    sel = np.nonzero(w >= min_w)[0]
    if len(sel) < 10:
        return []
    cell = diag * cell_pct / 100.0
    keys = np.floor(V[sel] / cell).astype(int)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    index = {tuple(k): i for i, k in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k, i in index.items():
        for d in np.ndindex(3, 3, 3):
            j = index.get((k[0] + d[0] - 1, k[1] + d[1] - 1, k[2] + d[2] - 1))
            if j is not None and j != i:
                parent[find(i)] = find(j)
    comp = np.array([find(i) for i in inv])
    out = []
    rcap = diag * rcap_pct / 100.0
    for cid in np.unique(comp):
        m = sel[comp == cid]
        if len(m) < 10:
            continue
        for P, W in _split(V[m], w[m], rcap):
            c = (P * W[:, None]).sum(0) / W.sum()
            r = float(np.percentile(np.linalg.norm(P - c, axis=1), 95)) * 1.25
            r = max(r, diag * rmin_pct / 100.0)
            mean = float(W.mean())
            out.append(dict(c=c, R=r, m=1.0 + (strength - 1.0) * min(1.0, mean * 1.15), label="intent", bones=[],
                            weight=float(W.sum())))
    out.sort(key=lambda b: -b["weight"])
    return out[:max_blobs]


def regions(src, s, existing=(), log=config.log):
    """Warp regions from the importance map, skipping places an existing region (hands, head) already covers."""
    bend = build_map(src, s, log, shape=False)                # what bends: also what the joint loops go by
    w = bend
    if getattr(s, "complexity", False) and read_painted(src) is None:
        try:
            c = complexity_map(src, getattr(s, "target_faces", 0), log)
            if c is not None:
                w = c if w is None or len(w) != len(c) else np.maximum(w, c)
        except Exception as e:
            log("complexity: map skipped (%s)" % e)
    if w is None or not (w > 0.35).any():
        return [], bend
    V, _F = detail.world_arrays(src)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    bl = blobs(V, w, diag, strength=getattr(s, "intent_strength", 2.0))
    keep = []
    for b in bl:
        if any(np.linalg.norm(np.asarray(b["c"]) - np.asarray(e["c"])) < 1.0 * e["R"] for e in existing):
            continue
        keep.append(b)
    for k, b in enumerate(keep):
        b["label"] = "intent %d" % (k + 1)
        b.pop("weight", None)
        log("intent: blob %d centre %s R=%.3f x%.2f" % (k + 1, np.round(b["c"], 3), b["R"], b["m"]))
    return keep, bend


# ---------------------------------------------------------------- joint loops
# Quadriflow cannot be told where an edge loop must run, but it does form a complete, planar ring along a
# shallow groove in its input. So a groove is cut around each hinge joint, Quadriflow runs, and the groove is
# then pushed back onto the real surface: the ring stays where the groove was, on the plane of the joint.
import re as _re

_BALL_KINDS = [("shoulder", r"upperarm|upper_arm|^arm[._]|^(left|right)arm$"), ("hip", r"thigh|upleg|upper_leg")]
_JOINT_KINDS = [("elbow", r"lowerarm|forearm|lower_arm"), ("wrist", r"hand"),
                ("knee", r"calf|shin|lowerleg|lower_leg|^(left|right)leg$"),
                ("ankle", r"foot"), ("neck", r"^head$|^head[._]\w$|^head_m$|_head$")]


def _bn(name):
    """Bone name lower-cased with a Mixamo-style 'mixamorig:' / 'mixamorig1_' namespace removed."""
    return _re.sub(r"^mixamorig\d*[:_]?", "", name.lower().split(":")[-1])


def _own_ids(b, W, gidx):
    """Vertices (weight > 0.5) carried by a bone and by the twist bones hanging off it. AccuRIG and Mixamo-style
    auto-riggers put the skin weights on the twist helpers, leaving the main limb bone with none."""
    ids, stack = [], [b]
    while stack:
        c = stack.pop()
        ids += W.get(gidx.get(c.name, -1), [])
        stack += [k for k in c.children if _helper(k.name)]
    return ids


_HELPER_RE = _re.compile(r"twist|correct|(?:^|_)cor(?:_|$)|bicep|tricep|bulge|roll|helper|"
                         r"_(?:in|out|fwd|bck|inner|outer|upr|lwr|kneeback|bck_lwr|bck_upr|fwd_lwr|fwd_upr)(?:_|$)")


def _helper(name):
    """A twist or corrective bone: it carries skin for the limb bone it hangs off and is not a joint itself
    (Unreal's Manny and Quinn put most of a limb's weights on bones like lowerarm_in_l or thigh_bck_lwr_r)."""
    return bool(_HELPER_RE.search(name.lower()))


def _limb_len(b, mw):
    """Length of the limb segment a bone drives: to the head of its next real (non-twist) child. Imported rigs
    (glTF, FBX at 0.01 scale) often carry meaningless bone tails, so the tail is only the fallback."""
    h = np.array(mw @ b.head_local)
    kids = [k for k in b.children if not _helper(k.name)]
    d = [float(np.linalg.norm(np.array(mw @ k.head_local) - h)) for k in kids]
    d = [x for x in d if x > 1e-5]
    if d:
        return max(d)
    return float(np.linalg.norm(np.array(mw @ b.tail_local) - h))


def joint_loops(src, arm=None, log=config.log):
    """Hinge joints of the rig as loop planes: {c, n, rho, label} (world space; rho = limb radius there).
    The plane passes through the joint; its centre is taken from the skin the two bones carry, not from the bone
    itself, because auto-riggers often leave a joint off the limb's centre line."""
    arm = arm or rig.find_armature(src)
    if arm is None:
        return []
    mw = arm.matrix_world
    V, _F = detail.world_arrays(src)
    gidx = {vg.name: vg.index for vg in src.vertex_groups}
    W = {}
    for v in src.data.vertices:
        for g in v.groups:
            if g.weight > 0.5:
                W.setdefault(g.group, []).append(v.index)
    out, seen = [], set()
    for b in arm.data.bones:
        low = _bn(b.name)
        if b.parent is None or _helper(low) or "handle" in low or "ball" in low:
            continue
        kind = next((k for k, pat in _JOINT_KINDS if _re.search(pat, low)), None)
        if kind is None or any(_re.search(pat, _bn(b.parent.name)) for _k, pat in _JOINT_KINDS if _k == kind):
            continue
        if b.name in seen:
            continue
        seen.add(b.name)
        p = b.parent
        c = np.array(mw @ b.head_local)
        dp = c - np.array(mw @ p.head_local)
        dc = np.array(mw @ b.tail_local) - c
        lp = float(np.linalg.norm(dp))
        if lp < 1e-6 or np.linalg.norm(dc) < 1e-6:
            continue
        up = dp / lp
        if kind in ("knee", "elbow"):                        # hinge: the plane that halves the bend
            n = up + dc / np.linalg.norm(dc)
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
        else:                                                # wrist, ankle, neck: square across the limb above it
            n = up
        ids = _own_ids(b, W, gidx) + _own_ids(p, W, gidx)
        if len(ids) < 20:
            continue
        P = V[np.array(ids)]
        d = P - c
        t = d @ up
        near = (t > -0.3 * lp) & (t < 0.05 * lp)             # the parent's side, just above the joint
        if near.sum() < 10:
            near = np.abs(t) < 0.3 * lp
        if near.sum() < 10:
            continue
        cen = P[near].mean(0)
        c2 = c + (cen - c) - ((cen - c) @ n) * n             # on the limb's own centre line, still at the joint
        d2 = P[near] - c2
        a = np.linalg.norm(d2 - (d2 @ n)[:, None] * n, axis=1)
        out.append(dict(c=c2, n=n, rho=float(np.percentile(a, 90)), label="%s %s" % (kind, b.name)))
    for L in out:
        log("intent: joint loop %s at %s radius %.3f" % (L["label"], np.round(L["c"], 3), L["rho"]))
    return out


def mirror_loops(loops, plane, side, axis=0, tol=0.02):
    """Loops in the symmetrised frame. Every joint gets the same ring on both sides: loops found on either side
    are folded onto the kept side (the first of each near-coincident pair wins), then mirrored. Loops on the
    centre plane stay single."""
    kept = []
    for L in loops:
        c = np.array(L["c"], float).copy()
        c[axis] -= plane
        n = np.array(L["n"], float).copy()
        pts = None
        if L.get("pts") is not None:
            pts = np.array(L["pts"], float).copy()
            pts[:, axis] -= plane
        central = abs(c[axis]) < tol
        if not central and c[axis] * side < 0:               # found on the dropped side: reflect it over
            c[axis] = -c[axis]
            n[axis] = -n[axis]
            if pts is not None:
                pts[:, axis] = -pts[:, axis]
        rho = float(L["rho"])
        if any(np.linalg.norm(c - K["c"]) < max(K["rho"], rho) and abs(float(n @ K["n"])) > 0.8 for K in kept):
            continue                                         # the same joint, already there
        kept.append(dict(L, c=c, n=n, pts=pts, _central=central))
    res = []
    for K in kept:
        central = K.pop("_central")
        res.append(K)
        if central:
            continue
        c2, n2 = K["c"].copy(), K["n"].copy()
        c2[axis] = -c2[axis]
        n2[axis] = -n2[axis]
        p2 = None
        if K.get("pts") is not None:
            p2 = K["pts"].copy()
            p2[:, axis] = -p2[:, axis]
        res.append(dict(K, c=c2, n=n2, pts=p2, label=K["label"] + " (mirror)"))
    return res


def _perps(n):
    t = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u = t / np.linalg.norm(t)
    return u, np.cross(n, u)


DEPTH, SIG = 0.15, 0.8


def groove(P, loops, warp, edge, depth=None, sig=None):
    """Cut a shallow groove around each loop plane into ``P`` (already in the warped frame the remesh sees).
    ``edge`` is the quad edge length there. Returns (P, zones) with zones in the UNwarped frame."""
    P = np.array(P, float)
    zones = []
    depth = DEPTH if depth is None else depth
    sig = SIG if sig is None else sig
    for L in loops:
        c = np.asarray(L["c"], float)
        n = np.asarray(L["n"], float)
        rho = L["rho"]
        u, v = _perps(n)
        cw = warp.apply(c[None])[0]
        ms = [np.linalg.norm(warp.apply((c + d * rho)[None])[0] - cw) / rho for d in (u, v)]
        m = float(np.mean(ms))
        nw = warp.apply((c + n * rho)[None])[0] - cw
        nw /= np.linalg.norm(nw)
        sigma = sig * edge
        d = P - cw
        t = d @ nw
        ax = d - t[:, None] * nw
        a = np.linalg.norm(ax, axis=1)
        sel = (np.abs(t) < 3.2 * sigma) & (a < 1.35 * rho * m) & (a > 1e-9)
        P[sel] -= ax[sel] / a[sel, None] * (depth * a[sel] * np.exp(-(t[sel] / sigma) ** 2))[:, None]
        zones.append(dict(c=c, n=n, rho=rho, sigma=sigma / m, n_sel=int(sel.sum())))
    return P, zones


def restore(low, zones, base_tree):
    """Push low-poly vertices inside the groove zones back onto the real surface (``base_tree``: BVHTree of the
    undistorted input in the low-poly's frame). The ring stays in its plane; only the groove depth is removed."""
    from mathutils import Vector
    me = low.data
    mw = low.matrix_world
    inv = mw.inverted()
    P = np.array([tuple(mw @ v.co) for v in me.vertices])
    moved = np.zeros(len(P), bool)
    for z in zones:
        d = P - z["c"]
        t = d @ z["n"]
        a = np.linalg.norm(d - t[:, None] * z["n"], axis=1)
        moved |= (np.abs(t) < 3.6 * z["sigma"]) & (a < 1.6 * z["rho"])
    for i in np.nonzero(moved)[0]:
        loc, _n, _i, _d = base_tree.find_nearest(Vector(P[i].tolist()))
        if loc is not None:
            me.vertices[int(i)].co = inv @ loc
    me.update()
    return int(moved.sum())


def mirror_blobs(blobs, plane, side, axis=0, reach=2.6):
    """Blobs in the symmetrised frame, built so a blob and its mirror never overlap: warps do not commute, so only
    non-overlapping mirror pairs keep the warped mesh symmetric. Blobs near the plane are centred on it (one
    self-symmetric blob); blobs on the discarded side are replaced by the mirror of their partner; the rest are
    shrunk until blob and mirror are disjoint (or dropped when that would leave almost nothing)."""
    out = []
    for b in blobs:
        c = np.array(b["c"], float).copy()
        c[axis] -= plane
        x, R = c[axis], b["R"]
        if abs(x) < 0.5 * R:
            c[axis] = 0.0
            out.append(dict(b, c=c))
        elif x * side > 0:
            Re = min(R, abs(x) / reach)
            if Re < 0.35 * R:
                continue
            c2 = c.copy()
            c2[axis] = -c2[axis]
            out.append(dict(b, c=c, R=Re))
            out.append(dict(b, c=c2, R=Re, label=b["label"] + " (mirror)"))
    return out


# ---------------------------------------------------------------- hot-spot loops (QuadWild)
def section_loop(V, F, c, n, rho, prefer=None):
    """Closed cross-section of the surface by the plane (c, n): the loop nearest to ``prefer`` (default c)
    whose size fits a limb of radius ``rho``. Returns an ordered (k, 3) array or None."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    s = (V - c) @ n
    sg = s[F]
    cross = (sg.min(1) < 0) & (sg.max(1) > 0)
    segs = {}
    pts = {}

    def pt(a, b):
        t = s[a] / (s[a] - s[b])
        q = V[a] + t * (V[b] - V[a])
        key = tuple(np.round(q * 2e4).astype(np.int64))      # position key: glTF splits vertices along UV seams
        if key not in pts:
            pts[key] = q
        return key
    adj = {}
    for f in F[cross]:
        keys = []
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            if (s[a] < 0) != (s[b] < 0) and s[a] != s[b]:
                keys.append(pt(a, b))
        if len(keys) == 2 and keys[0] != keys[1]:            # a sliver triangle can land both points on one key
            if keys[1] not in adj.setdefault(keys[0], []):
                adj[keys[0]].append(keys[1])
            if keys[0] not in adj.setdefault(keys[1], []):
                adj[keys[1]].append(keys[0])
    seen, loops = set(), []
    for k0 in adj:
        if k0 in seen:
            continue
        chain, cur, prev = [k0], k0, None
        seen.add(k0)
        closed = False
        while True:
            nxt = [q for q in adj[cur] if q != prev]
            if not nxt:
                break
            q = nxt[0]
            if q == k0:
                closed = True
                break
            if q in seen:
                break
            chain.append(q)
            seen.add(q)
            prev, cur = cur, q
        if closed and len(chain) > 8:
            loops.append(np.array([pts[k] for k in chain]))
    best, bd = None, 1e18
    ref = np.asarray(prefer if prefer is not None else c, float)
    for L in loops:
        per = float(np.linalg.norm(L - np.roll(L, 1, axis=0), axis=1).sum())
        if not (0.3 * 2 * np.pi * rho < per < 1.9 * 2 * np.pi * rho):
            continue
        d = float(np.linalg.norm(L.mean(0) - ref))
        if d > 1.5 * rho:                                    # a section of some other limb, not this joint
            continue
        if d < bd:
            best, bd = L, d
    return best


def hot_loops(src, s, w=None, log=config.log, min_hot=0.4, max_loops=14):
    """Where the edge loops go: rig joints (hinges, shoulders, hips) kept only where the deformation analysis
    says the skin works hard, and slid along the limb to the strain maximum. Each loop is {c, n, rho, pts, hot,
    label}; ``pts`` is the real cross-section of the source, so the ring follows the model, not an ideal circle."""
    arm = rig.find_armature(src)
    if arm is None:
        log("intent: hot-spot loops need a rig (none found)")
        return []
    if w is None:
        w = build_map(src, s, log, shape=False)
    V, F = detail.world_arrays(src)
    F = np.asarray(F, int)
    base = joint_loops(src, arm, log=lambda *a: None)
    # ball joints: a ring on the limb just below the joint, perpendicular to the limb
    mw = arm.matrix_world
    gidx = {vg.name: vg.index for vg in src.vertex_groups}
    Wb = {}
    for v in src.data.vertices:
        for g in v.groups:
            if g.weight > 0.5:
                Wb.setdefault(g.group, []).append(v.index)
    for b in arm.data.bones:
        low = _bn(b.name)
        kind = next((k for k, pat in _BALL_KINDS if _re.search(pat, low)), None)
        if kind is None or _helper(low) or b.parent is None:
            continue
        c0 = np.array(mw @ b.head_local)
        dc = np.array(mw @ b.tail_local) - c0
        if np.linalg.norm(dc) < 1e-6:
            continue
        ln = _limb_len(b, mw)
        kids = [k for k in b.children if not _helper(k.name)]
        if kids:                                             # aim at the next joint, not along a made-up tail
            far = max(kids, key=lambda k: np.linalg.norm(np.array(mw @ k.head_local) - c0))
            dk = np.array(mw @ far.head_local) - c0
            if np.linalg.norm(dk) > 1e-5:
                dc = dk
        ids = _own_ids(b, Wb, gidx)
        if len(ids) < 20:
            continue
        n = dc / np.linalg.norm(dc)
        P = V[np.array(ids)]
        ax = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]   # the limb's own long axis, from its skin
        if abs(float(ax @ n)) > 0.7:                         # trust it over the bone when they roughly agree
            n = ax if ax @ n > 0 else -ax
        d = P - c0
        t = d @ n
        near = (t > 0.15 * ln) & (t < 0.45 * ln)
        if near.sum() < 10:
            continue
        cen = P[near].mean(0)
        c1 = c0 + n * 0.3 * ln
        c1 = c1 + (cen - c1) - ((cen - c1) @ n) * n          # centre of the limb itself at that height
        d1 = P[near] - c1
        rho = float(np.percentile(np.linalg.norm(d1 - (d1 @ n)[:, None] * n, axis=1), 90))
        base.append(dict(c=c1, n=n, rho=rho, label="%s %s" % (kind, b.name)))
    out = []
    for L in base:
        c, n, rho = np.asarray(L["c"], float), np.asarray(L["n"], float), L["rho"]
        d = V - c
        t = d @ n
        a = np.linalg.norm(d - t[:, None] * n, axis=1)
        tube = (a < 1.6 * rho) & (np.abs(t) < 0.9 * rho)
        hot = float(w[tube].max()) if (w is not None and tube.any()) else 0.0
        if hot < (0.25 if L["label"].split()[0] in ("shoulder", "hip") else min_hot):   # ball joints spread their strain wider
            continue
        # slide to the strain-weighted centre along the axis (a bit, not off the joint)
        ww = w[tube]
        shift = float((t[tube] * ww).sum() / max(ww.sum(), 1e-9))
        shift = max(-0.5 * rho, min(0.5 * rho, shift))
        c2 = c + n * shift
        pts = section_loop(V, F, c2, n, rho, prefer=c2)
        if pts is None:
            log("intent: no clean ring at %s, skipped" % L["label"])
            continue
        cm = pts.mean(0)
        rho = float(np.linalg.norm(pts - cm, axis=1).mean())  # the ring's own size from here on
        out.append(dict(c=cm, n=n, rho=rho, pts=pts, hot=hot, label=L["label"]))
    out.sort(key=lambda q: -q["hot"])
    out = out[:max_loops]
    for q in out:
        log("intent: hot-spot loop %s hot %.2f radius %.3f (%d points)" % (q["label"], q["hot"], q["rho"], len(q["pts"])))
    return out
