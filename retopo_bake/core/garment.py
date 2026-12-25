"""Fit clothing to a rigged character.

A garment (one mesh or several pieces) gets skin weights for the character's skeleton in three layers:

1. Body copy   - every garment vertex takes the weights of the nearest point on the body, then the weights are
                 smoothed across the cloth so there are no jumps (sleeves follow the arms, a bodice the spine).
2. Skirt       - cloth that hangs round BOTH legs (a skirt, a robe, a long coat) must not split and follow each leg
                 like trousers. There the weights are rebuilt: part pelvis, part legs, the two legs blended across the
                 width, thigh blending to calf down the length. ``leg_pull`` says how much the legs carry the cloth.
3. Follow      - any part can be told to follow one bone, fully or partly: vertex groups named "RB Follow: <bone>"
                 (made with the Follow Bone button from a selection). They win over the two layers above and fade
                 out softly at their edge. Good for collars, shoulder pieces, cuffs, belts, hanging ornaments.
"""
import re

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import config, rig

FOLLOW = "RB Follow: "

_THIGH = re.compile(r"thigh|upleg|upper_leg|upperleg")
_CALF = re.compile(r"calf|shin|lowerleg|lower_leg|(left|right)leg$|^[lr][._]?leg$|leg[._][lr]$")
_ARM = re.compile(r"upperarm|upper_arm|(left|right)arm$|^arm[._]|shoulder|clavicle")


def _bn(name):
    return re.sub(r"^mixamorig\d*[:_]?", "", name.lower().split(":")[-1])


def _main(b):
    while b.parent is not None and "twist" in b.name.lower():
        b = b.parent
    return b


def _subtree(b):
    out, st = [], [b]
    while st:
        c = st.pop()
        out.append(c.name)
        st += list(c.children)
    return out


def skeleton_info(arm):
    """Leg / pelvis / arm bones of a humanoid rig by name, or None when it has no recognisable pair of legs."""
    mw = arm.matrix_world
    thighs = [b for b in arm.data.bones if _THIGH.search(_bn(b.name)) and "twist" not in b.name.lower()
              and not (b.parent is not None and _THIGH.search(_bn(_main(b.parent).name)))]
    if len(thighs) < 2:
        return None
    thighs = sorted(thighs, key=lambda b: (mw @ b.head_local).x)[:1] + sorted(thighs, key=lambda b: (mw @ b.head_local).x)[-1:]
    legs = []
    for t in thighs:
        calf = next((c for c in t.children_recursive if _CALF.search(_bn(c.name)) and "twist" not in c.name.lower()), None)
        if calf is None:
            return None
        foot = next((c for c in calf.children if "twist" not in c.name.lower()), None)
        hip = np.array(mw @ t.head_local)
        knee = np.array(mw @ calf.head_local)
        ankle = np.array(mw @ foot.head_local) if foot is not None else knee + (knee - hip)
        legs.append(dict(thigh=t.name, calf=calf.name, hip=hip, knee=knee, ankle=ankle, chain=_subtree(t)))
    pelvis = _main(thighs[0].parent).name if thighs[0].parent is not None else None
    arms = []
    for b in arm.data.bones:
        if _ARM.search(_bn(b.name)) and not (b.parent is not None and _ARM.search(_bn(_main(b.parent).name))):
            arms += _subtree(b)
    return dict(legs=legs, pelvis=pelvis, arms=set(arms))


_HAND = re.compile(r"hand")
_UPARM = re.compile(r"upperarm|upper_arm|(left|right)arm$|^arm[._]")


def _arm_lines(arm):
    """Per side (-1, +1): the arm's bone line as x-sorted points [(x, y, z)] from the shoulder to the wrist."""
    mw = arm.matrix_world
    ups = [b for b in arm.data.bones if _UPARM.search(_bn(b.name)) and "twist" not in b.name.lower()
           and not (b.parent is not None and _UPARM.search(_bn(_main(b.parent).name)))]
    out = {}
    for u in ups:
        pts = [np.array(mw @ u.head_local)]
        c = u
        for _ in range(2):                                   # forearm, hand
            kids = [k for k in c.children if "twist" not in k.name.lower()]
            if not kids:
                break
            c = max(kids, key=lambda k: len(k.children_recursive))
            pts.append(np.array(mw @ c.head_local))
        if len(pts) == 3:
            out[1 if pts[-1][0] > pts[0][0] else -1] = np.array(pts)
    return out if len(out) == 2 else None


def auto_align(ob, body, arm, bend=True, log=config.log):
    """Scale and place a garment on the character. Generated clothing comes normalised to its own size (a coat
    filling the same box as the whole body), so it has to be brought to the body before any weights make sense.

    For a sleeved garment in a T or A pose: cuff-to-cuff becomes wrist-to-wrist (the scale), the torso is centred on
    the body's torso, and the sleeve roots go to the arms' height. With ``bend`` the sleeves are then bent to run
    along the arm bones (arms rarely point exactly where a generated garment's sleeves do). Without sleeves the
    garment is only centred. Changes the object's transform and, when bending, its vertices. Returns a report."""
    from mathutils import Matrix
    P = np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])
    B = np.array([tuple(body.matrix_world @ v.co) for v in body.data.vertices])
    cx_b = float((B[:, 0].min() + B[:, 0].max()) / 2)
    cx_g = float((P[:, 0].min() + P[:, 0].max()) / 2)
    width = float(P[:, 0].max() - P[:, 0].min())
    height = float(P[:, 2].max() - P[:, 2].min())
    rep = dict(object=ob.name, scale=1.0, sleeves=False, bent_mm=0.0)
    lines = _arm_lines(arm)

    def slab(Q, x, half):
        m = np.abs(Q[:, 0] - x) < half
        if m.sum() < 8:
            return None
        return ((Q[m, 1].min() + Q[m, 1].max()) / 2, (Q[m, 2].min() + Q[m, 2].max()) / 2, Q[m, 2].max() - Q[m, 2].min())

    sleeves = None
    if lines is not None and width > 1.3 * (P[:, 1].max() - P[:, 1].min()):
        # where the sleeves start: going inward from a cuff, the first place the cross-section gets tall (the body)
        fr = np.linspace(0.97, 0.3, 40)
        root = {}
        for side in (-1, 1):
            last = None
            for f in fr:
                sl = slab(P, cx_g + side * f * width / 2, 0.01 * width)
                if sl is None:
                    continue
                if sl[2] > 0.2 * height:
                    break
                last = f
            if last is not None and last < 0.9:
                root[side] = last
        if len(root) == 2:
            sleeves = root
    if sleeves is None:
        ob.matrix_world = Matrix.Translation((cx_b - cx_g, 0, 0)) @ ob.matrix_world
        log("garment: %s has no sleeves to fit by; centred only" % ob.name)
        return rep
    wrist_span = lines[1][-1][0] - lines[-1][-1][0]
    sc = wrist_span / max(width, 1e-6)

    def arm_at(side, x):
        L = lines[side]
        xs = L[:, 0] * side
        return np.array([np.interp(x * side, xs, L[:, 1]), np.interp(x * side, xs, L[:, 2])])

    # torso depth: middle of the garment's chest against the middle of the body's chest
    chest_b = float(np.mean([lines[-1][0][2], lines[1][0][2]])) - 0.05 * (B[:, 2].max() - B[:, 2].min())
    mb = (np.abs(B[:, 2] - chest_b) < 0.02) & (np.abs(B[:, 0] - cx_b) < 0.25 * abs(lines[1][0][0] - lines[-1][0][0]) + 0.03)
    rootz_g = np.mean([slab(P, cx_g + s_ * sleeves[s_] * width / 2, 0.01 * width)[1] for s_ in (-1, 1)])
    mg = (np.abs(P[:, 2] - (rootz_g - 0.05 * height)) < 0.03 * height) & (np.abs(P[:, 0] - cx_g) < 0.08 * width)
    cy_b = float((B[mb, 1].min() + B[mb, 1].max()) / 2) if mb.any() else 0.0
    cy_g = float((P[mg, 1].min() + P[mg, 1].max()) / 2) if mg.any() else float(np.median(P[:, 1]))
    # height: the sleeve roots on the arm line
    rz = []
    for s_ in (-1, 1):
        xg = cx_g + s_ * sleeves[s_] * width / 2
        rz.append(arm_at(s_, cx_b + sc * (xg - cx_g))[1] - sc * slab(P, xg, 0.01 * width)[1])
    T = Matrix.Translation((cx_b, cy_b, float(np.mean(rz)))) @ Matrix.Scale(sc, 4) @ Matrix.Translation((-cx_g, -cy_g, 0.0))
    ob.matrix_world = T @ ob.matrix_world
    rep.update(scale=float(sc), sleeves=True)
    log("garment: %s scaled x%.3f; cuffs at the wrists, torso centred on the body" % (ob.name, sc))
    if bend:
        P = np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])
        w2 = float(P[:, 0].max() - P[:, 0].min())
        cx = float((P[:, 0].min() + P[:, 0].max()) / 2)
        D = np.zeros((len(P), 2))
        for s_ in (-1, 1):
            fs = np.linspace(sleeves[s_], 0.99, 14)
            xs, off = [], []
            for f in fs:
                x = cx + s_ * f * w2 / 2
                sl = slab(P, x, 0.012 * w2)
                if sl is None:
                    continue
                xs.append(abs(x - cx))
                off.append(arm_at(s_, x) - np.array(sl[:2]))
            if len(xs) < 3:
                continue
            xs, off = np.array(xs), np.array(off)
            m = (P[:, 0] - cx) * s_ > xs[0] - 0.03
            ax = np.abs(P[m, 0] - cx)
            ramp = _sstep((ax - (xs[0] - 0.03)) / 0.06)
            D[m, 0] = np.interp(ax, xs, off[:, 0]) * ramp
            D[m, 1] = np.interp(ax, xs, off[:, 1]) * ramp
        if np.abs(D).max() > 1e-5:
            inv = ob.matrix_world.inverted()
            for v in ob.data.vertices:
                d = D[v.index]
                if d[0] or d[1]:
                    p = P[v.index]
                    v.co = inv @ Vector((p[0], p[1] + d[0], p[2] + d[1]))
            ob.data.update()
            rep["bent_mm"] = float(np.linalg.norm(D, axis=1).max() * 1000)
            log("garment: sleeves bent to the arms (up to %.0f mm at the cuffs)" % rep["bent_mm"])
    return rep


def _weld(P, tol=1e-5):
    """Vertices at the same place (UV seams split them) act as one for smoothing: (group id per vertex, count)."""
    key = np.round(P / tol).astype(np.int64)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel(), int(inv.max()) + 1


def _smooth(W, E, gid, ng, iters, keep=None):
    """Laplacian smoothing of per-vertex rows of W over the welded edge graph. ``keep`` = rows that stay fixed."""
    if iters <= 0 or len(E) == 0:
        return W
    a, b = gid[E[:, 0]], gid[E[:, 1]]
    ok = a != b
    a, b = a[ok], b[ok]
    deg = np.zeros(ng)
    np.add.at(deg, a, 1.0)
    np.add.at(deg, b, 1.0)
    deg = np.maximum(deg, 1.0)[:, None]
    cnt = np.zeros(ng)
    np.add.at(cnt, gid, 1.0)
    G = np.zeros((ng, W.shape[1]), np.float32)
    np.add.at(G, gid, W)
    G /= np.maximum(cnt, 1.0)[:, None]
    fixed = None
    if keep is not None:
        fixed = np.zeros(ng, bool)
        fixed[gid[keep]] = True
        G0 = G.copy()
    for _ in range(iters):
        S = np.zeros_like(G)
        np.add.at(S, a, G[b])
        np.add.at(S, b, G[a])
        G = 0.5 * G + 0.5 * S / deg
        if fixed is not None:
            G[fixed] = G0[fixed]
    return G[gid]


def _sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _leg_xy(leg, z):
    """Leg centre line (x, y) at heights z, following hip -> knee -> ankle."""
    hip, knee, ankle = leg["hip"], leg["knee"], leg["ankle"]
    out = np.empty((len(z), 2))
    up = z >= knee[2]
    t = np.clip((hip[2] - z) / max(hip[2] - knee[2], 1e-6), 0, 1)
    out[up] = hip[:2] + (knee[:2] - hip[:2]) * t[up, None]
    t2 = np.clip((knee[2] - z) / max(knee[2] - ankle[2], 1e-6), 0, 1)
    out[~up] = knee[:2] + (ankle[:2] - knee[:2]) * t2[~up, None]
    return out


def find_skirt(P, T, gid, info, slices=28):
    """Per vertex: does the cloth at this height hang round both legs (one connected band spanning them)?"""
    L, R = info["legs"]
    hipz = float((L["hip"][2] + R["hip"][2]) / 2)
    lowz = float(min(L["ankle"][2], R["ankle"][2]))
    zs = np.linspace(lowz + 0.01, hipz - 0.01, slices)
    span = np.zeros(slices, bool)
    Tg = gid[T]
    z = P[:, 2]
    zmin, zmax = z[T].min(1), z[T].max(1)
    for k, zk in enumerate(zs):
        tri = np.nonzero((zmin < zk) & (zmax > zk))[0]
        if len(tri) < 6:
            continue
        # triangles that cross the height, joined where they share a welded vertex
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for t in tri:
            g = Tg[t]
            r0 = find(int(g[0]))
            for q in g[1:]:
                parent[find(int(q))] = r0
        comps = {}
        for t in tri:
            comps.setdefault(find(int(Tg[t][0])), []).append(t)
        cl, cr = _leg_xy(L, np.array([zk]))[0], _leg_xy(R, np.array([zk]))[0]
        for ts in comps.values():
            x = P[T[ts].ravel(), 0]
            if x.min() < min(cl[0], cr[0]) and x.max() > max(cl[0], cr[0]):
                span[k] = True
                break
    near = np.abs(z[:, None] - zs[None, :]).argmin(1)
    return span[near] & (z < hipz), hipz


def fit(garments, body, arm, skirt="AUTO", leg_pull=0.6, smooth=4, max_influences=4, log=config.log):
    """Weight every mesh in ``garments`` to ``arm`` from ``body`` (see the module text). Returns a report per piece."""
    info = skeleton_info(arm)
    bones = [b.name for b in arm.data.bones if b.use_deform]
    bidx = {n: i for i, n in enumerate(bones)}
    out = []
    for ob in garments:
        if ob.type != "MESH" or ob is body:
            continue
        me = ob.data
        follow = {}
        for vg in ob.vertex_groups:                            # read the Follow groups before the weights are rebuilt
            if vg.name.startswith(FOLLOW) and vg.name[len(FOLLOW):] in bidx:
                r = np.zeros(len(me.vertices), np.float32)
                for v in me.vertices:
                    for g in v.groups:
                        if g.group == vg.index:
                            r[v.index] = g.weight
                follow[vg.name[len(FOLLOW):]] = r
        rig.transfer_weights(body, ob, arm, 8, lambda *a: None)
        n = len(me.vertices)
        W = np.zeros((n, len(bones)), np.float32)
        g2b = {vg.index: bidx[vg.name] for vg in ob.vertex_groups if vg.name in bidx}
        for v in me.vertices:
            for g in v.groups:
                j = g2b.get(g.group)
                if j is not None:
                    W[v.index, j] = g.weight
        mw = ob.matrix_world
        P = np.array([tuple(mw @ v.co) for v in me.vertices])
        E = np.array([tuple(e.vertices) for e in me.edges], int).reshape(-1, 2)
        me.calc_loop_triangles()
        T = np.array([tuple(t.vertices) for t in me.loop_triangles], int).reshape(-1, 3)
        gid, ng = _weld(P)
        W = _smooth(W, E, gid, ng, smooth)
        rep = dict(object=ob.name, vertices=n, skirt=0, follow={})
        if info is not None and skirt != "OFF" and len(T):
            S, hipz = find_skirt(P, T, gid, info)
            if skirt == "ON":
                S = P[:, 2] < hipz
            arm_w = W[:, [bidx[b] for b in info["arms"] if b in bidx]].sum(1) if info["arms"] else np.zeros(n)
            S &= arm_w < 0.5                                   # a sleeve hanging below the hips is still a sleeve
            if S.any() and info["pelvis"] in bidx:
                Lg, Rg = info["legs"]
                z = P[:, 2]
                cl, cr = _leg_xy(Lg, z), _leg_xy(Rg, z)
                dl = np.linalg.norm(P[:, :2] - cl, axis=1)
                dr = np.linalg.norm(P[:, :2] - cr, axis=1)
                bl = dr / np.maximum(dl + dr, 1e-9)
                bl = _sstep((bl - 0.25) / 0.5)                 # clearly one leg's side beyond a quarter of the way
                tgt = np.zeros_like(W)
                tgt[:, bidx[info["pelvis"]]] = 1.0 - leg_pull
                for leg, bs in ((Lg, bl), (Rg, 1.0 - bl)):
                    tk = _sstep((leg["knee"][2] + 0.06 - z) / 0.12)
                    tgt[:, bidx[leg["thigh"]]] += leg_pull * bs * (1 - tk)
                    tgt[:, bidx[leg["calf"]]] += leg_pull * bs * tk
                ramp = (_sstep((hipz + 0.02 - z) / 0.10) * S)[:, None].astype(np.float32)
                W = W * (1 - ramp) + tgt * ramp
                W = _smooth(W, E, gid, ng, 2)
                rep["skirt"] = int(S.sum())
        for bone, r in follow.items():
            core = r > 0.999
            r = _smooth(r[:, None], E, gid, ng, 3, keep=np.nonzero(core)[0] if core.any() else None)[:, 0]
            r = np.clip(np.maximum(r, np.where(core, 1.0, 0.0)), 0, 1)[:, None]
            W = W * (1 - r)
            W[:, bidx[bone]] += r[:, 0]
            rep["follow"][bone] = int((r[:, 0] > 0.01).sum())
        # strongest few, normalised
        if W.shape[1] > max_influences:
            cut = np.partition(W, -max_influences, axis=1)[:, -max_influences][:, None]
            W = np.where(W >= cut, W, 0.0)
        tot = W.sum(1, keepdims=True)
        none = int((tot[:, 0] < 1e-6).sum())
        W = W / np.maximum(tot, 1e-9)
        for vg in list(ob.vertex_groups):
            if vg.name in bidx:
                ob.vertex_groups.remove(vg)
        for j, name in enumerate(bones):
            idx = np.nonzero(W[:, j] > 1e-3)[0]
            if not len(idx):
                continue
            vg = ob.vertex_groups.new(name=name)
            for i in idx:
                vg.add([int(i)], float(W[i, j]), "REPLACE")
        rep["unweighted"] = none
        log("garment: %s weighted to %s (%d vertices; skirt %d; follow %s; %d without weights)" % (
            ob.name, arm.name, n, rep["skirt"], rep["follow"] or "none", none))
        out.append(rep)
    return out


def set_follow(ob, bone, amount=1.0, verts=None):
    """Mark vertices (default: all) of a garment to follow ``bone`` by ``amount`` at the next fit."""
    vg = ob.vertex_groups.get(FOLLOW + bone) or ob.vertex_groups.new(name=FOLLOW + bone)
    idx = list(range(len(ob.data.vertices))) if verts is None else [int(i) for i in verts]
    for other in ob.vertex_groups:                             # a vertex follows one bone at a time
        if other.name.startswith(FOLLOW) and other is not vg:
            other.remove(idx)
    vg.add(idx, float(amount), "REPLACE")
    return len(idx)


def clear_follow(ob):
    k = 0
    for vg in list(ob.vertex_groups):
        if vg.name.startswith(FOLLOW):
            ob.vertex_groups.remove(vg)
            k += 1
    return k


def poke_through(garments, body, depth=0.003):
    """How much of the body pokes out through the clothes right now (current pose): body vertices that lie outside
    a garment surface they were under, by more than ``depth``. Returns (count, worst metres) summed over pieces."""
    dg = bpy.context.evaluated_depsgraph_get()
    be = body.evaluated_get(dg)
    bm_ = be.to_mesh()
    B = [body.matrix_world @ v.co for v in bm_.vertices]
    BN = [(body.matrix_world.to_3x3() @ v.normal).normalized() for v in bm_.vertices]
    be.to_mesh_clear()
    count, worst = 0, 0.0
    for ob in garments:
        ge = ob.evaluated_get(dg)
        gm = ge.to_mesh()
        tree = BVHTree.FromPolygons([tuple(ob.matrix_world @ v.co) for v in gm.vertices], [tuple(p.vertices) for p in gm.polygons])
        ge.to_mesh_clear()
        for p, nrm in zip(B, BN):
            hit = tree.find_nearest(p, 0.05)
            if hit[0] is None:
                continue
            # the cloth should be outside the skin: its nearest point lies along the skin's outward normal
            d = (hit[0] - p).dot(nrm)
            if d < -depth and hit[1].dot(nrm) > 0.3:
                count += 1
                worst = max(worst, -d)
    return count, worst
