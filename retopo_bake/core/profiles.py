"""What is this model, and what is the best way to make it game-ready?

``detect`` looks at a mesh (and at what is around it in the scene) and names it one of five kinds. ``recommend``
turns a kind and a detail level into the full set of settings, the quad budget included. The panel shows only the
answer; every individual option stays available under Advanced.

Kinds, most demanding first:
    CHAR_RIG   a rigged character                (edge flow, joint loops, density from how the rig bends)
    CHAR       a character with no rig yet       (same, from an estimated skeleton)
    CLOTHING   a garment                         (thin shell: outer skin, borders kept, thickness added back)
    ACCESSORY  a small item worn or carried      (few quads, fast)
    PROP       anything else                     (fast, quad budget from how intricate the shape is)
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import config, rig

KINDS = [
    ("CHAR_RIG", "Character (rigged)", "A character skinned to an armature: edge flow for animation, loops at the joints"),
    ("CHAR", "Character (no rig)", "A standing human-like figure without a rig: edge flow from an estimated skeleton"),
    ("CLOTHING", "Clothing", "A garment: a thin shell worn over a body"),
    ("ACCESSORY", "Accessory", "A small item worn or carried: belt, pouch, hat, jewellery, weapon"),
    ("PROP", "Prop", "Furniture, tools, scenery and everything else"),
]
LABEL = {k: n for k, n, _d in KINDS}
LEVELS = [("LOW", "Light", "Fewer polygons: background characters, mobile, distant props"),
          ("STANDARD", "Standard", "The recommended budget for a main game asset"),
          ("HIGH", "High", "Close-ups and hero assets: about twice the polygons, larger textures")]
_SCALE = {"LOW": 0.55, "STANDARD": 1.0, "HIGH": 1.8}
_BASE = {"CHAR_RIG": 12000, "CHAR": 12000, "CLOTHING": 7000, "ACCESSORY": 2000}
_RES = {"CHAR_RIG": ("2048", "4096", "4096"), "CHAR": ("2048", "4096", "4096"), "CLOTHING": ("2048", "2048", "4096"),
        "ACCESSORY": ("1024", "1024", "2048"), "PROP": ("1024", "2048", "4096")}


def _arrays(ob):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float64)
    me.vertices.foreach_get("co", co)
    V = co.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    V = V @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    return V, t.reshape(-1, 3)


def _ext(P, axis):
    return float(P[:, axis].max() - P[:, axis].min()) if len(P) else 0.0


def _humanoid(V):
    """Standing figure: two separate legs low down and a narrow head on top."""
    lo, hi = V.min(0), V.max(0)
    H = hi[2] - lo[2]
    if H < 1e-6 or H < 0.8 * max(hi[0] - lo[0], hi[1] - lo[1]) * 0.9:
        return False
    z = (V[:, 2] - lo[2]) / H
    legs = V[(z > 0.08) & (z < 0.30)]
    head = V[z > 0.93]
    if len(legs) < 50 or len(head) < 20:
        return False
    hist, _e = np.histogram(legs[:, 0], bins=24)
    occ = hist > 0.002 * len(legs)
    mid = occ[8:16]
    gap = (not mid.all()) and occ[:8].any() and occ[16:].any()
    narrow = _ext(head, 0) < 0.22 * H and _ext(head, 1) < 0.25 * H
    return bool(gap and narrow)


def _figure(V):
    """A person seen from the head down, whatever hides the legs (a skirt, a long coat, a robe): a small head centred
    on top, a body below that is wider than it is deep and clearly wider than the head."""
    lo, hi = V.min(0), V.max(0)
    H = hi[2] - lo[2]
    if H < 1e-6 or H < 0.9 * max(hi[0] - lo[0], hi[1] - lo[1]):
        return False
    z = (V[:, 2] - lo[2]) / H
    head, sh, waist = V[z > 0.90], V[(z > 0.72) & (z < 0.86)], V[(z > 0.35) & (z < 0.55)]
    if len(head) < 20 or len(sh) < 50 or len(waist) < 50:
        return False
    hw, hd = _ext(head, 0) / H, _ext(head, 1) / H
    off = abs(float(head[:, 0].mean()) - float(np.median(V[:, 0]))) / H
    return bool(0.06 <= hw <= 0.14 and 0.08 <= hd <= 0.17 and off <= 0.03
                and _ext(sh, 0) >= 1.45 * _ext(sh, 1) and _ext(waist, 0) >= 1.8 * hw * H)


def _thin_and_hollow(V, T, samples=320):
    """(share of the surface that is a thin wall, is the middle an empty space enclosed by the mesh?)"""
    if len(T) == 0 or len(T) > 600000:
        return 0.0, False
    tree = BVHTree.FromPolygons([tuple(p) for p in V.tolist()], [tuple(t) for t in T.tolist()])
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    idx = np.linspace(0, len(T) - 1, min(samples, len(T))).astype(int)
    a, b, c = V[T[idx, 0]], V[T[idx, 1]], V[T[idx, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    cen, n = ((a + b + c) / 3)[ok], (n[ok] / ln[ok, None])
    thin = 0
    for p, d in zip(cen, n):
        h = tree.ray_cast(Vector(p - d * 1e-4 * diag), Vector(-d), 0.02 * diag)
        if h[0] is not None:
            thin += 1
    frac = thin / max(len(cen), 1)
    # hollow: a point on the model's axis at chest / mid height is outside the surface yet walled in all round
    lo, hi = V.min(0), V.max(0)
    hollow = 0
    for fz in (0.45, 0.6, 0.72):
        z = lo[2] + fz * (hi[2] - lo[2])
        slab = V[np.abs(V[:, 2] - z) < 0.03 * (hi[2] - lo[2])]
        if len(slab) < 10:
            continue
        p = Vector(((slab[:, 0].min() + slab[:, 0].max()) / 2, (slab[:, 1].min() + slab[:, 1].max()) / 2, z))
        hits, inside = 0, 0
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
            h = tree.ray_cast(p, Vector(d))
            if h[0] is not None:
                hits += 1
                if h[1].dot(Vector(d)) > 0:                    # we see the back of the wall: we are inside the solid
                    inside += 1
        if hits >= 3 and inside <= 1:                          # three sides: a coat open down the front still counts
            hollow += 1
    return frac, hollow >= 2


def _sleeves(V):
    lo, hi = V.min(0), V.max(0)
    z = (V[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9)
    up, waist = V[(z > 0.68) & (z < 0.93)], V[(z > 0.35) & (z < 0.55)]
    return len(up) > 20 and len(waist) > 20 and _ext(up, 0) > 1.6 * _ext(waist, 0)


def _mirror_x(V):
    """Share of sampled vertices that have a mirror partner across the model's middle (x)."""
    lo, hi = V.min(0), V.max(0)
    cx = (lo[0] + hi[0]) / 2
    tol = 0.012 * float(np.linalg.norm(hi - lo))
    idx = np.linspace(0, len(V) - 1, min(1500, len(V))).astype(int)
    step = max(1, len(V) // 60000)
    S = V[::step]
    kd = KDTree(len(S))
    for i, p in enumerate(S):
        kd.insert(tuple(p), i)
    kd.balance()
    ok = sum(1 for i in idx if kd.find((2 * cx - V[i, 0], V[i, 1], V[i, 2]))[2] < tol)
    return ok / max(len(idx), 1)


def _weight_cover(ob, arm):
    """Which body parts the mesh is skinned to, from bone names: set of 'head', 'hand', 'foot'."""
    used = set()
    names = {vg.index: vg.name.lower() for vg in ob.vertex_groups if vg.name in arm.data.bones}
    cnt = {}
    for v in ob.data.vertices:
        for g in v.groups:
            if g.weight > 0.3 and g.group in names:
                cnt[g.group] = cnt.get(g.group, 0) + 1
    for gi, c in cnt.items():
        if c < 8:
            continue
        nm = names[gi]
        for key in ("head", "hand", "foot"):
            if key in nm:
                used.add(key)
    return used


def _character_near(ob, scene):
    """A rigged character in the scene whose box this object sits inside (clothes and accessories are modelled on
    their wearer). Returns (character object, this object's size / the character's height) or (None, 0)."""
    if scene is None:
        return None, 0.0
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    cen = sum(bb, Vector()) / 8
    size = max((a - b).length for a in bb for b in bb)
    best, ratio = (None, 0.0), 0.0
    for o in scene.objects:
        if o is ob or o.type != "MESH" or rig.find_armature(o) is None or o.get(config.SOURCE_KEY):
            continue
        ob_ = [o.matrix_world @ Vector(c) for c in o.bound_box]
        lo = Vector((min(p.x for p in ob_), min(p.y for p in ob_), min(p.z for p in ob_)))
        hi = Vector((max(p.x for p in ob_), max(p.y for p in ob_), max(p.z for p in ob_)))
        pad = 0.15 * (hi - lo).length
        if all(lo[i] - pad <= cen[i] <= hi[i] + pad for i in range(3)) and len(o.data.vertices) > best[1]:
            best = (o, len(o.data.vertices))
            ratio = size / max(hi.z - lo.z, 1e-9)
    return (best[0], ratio) if best[0] is not None else (None, 0.0)


def _short(name, n=22):
    return name if len(name) <= n else name[:n - 1] + "..."


def detect(ob, scene=None):
    """{'kind', 'why', 'facts'} for a mesh object."""
    V, T = _arrays(ob)
    facts = dict(tris=int(len(T)), verts=int(len(V)))
    try:
        n = len(ob.data.polygons)
        facts["quad_share"] = (sum(1 for p in ob.data.polygons if len(p.vertices) == 4) / n) if n else 0.0
    except Exception:
        facts["quad_share"] = 0.0
    if len(V) < 8 or len(T) < 4:
        return dict(kind="PROP", why="almost no geometry", facts=facts)
    arm = rig.find_armature(ob)
    lo, hi = V.min(0), V.max(0)
    diag = float(np.linalg.norm(hi - lo))
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    facts.update(area=area, diag=diag, intricacy=area / max(diag * diag, 1e-12), mirror_x=_mirror_x(V), rigged=arm is not None)
    if arm is not None:
        from . import rig as _rig
        facts["rig_off"] = _rig.misaligned(ob, arm)
    thin, hollow = _thin_and_hollow(V, T)
    facts.update(thin=thin, hollow=hollow)
    try:
        from . import symmetry
        facts["mirror_err"] = symmetry.mirror_error(V, T, symmetry.centre_plane(V, 0), samples=1500)
    except Exception:
        pass
    if arm is not None:
        cover = _weight_cover(ob, arm)
        facts["cover"] = sorted(cover)
        if "head" in cover and "hand" in cover and "foot" in cover and not (thin > 0.6 and hollow):
            return dict(kind="CHAR_RIG", why="skinned to %s from head to hands to feet" % _short(arm.name), facts=facts)
        ah = max(((arm.matrix_world @ b_.head_local).z for b_ in arm.data.bones), default=1.0) - \
            min(((arm.matrix_world @ b_.head_local).z for b_ in arm.data.bones), default=0.0)
        if diag > 0.4 * max(ah, 1e-6):
            return dict(kind="CLOTHING", why="skinned to %s but covers only part of the body" % _short(arm.name), facts=facts)
        return dict(kind="ACCESSORY", why="a small piece skinned to %s" % _short(arm.name), facts=facts)
    if _humanoid(V) and not (thin > 0.6 and hollow):
        return dict(kind="CHAR", why="a standing figure with two legs and a head, no rig", facts=facts)
    if _figure(V) and not (thin > 0.6 and hollow):
        return dict(kind="CHAR", why="a standing figure: a head on shoulders, legs hidden by clothing, no rig", facts=facts)
    who, ratio = _character_near(ob, scene)
    if who is not None:
        if ratio > 0.4 or (thin > 0.5 and hollow and ratio > 0.25):
            if thin > 0.35 or _sleeves(V):
                return dict(kind="CLOTHING", why="sits on %s and covers a good part of it" % _short(who.name), facts=facts)
            return dict(kind="PROP", why="overlaps %s but is not thin like cloth" % _short(who.name), facts=facts)
        return dict(kind="ACCESSORY", why="a small item on %s" % _short(who.name), facts=facts)
    if thin > 0.35 and hollow and (_sleeves(V) or hi[2] - lo[2] > 0.5 * diag):
        return dict(kind="CLOTHING", why="a thin hollow shell%s" % (" with sleeves" if _sleeves(V) else ""), facts=facts)
    ext = hi - lo
    z = (V[:, 2] - lo[2]) / max(ext[2], 1e-9)
    waist = V[(z > 0.35) & (z < 0.55)]
    if (thin > 0.3 and _sleeves(V) and len(waist) > 20 and _ext(waist, 0) > 0.15 * ext[2]
            and _ext(waist, 1) > 0.1 * ext[2]):
        return dict(kind="CLOTHING", why="shaped like a sleeved garment: a body with two sleeves and thin edges", facts=facts)
    return dict(kind="PROP", why="no rig, not a figure, not a garment", facts=facts)


def budget(kind, level, facts):
    """Recommended quad count."""
    if kind == "PROP":
        base = float(np.clip(2500.0 * (facts.get("intricacy", 0.9) / 0.9) ** 0.5, 1200, 6000))
    else:
        base = _BASE[kind]
    q = base * _SCALE[level]
    tris = facts.get("tris", 0)
    if tris and q > tris / 2:                                # already lighter than the budget: do not add polygons
        q = tris / 2
    step = 500 if q >= 4000 else 100
    return int(max(100, round(q / step) * step)) if q >= 100 else int(max(6, q))


def recommend(kind, level="STANDARD", facts=None, quadwild=True):
    """(settings as {property name: value} for the panel's property group, summary lines for the user)."""
    facts = facts or {}
    q = budget(kind, level, facts)
    res = _RES[kind][("LOW", "STANDARD", "HIGH").index(level)]
    err = facts.get("mirror_err")
    sym = (err < 0.004) if err is not None else facts.get("mirror_x", 0.0) > 0.9
    exact = err is not None and err < 0.0015
    character = kind in ("CHAR_RIG", "CHAR")
    flow = quadwild and kind in ("CHAR_RIG", "CHAR")         # clothing: even quads hold the budget and the hems better
    s = dict(
        target_faces=q, res=res, engine="QUADWILD" if flow else "QUADRIFLOW", engine_field=False,
        sym_x=bool(sym), sym_y=False, sym_z=False,
        auto_optimize=kind in ("PROP", "ACCESSORY") or (kind == "CLOTHING" and not facts.get("rigged", False)),
        auto_quality="STANDARD",
        intent=kind == "CHAR_RIG" or kind == "CLOTHING" and facts.get("rigged", False),
        intent_deform=kind in ("CHAR_RIG", "CHAR", "CLOTHING"), intent_humanoid=kind == "CHAR",
        intent_loops=kind == "CHAR_RIG" and flow, intent_strength=2.0,
        detail_aware=character, transfer_rig=True, spread_limbs=kind == "CHAR_RIG",
        heal=True, heal_scope="MARKED", heal_keep_apart=True, hidden_cull=False,
        surface_outer=False, surface_thick=False,
        wrap_source=True, wrap_symmetric=bool(exact), preserve_sharp=False,
    )
    lines = ["About %s quads (%s triangles)" % (format(q, ","), format(q * 2, ","))]
    light = 0 < facts.get("tris", 0) <= 8000 or (0 < facts.get("tris", 0) <= 3 * q and facts.get("quad_share", 0) >= 0.8)
    if light:
        lines = ["Already light (%s triangles): kept as it is" % format(facts["tris"], ","),
                 "No retopology needed; UVs, textures and export as usual"]
        return s, lines + ["%sK textures: colour, normal, AO, roughness, metallic" % (int(res) // 1024)]
    if kind == "CHAR_RIG" and facts.get("rig_off"):
        lines.append("Edge flow for animation" if flow else "Even quads (QuadWild not installed)")
        lines.append("The skeleton does not line up with the mesh in this file: worked out from the shape instead")
        lines.append("Rig weights still carried over")
    elif kind == "CHAR_RIG":
        lines.append(("Edge flow for animation, loops at the joints" if flow else "Even quads (QuadWild not installed)"))
        lines.append("Extra density where the rig bends; rig weights carried over")
    elif kind == "CHAR":
        lines.append("Edge flow for animation" if flow else "Even quads (QuadWild not installed)")
        lines.append("Extra quads on the hands, head and ears (no rig found: worked out from the shape)")
    elif kind == "CLOTHING":
        lines.append("Even quads over the whole garment, thickness kept")
        lines.append("Extra density where the rig bends it; rig weights carried over" if facts.get("rigged")
                     else "Not on a rig yet: fit it to the character first (Attach & Clothing, below)")
    elif kind == "ACCESSORY":
        lines.append("Even quads; the smallest count that keeps the shape")
    else:
        lines.append("Even quads; the smallest count that keeps the shape")
    if sym:
        lines.append("Mirrored left / right, exactly" if exact else "Mirrored edge flow, each side fitted to its own shape")
    lines.append("%sK textures: colour, normal, AO, roughness, metallic" % (int(res) // 1024))
    return s, lines


def apply(rb, kind, level, facts, quadwild=True):
    """Write the recommendation into the panel's settings. Returns the summary lines."""
    s, lines = recommend(kind, level, facts, quadwild)
    for k, v in s.items():
        if hasattr(rb, k):
            try:
                setattr(rb, k, v)
            except Exception:
                pass
    return lines
