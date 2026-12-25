"""Step functions shared by the addon operators and the headless tests."""
import os
import time

import bpy
import numpy as np
from mathutils import Vector

from . import config, retopo, deviation, uv_unwrap, bake as bake_mod, material, export as export_mod, rig, detail, symmetry, wrap, quality, heal, hidden, surface, intent, rings, spread


_FRONT = {"-Y": (0.0, -1.0, 0.0), "Y": (0.0, 1.0, 0.0), "-X": (-1.0, 0.0, 0.0), "X": (1.0, 0.0, 0.0)}


class Settings:
    """Plain settings container (the addon fills it from its PropertyGroup)."""
    def __init__(self, **kw):
        # retopo
        self.target_faces = 6000
        self.symmetry = ""              # "", "X", "XY", ...
        self.preserve_sharp = False
        self.preserve_boundary = True
        self.weld_dist = 1e-5
        self.fill_holes = True
        self.min_island_pct = 0.05
        self.seed = 0
        # uv
        self.seam_angle = 40.0
        self.crease_angle = 48.0
        self.min_uv_island_pct = 0.3
        self.respect_user_seams = True
        self.mirror_seams = False
        self.hide_seams = True
        self.split_islands = True
        self.front_axis = "-Y"
        self.uv_engine = "TIGHT"
        self.uv_margin_px = 4.0
        self.uv_pack_res = 768
        # bake
        self.name = ""
        self.outdir = ""
        self.res = 2048
        self.bake_margin_px = 16
        self.passes = ["BASE", "NORMAL", "AO", "ROUGHNESS", "METALLIC"]
        self.samples_geo = 4
        self.samples_ao = 32
        self.id_mode = "AUTO"
        self.device = "AUTO"
        # material / export
        self.jpeg_base = False
        self.jpeg_quality = 90
        self.export_format = "GLB"
        self.export_path = ""
        # rig
        self.transfer_rig = True
        self.rig_max_influences = 0        # 0: as many as the source uses (rig.source_influences)
        self.rig_copy = False
        self.auto_rig = "NONE"        # NONE | UNREAL | MIXAMO | GENERIC: rig an unrigged character (core/autorig.py)
        # detail-aware density
        self.sym_keep = "AUTO"
        self.heal = False             # build a healed proxy (slits/thin walls closed) as the retopo input
        self.heal_gap = 0.4
        self.hidden_cull = False      # delete interior geometry nothing can see, from the retopo input
        self.heal_keep_apart = True
        self.spread_limbs = True      # rigged: part limbs that are too close to stay separate, retopo, put them back
        self.heal_voxel = 0.0         # 0 = automatic from the gap size; else voxel size as % of the model
        self.heal_scope = "MARKED"    # MARKED: painted/detected areas only; ALL: whole mesh (fine voxel), protecting fingers/head
        self.surface_outer = False    # keep only the outer skin (cloth that came with a made-up inside)
        self.surface_thick = False    # retopo the outer sheet, then give it a thickness
        self.surface_mm = 4.0
        self.surface_side = "IN"      # IN keeps the outer silhouette, OUT grows outward, CENTER both ways
        self.export_target = "GENERIC"
        self.auto_optimize = False   # the addon turns this on by default
        self.auto_quality = "STANDARD"
        self.wrap_source = False
        self.wrap_factor = 1.0
        self.wrap_max_pct = 1.5
        self.wrap_symmetric = False   # wrap to the symmetrised source so the mirror stays exact
        self.intent = False            # density from the importance map (painted RB_Detail group or deformation)
        self.intent_deform = True      # build that map from the rig's stress poses when nothing is painted
        self.intent_humanoid = False   # rig-free estimate for standing humanoids
        self.engine = "QUADRIFLOW"      # or QUADWILD (patch-based quads, better edge flow)
        self.engine_field = False      # QuadWild: steer its direction field with the rig/deformation analysis
        self.intent_loops = False      # closed edge loops at the joints the rig strains (see rings.py)
        self.ring_snap = True          # after quadrangulating: slide / cut the loops onto the joint planes
        self.keep_light = False        # leave an already-light source alone (the addon turns this on)
        self.pole_guard = True         # comb the edge flow along the centre line (and joints) so poles keep away
        self.intent_strength = 2.0     # peak magnification of the densest blobs
        self.complexity = False        # density also from how intricate the shape is (rig-free; see intent.complexity_map)
        self.detail_aware = True
        self.detail_hand = 3.0
        self.detail_foot = 1.0
        self.detail_head = 2.2
        self.head_replace = False      # the head will be swapped for another (MetaHuman...): keep it simple
        self.__dict__.update(kw)


def _remesh_once(base, regions, kw, target, tag, log, loops=(), sym=False):
    """One remesh of ``base`` at ``target`` quads (with the detail-aware warp when there are regions).
    Returns (low, report); the low-poly is named with ``tag`` so attempts never overwrite each other."""
    fsrc = kw.get("_fieldsrc")
    kw = {k: v for k, v in kw.items() if k != "_fieldsrc"}
    kw = dict(kw, target_faces=int(target), name=kw["name"] + tag)
    qw_loops = bool(loops) and kw.get("engine") == "QUADWILD"
    if loops and not qw_loops:
        kw["preserve_sharp"] = True          # Quadriflow follows the groove only with this on
    ladder = [regions] if (regions or loops or fsrc) else []
    if any(r["label"].startswith("foot") for r in regions):
        ladder.append([r for r in regions if not r["label"].startswith("foot")])
    for rs in ladder:
        warp = detail.Warp(rs)
        tmp = detail.make_warped_copy(base, warp)
        zones = []
        if qw_loops:
            kw["loop_polys"] = [dict(L, pts=warp.apply(np.asarray(L["pts"], float))) for L in loops]
        elif loops:
            Pw = np.array([tuple(v.co) for v in tmp.data.vertices])
            area = sum(p.area for p in tmp.data.polygons)
            Pw, zones = intent.groove(Pw, loops, warp, (area / max(target, 1)) ** 0.5)
            for v, p_ in zip(tmp.data.vertices, Pw):
                v.co = p_.tolist()
            tmp.data.update()
        if sym:                            # a warp is not symmetric under mirroring: restore the exact mirror
            detail.force_symmetry(tmp, detail.world_arrays(base)[0])
        try:
            if fsrc:
                kw["field_fn"] = fsrc.fn(warp)
            cand, crep = retopo.make_lowpoly(tmp, allow_fallback=False, **kw)
        except Exception as e:
            log("detail: warped remesh failed (%s); trying fewer regions" % e)
            continue
        finally:
            bpy.data.objects.remove(tmp)
        on_plane = []
        if sym:                            # centre-line vertices must stay exactly on the plane through the un-warp
            xs = np.array([v.co[0] for v in cand.data.vertices])
            on_plane = np.nonzero(np.abs(xs) < 1e-5 * max(float(np.ptp(xs)), 1e-9))[0]
        detail.unwarp_object(cand, warp)
        for i in on_plane:
            cand.data.vertices[int(i)].co[0] = 0.0
        if zones:
            from mathutils.bvhtree import BVHTree
            V, F = detail.world_arrays(base)
            moved = intent.restore(cand, zones, BVHTree.FromPolygons(
                [tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F]))
            crep["notes"].append("joint loops: %d, %d vertices restored to the surface" % (len(zones), moved))
        if qw_loops:
            crep["notes"].append("hot-spot loops: %d rings" % len(loops))
        crep["_regions"] = rs
        if rs:
            crep["notes"].append("detail-aware: %s" % ", ".join(r["label"] for r in rs))
        return cand, crep
    if regions or loops or fsrc:
        log("detail: falling back to uniform density")
    kw.pop("loop_polys", None)
    return retopo.make_lowpoly(base, **{**kw, "preserve_sharp": kw.get("preserve_sharp", False) and not loops})


CALM_DIVS = (110, 75, 52)        # voxel size as a fraction of the diagonal for the calmed stand-ins, finest first


def _calm_shell(base, div, log):
    """One fused, smoothed shell of ``base`` for the quad engine to draw on. On a surface covered in fine noise or
    built from hundreds of small touching pieces the engine needs thousands of patches, and the patch layout then
    sets a face count far above the one asked for. The result is fitted back to the real surface afterwards."""
    from . import compat
    ob = detail.make_warped_copy(base, detail.Warp([]))
    V, _F = detail.world_arrays(ob)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    retopo._voxel_remesh(ob, diag / div)
    m = ob.modifiers.new("rb_calm", "CORRECTIVE_SMOOTH")
    m.iterations, m.factor = 8, 0.6
    with compat.object_override(ob):
        bpy.ops.object.modifier_apply(modifier=m.name)
    if not len(ob.data.polygons):
        raise RuntimeError("the fused shell came out empty")
    log("auto: the surface is too busy for the quad engine; drawing on a calmer, fused stand-in "
        "(%.1f mm detail) and fitting the result back" % (diag / div * 1000.0))
    return ob


def _stringy(ob, gap_pct, n=3000):
    """How much of ``ob`` is thin strands: the share of its surface thinner than three healing voxels, measured by
    looking straight through the surface from a few thousand points. Returns (share, 3 voxels in mm, voxel in mm)."""
    from mathutils.bvhtree import BVHTree
    V, F = detail.world_arrays(ob)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    voxel = diag * gap_pct / 100.0 * 1.25
    if len(V) > 400000:
        return 0.0, 3.0 * voxel * 1000.0, voxel * 1000.0, False
    # only a clean, closed sculpt can do without healing: a torn or open scan is what healing is for
    Fa = np.asarray(F, int)
    # (files split vertices along UV seams: count edges on the welded surface, or every seam looks like a tear)
    _k, inv = np.unique(np.round(V / max(1e-6 * diag, 1e-12)).astype(np.int64), axis=0, return_inverse=True)
    Fa = np.asarray(inv).reshape(-1)[Fa]
    Fa = Fa[(Fa[:, 0] != Fa[:, 1]) & (Fa[:, 1] != Fa[:, 2]) & (Fa[:, 2] != Fa[:, 0])]
    E = np.sort(np.concatenate([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]]), axis=1)
    _u, cnt = np.unique(E, axis=0, return_counts=True)
    clean = float((cnt != 2).mean()) <= 0.002
    N = heal._vertex_normals(V, np.asarray(F, int))
    tree = BVHTree.FromPolygons([tuple(p) for p in V.tolist()], [tuple(int(i) for i in f) for f in F])
    idx = np.random.RandomState(0).choice(len(V), min(len(V), n), replace=False)
    from mathutils.kdtree import KDTree
    kd = KDTree(len(V))
    for i, p in enumerate(V):
        kd.insert(p, i)
    kd.balance()
    thin = seen = 0
    for i in idx:
        nrm = Vector(N[i].tolist())
        if nrm.length < 1e-9:
            continue
        p = Vector(V[i].tolist())
        hit = tree.ray_cast(p - nrm * (1e-5 * diag), -nrm, 6.0 * voxel)
        seen += 1
        if hit[0] is None or hit[3] >= 3.0 * voxel:
            continue
        # thin here - but a strand, or a sheet (cloth, a thin wall)? Around a strand the surface faces every way;
        # around a sheet it only faces out of its two sides. Healing is what a thin-walled garment needs, so only
        # strands count.
        t = max(hit[3], 0.3 * voxel)
        near = kd.find_range(p - nrm * (0.5 * hit[3]), 1.5 * t)
        if len(near) < 6:
            continue
        dots = np.abs(N[[j for _c, j, _d in near]] @ N[i])
        if float((dots < 0.5).mean()) > 0.2:
            thin += 1
    return (thin / max(seen, 1)), 3.0 * voxel * 1000.0, voxel * 1000.0, clean


def _plain_reduction(work, target_faces, sym, shift):
    """The real surface (unhealed, whole - not the mirrored half) reduced to about ``target_faces`` quads' worth of
    triangles, with as many as pair up cleanly joined into quads. Returned in the frame the quad results use."""
    import bmesh
    red = detail.make_warped_copy(work, detail.Warp([]))
    if sym and shift:
        detail.shift_object(red, 0, -shift)
    V, _F = detail.world_arrays(red)
    diag = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    bm = bmesh.new()                      # glTF splits vertices along UV seams: weld, or the reduction tears open
    bm.from_mesh(red.data)                # along every one of them
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * diag)
    bm.to_mesh(red.data)
    bm.free()
    retopo._decimate_quads(red, int(target_faces))
    return red


def auto_bounds(target, lo_frac=0.15, hi_mult=4.0):
    return max(250, int(target * lo_frac)), int(target * hi_mult)


def _seam_plane(low, guess):
    """Where the low-poly's own centre line sits (it can be a fraction of a millimetre off the source's)."""
    xs = np.array([(low.matrix_world @ v.co).x for v in low.data.vertices])
    if not len(xs):
        return guess
    span = max(float(np.ptp(xs)), 1e-9)
    near = xs[np.abs(xs - guess) < 0.004 * span]
    if len(near) < 20:
        return guess
    h, edges = np.histogram(near, bins=200)
    k = int(h.argmax())
    return float((edges[k] + edges[k + 1]) / 2) if h[k] >= 20 else guess


def preflight(src):
    """Is this model fit to work on at all? Returns None if so, else one plain sentence saying what is wrong with it.

    Catches the things that otherwise run for minutes and end in rubbish: no faces, coordinates that are not numbers,
    and vertices flung absurdly far from the rest (a broken export)."""
    try:
        me = src.data
        if src.type != "MESH" or len(me.polygons) == 0:
            return "This object has no faces, so there is nothing to retopologise."
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        bad = ~np.isfinite(co).all(axis=1)
        if bad.any():
            return ("%s of this model's %s vertices have coordinates that are not numbers. The file is damaged: "
                    "export it again from where it was made." % (format(int(bad.sum()), ","), format(len(co), ",")))
        huge = (np.abs(co) > 1.0e6).any(axis=1)      # a million Blender units from the origin: no real model is
        if huge.any():
            return ("%s of this model's %s vertices sit millions of units away from the origin (the furthest at "
                    "%.3g). The file is damaged: export it again from where it was made."
                    % (format(int(huge.sum()), ","), format(len(co), ","), float(np.abs(co).max())))
        lo, hi = np.percentile(co, 25, axis=0), np.percentile(co, 75, axis=0)
        mid, core = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        far = np.linalg.norm(co - mid, axis=1)
        if core <= 0:
            if float(far.max()) <= 0:
                return "Every vertex of this model sits on one point, so it has no shape to work on."
            return None
        stray = far > 1.0e4 * core                   # ten thousand times the size of the middle half of the model
        if stray.any():
            return ("%s of this model's %s vertices are flung far away from the rest (up to %.3g times the model's "
                    "size). The file is damaged: export it again, or delete those vertices first."
                    % (format(int(stray.sum()), ","), format(len(co), ","), float(far.max()) / core))
    except Exception:
        return None
    return None


LIGHT_TRIS = 8000        # at or under this many triangles a model is already game-sized


def is_light(src, s):
    """Is the source already as light as the result would be? (triangle count, or None if not)."""
    try:
        if not getattr(s, "keep_light", False):
            return None
        tris = sum(len(p.vertices) - 2 for p in src.data.polygons)
        if tris <= LIGHT_TRIS:
            return tris
        # heavier than that, but no heavier than the result would be: kept only when it is already built of quads
        # (somebody's deliberate low-poly). A triangle soup of the same weight still gains from a retopo.
        if tris <= int(1.5 * 2 * getattr(s, "target_faces", 0)):
            n = len(src.data.polygons)
            if n and sum(1 for p in src.data.polygons if len(p.vertices) == 4) >= 0.8 * n:
                return tris
    except Exception:
        pass
    return None


def _keep_light(src, s, log):
    """A model that is already light is not retopologised: rebuilding a few thousand deliberate faces with an
    automatic remesher only makes them worse. The low-poly is a clean copy of the source (modifiers applied, in world
    space), so UVs, baking and export carry on as usual."""
    tris = is_light(src, s)
    if tris is None:
        return None
    name = getattr(s, "name", "") or (src.name + config.LOW_SUFFIX)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(src.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.transform(src.matrix_world)
    old = bpy.data.objects.get(name)
    if old is not None:
        om = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if om is not None and om.users == 0:
            bpy.data.meshes.remove(om)
    me.name = name
    low = bpy.data.objects.new(name, me)
    (src.users_collection[0] if src.users_collection else bpy.context.scene.collection).objects.link(low)
    low[config.SOURCE_KEY] = src.name
    for vg in src.vertex_groups:                       # keep the skinning: same vertices, same groups
        if vg.name not in low.vertex_groups:
            low.vertex_groups.new(name=vg.name)
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    log("retopo: this model is already light (%s triangles), so it is kept as it is: no retopology needed"
        % format(tris, ","))
    rep = dict(method="kept as it is", target_faces=int(getattr(s, "target_faces", 0)), faces=len(me.polygons),
               quads=quads, tris=tris, verts=len(me.vertices), clean={}, kept=True,
               notes=["already light (%s triangles): kept as it is, no retopology needed" % format(tris, ",")])
    try:
        rep["deviation"] = deviation.measure(low, src)
    except Exception:
        pass
    return low, rep


def _second_opinion(src, s, low, rep, log):
    """Now and then the quad engine lays a bundle of needle-thin columns along the centre line of a mirrored model.
    What most often sets it off is the extra-density map for the places that bend, so when it happens the retopo is
    run once more without that map (hands, head and ears keep their extra quads) and the tidier of the two is kept.
    (Tried and dropped for a model with no rig: a second go with the engine's stock balance scores tidier on thin
    columns but comes back with herringbone quads down the spine, which is worse.)"""
    from . import qwengine
    try:
        if rep.get("method") != "quadwild" or "X" not in str(getattr(s, "symmetry", "")).upper():
            return low, rep
        import copy
        s2 = copy.copy(s)
        if not (getattr(s, "intent", False) or getattr(s, "complexity", False)) or getattr(s, "intent_no_blobs", False):
            return low, rep
        s2.intent_no_blobs = True
        what = "without the extra density where it bends (the joint rings stay)"
        plane = symmetry.centre_plane(detail.world_arrays(src)[0], 0)
        first = qwengine.seam_bunching(low.data, plane, low.matrix_world)
        if first <= qwengine.SEAM_OK:
            return low, rep
        log("retopo: thin columns have bunched up along %.0f%% of the centre line; trying once more %s" % (100 * first, what))
        name = low.name
        low.name = config.TMP_PREFIX + "first_try"
        try:
            low2, rep2 = spread.run(src, s2, _step_retopo, log)
            second = qwengine.seam_bunching(low2.data, plane, low2.matrix_world) if rep2.get("method") == "quadwild" else 9.0
        except Exception as e:
            log("retopo: second try failed (%s); keeping the first" % e)
            low2, second = None, 9.0
        if low2 is not None and second < first:
            log("retopo: the second try is tidier (%.0f%% against %.0f%%) and is the one kept" % (100 * second, 100 * first))
            me = low.data
            bpy.data.objects.remove(low, do_unlink=True)
            if me.users == 0:
                bpy.data.meshes.remove(me)
            low2.name = name
            rep2.setdefault("notes", []).append("retopologised twice; kept the tidier centre line")
            return low2, rep2
        if low2 is not None:
            log("retopo: the second try was no tidier (%.0f%%); keeping the first" % (100 * second))
            me = low2.data
            bpy.data.objects.remove(low2, do_unlink=True)
            if me.users == 0:
                bpy.data.meshes.remove(me)
        low.name = name
    except Exception as e:
        log("retopo: centre-line check skipped (%s)" % e)
    return low, rep


def _square_quads(src, s):
    """A character with no rig: the quad engine is asked to care more about square quads (see _step_retopo)."""
    return bool(getattr(s, "detail_aware", False) and getattr(s, "intent_humanoid", False)
                and not getattr(s, "qw_stock_balance", False) and not rig.find_armature(src))


def step_retopo(src, s, log=config.log):
    """Retopo of ``src``. On a rigged character whose limbs sit too close together to stay separate, the work is
    done on a copy with those limbs parted and the result is put back (see spread.py)."""
    # "Mirrored" means two things. A model that really is its own mirror image gets an exactly mirrored result.
    # One that only looks roughly symmetric (clothing, a pose, a lopsided face) gets mirrored edge flow, but every
    # vertex is fitted to the real surface on its own side - forcing it symmetric would wreck its shape.
    wrong = preflight(src)
    if wrong:
        raise RuntimeError(wrong)
    # A rigged model is retopologised in its REST shape. The result is skinned to the same rig, so it takes up any
    # pose by itself; built from the posed shape it would be bent twice (once baked in, once by the rig) and its
    # weights would be looked up in the wrong place.
    arm = rig.find_armature(src)
    if arm is not None and arm.data.pose_position != "REST":
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        try:
            return step_retopo(src, s, log)
        finally:
            arm.data.pose_position = "POSE"
            bpy.context.view_layer.update()
    light = _keep_light(src, s, log)
    if light is not None:
        return light
    off = rig.misaligned(src, arm) if arm is not None and rig.BLIND != src.name else 0.0
    if off:
        # the bones are nowhere near the skin they drive, so nothing can be read off the rig: the retopo is done
        # from the shape, as for a character with no rig. The weights are still carried over afterwards.
        import copy
        s2 = copy.copy(s)
        s2.intent = False; s2.intent_loops = False; s2.spread_limbs = False; s2.intent_humanoid = True
        why = ("the skeleton does not line up with the mesh in this file (bones sit about %d%% of the model's size "
               "away from the skin they move): edge flow is worked out from the shape instead, with no joint loops; "
               "the rig weights are still carried over" % round(100 * off))
        log("rig: " + why)
        rig.BLIND = src.name
        try:
            low, rep = step_retopo(src, s2, log)
        finally:
            rig.BLIND = None
        rep.setdefault("notes", []).append(why)
        rep["rig_off"] = off
        return low, rep
    exact = False
    notes_extra = None
    if "X" in str(getattr(s, "symmetry", "")).upper():
        try:
            arrays = detail.world_arrays(src)
            err = symmetry.mirror_error(arrays[0], arrays[1], symmetry.centre_plane(arrays[0], 0))
            exact = err < 0.0015
            lopsided = err >= 0.004
            log("symmetry: the model is %s (left and right differ by %.2f%% of its size)" % (
                "its own mirror image: the result will be exactly mirrored" if exact else
                "too different left to right to mirror: retopologised as a whole" if lopsided else
                "not an exact mirror image: mirrored edge flow, each side fitted to its own surface", err * 100))
        except Exception as e:
            lopsided = False
            log("symmetry: mirror check skipped (%s)" % e)
        import copy
        s = copy.copy(s)
        s.wrap_symmetric = exact
        if lopsided:
            s.symmetry = str(s.symmetry).upper().replace("X", "")
            notes_extra = "left / right mirroring skipped: the two sides differ by %.1f%% of the model's size" % (err * 100)
    low, rep = spread.run(src, s, _step_retopo, log)
    low, rep = _second_opinion(src, s, low, rep, log)
    spread_run = rep.pop("_spread", False)
    if notes_extra:
        rep.setdefault("notes", []).append(notes_extra)
    if spread_run:
        if getattr(s, "wrap_source", False) and not rep.pop("_spread_sym", False):   # a mirrored result is left exact
            wrap.wrap_to_source(low, detail.world_arrays(src), s.wrap_factor, s.wrap_max_pct, None, log=log)
        try:
            quality.despike(low, detail.world_arrays(src), log)
        except Exception as e:
            log("quality: stray-vertex check skipped (%s)" % e)
    if rep.get("method") == "decimate+quads":
        # a plain reduction of the real surface needs none of the finishing made for engine-drawn quads; every one
        # of those steps (turning faces, relaxing "squashed quads", re-cutting, closing) tore it apart instead
        rep["quads"] = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
        rep["tris"] = sum(len(p.vertices) - 2 for p in low.data.polygons)
        rep["seam_open_edges"] = detail.open_edges(low)
        return low, rep
    try:
        surface.orient_like(low, src)
    except Exception:
        pass
    try:                                       # the shaping steps can leave a pin-hole or a pinched edge: close them
        left = quality.repair_holes(low, log=log)
        rep["quads"] = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
        rep["tris"] = sum(len(p.vertices) - 2 for p in low.data.polygons)
        rep["seam_open_edges"] = left
    except Exception as e:
        log("quality: final hole check skipped (%s)" % e)
    try:
        arrays_p = detail.world_arrays(src)
        quality.polish(low, arrays_p, _seam_plane(low, symmetry.centre_plane(arrays_p[0], 0)) if exact else None, log,
                       topology=False)
    except Exception as e:
        log("quality: relaxing skipped (%s)" % e)
    # A mirrored result leaves here EXACTLY mirrored with one clean centre line, whatever happened on the way.
    resym = None
    if exact and not low.get("rb_nosym"):
        try:
            arrays = detail.world_arrays(src)
            if getattr(s, "pole_guard", True):
                symmetry.even_seam_columns(low, arrays, _seam_plane(low, symmetry.centre_plane(arrays[0], 0)), log)
            resym = symmetry.resymmetrise(low, arrays, symmetry.centre_plane(arrays[0], 0), log)
        except Exception as e:
            log("symmetry: final mirror pass skipped (%s)" % e)
    try:                                       # last of all: watertight, and nothing with more than four sides
        arrays_p = detail.world_arrays(src)
        quality.polish(low, arrays_p, _seam_plane(low, symmetry.centre_plane(arrays_p[0], 0)) if exact else None, log,
                       relax=False)
        surface.orient_like(low, src)
        rep["quads"] = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
        rep["tris"] = sum(len(p.vertices) - 2 for p in low.data.polygons)
    except Exception as e:
        log("quality: final closing skipped (%s)" % e)
    if resym:
        rep.setdefault("notes", []).append("exactly mirrored, centre line of %d vertices" % resym["centre"])
    rep["deviation"] = deviation.measure(low, src)
    try:
        pr = symmetry.pole_report(low)
        rep["poles"] = pr
        log("quality: %d poles among %d vertices (%.1f%%): %d with three edges, %d with five, %d with six or more; "
            "%d triangles, %d n-gons" % (pr["v3"] + pr["v5"] + pr["v6"], pr["verts"],
                                         100.0 * (pr["v3"] + pr["v5"] + pr["v6"]) / max(pr["verts"], 1),
                                         pr["v3"], pr["v5"], pr["v6"], pr["tris"], pr["ngons"]))
    except Exception:
        pass
    return low, rep


def _step_retopo(src, s, log=config.log):
    from . import qwengine
    qwengine.OPTIONS["pole_guard"] = bool(getattr(s, "pole_guard", True))
    qwengine.GIVEN_UP.clear()
    # A character with no rig has no joint rings to pin the layout down, and the engine's stock balance (regular
    # above all) then gives long thin quads across the torso. Asking it to care more about square quads cures that
    # (measured: quads over 2.5 times longer than wide 11% -> 4%, squashed quads 93 -> 6, poles about the same).
    from . import quadwild
    if not os.environ.get("RB_QW_ALPHA"):
        quadwild.MAIN_ALPHA = 0.3 if _square_quads(src, s) else None
    regions = detail.regions_for(src, s, log) if getattr(s, "detail_aware", False) else []
    imap = None
    if getattr(s, "intent", False) or getattr(s, "complexity", False):
        extra, imap = intent.regions(src, s, regions, log)
        if not getattr(s, "intent_no_blobs", False):       # second try (see _second_opinion): joint rings only
            regions = list(regions) + extra
    # a model with no rig: tell the healing step where the hands and head are, so it leaves the fingers alone
    heal.ZONES = [] if rig.find_armature(src) else [
        (np.asarray(r["c"], float), float(r["R"]) * 1.15, "thin" if r["label"].startswith(("hand", "foot")) else "keep")
        for r in regions if r["label"].startswith(("hand", "foot", "head"))]
    if getattr(s, "intent_loops", False):
        if getattr(s, "engine", "QUADRIFLOW") == "QUADWILD":
            loops = intent.hot_loops(src, s, imap, log=log)       # real cross-section rings at the hot spots
        else:
            loops = intent.joint_loops(src, log=log)              # grooves for Quadriflow
    else:
        loops = []
    # where the finished mesh must have a closed edge loop: the hot-spot rings when the strain map exists
    ring_specs = []
    if loops and getattr(s, "ring_snap", True):
        if getattr(s, "engine", "QUADRIFLOW") == "QUADWILD" or imap is None:
            ring_specs = list(loops)
        else:
            ring_specs = intent.hot_loops(src, s, imap, log=lambda *a: None) or list(loops)
    sym = "X" in s.symmetry
    name = (s.name or src.name) + config.LOW_SUFFIX
    kw = dict(target_faces=s.target_faces, symmetry=s.symmetry, preserve_sharp=s.preserve_sharp,
              preserve_boundary=s.preserve_boundary, seed=s.seed, weld_dist=s.weld_dist, fill_holes=s.fill_holes,
              min_island_pct=s.min_island_pct, name=name, log=log, engine=getattr(s, "engine", "QUADRIFLOW"))
    if kw["engine"] == "QUADWILD":
        from . import qwengine
        if not qwengine.available():
            log("QuadWild is not bundled for this platform; using Quadriflow")
            kw["engine"] = "QUADRIFLOW"
        elif getattr(s, "engine_field", True):
            fs = qwengine.FieldSource(src, log=log)
            if fs:
                kw["_fieldsrc"] = fs
    proxy = None
    rsrc = src                       # what the remesh sees; the bake and the checks keep using the real source
    # surface stage: painted removals, outer skin only, thin sheet; the working copy replaces the source as retopo input
    work, surf, sheet, srep = src, None, False, None
    thick = bool(getattr(s, "surface_thick", False))
    if surface.wanted(src, s):
        surf, srep = surface.build(src, outer=bool(getattr(s, "surface_outer", False)), orient=thick, log=log)
        work = rsrc = surf
        sheet = srep["open_edges"] > 0
        if thick and not sheet:
            thick = False
            log("surface: the kept surface is already closed, so no thickness was added")
        if sheet:
            kw = dict(kw, open_ok=True, fill_holes=False)
            if sym:                       # Quadriflow's mirror mode is unreliable on open sheets
                sym = False
                kw["symmetry"] = ""
                log("surface: X symmetry is skipped for open sheets")
        if thick:                         # a thickened sheet doubles the face count, so the sheet gets half the budget
            kw = dict(kw, target_faces=max(100, s.target_faces // 2))
    heal_on = bool(getattr(s, "heal", False)) and not sheet
    strands = shell = False
    if heal_on and not rig.find_armature(src) and not getattr(s, "detail_aware", False):   # never a character
        try:
            share, thin_mm, vox_mm, clean = _stringy(work, s.heal_gap)
            # mostly strands: judged strictly later (a miss means strands are missing) whether healed or not
            strands = share > 0.25
            if strands and clean:   # ...and only a clean, closed sculpt goes without healing
                shell = True
                # Healing rebuilds the surface from voxels, and voxels wider than a third of a strand bridge the
                # strands together and tear holes between them: a clean, closed sculpt of curly hair came out of it
                # in shreds. A model that is mostly thin strands is left as it is.
                heal_on = False
                log("heal: skipped - %d%% of this model is thinner than %.0f mm (strands, cords, fine tubes), which "
                    "the %.1f mm healing voxels would fuse; working on the surface as it is" % (
                        round(100 * share), thin_mm, vox_mm))
        except Exception as e:
            log("heal: thickness check skipped (%s)" % e)
    if heal_on:
        scope = getattr(s, "heal_scope", "MARKED")
        w = heal.read_group(work) if scope != "ALL" else np.ones(1)
        if w is None or not w.any():
            w, _info = heal.detect(work, s.heal_gap, True, log, keep_apart=getattr(s, "heal_keep_apart", True))
        if w.any():
            proxy = rsrc = heal.make_proxy(work, w, s.heal_gap, scope=scope,
                                            voxel_pct=getattr(s, "heal_voxel", 0.0), log=log)
    if getattr(s, "hidden_cull", False) and not sheet:
        if proxy is None:                           # work on a copy: the source is never changed
            proxy = rsrc = detail.make_warped_copy(work, detail.Warp([]))
        hidden.cull(proxy, log=log)
    base, sinfo, shift = rsrc, None, 0.0
    if sym:
        base, sinfo = symmetry.symmetrize(rsrc, 0, getattr(s, "sym_keep", "AUTO"), log)
        shift = sinfo["plane"]
        if regions:
            regions = (symmetry.mirror_regions([r for r in regions if not r["label"].startswith("intent")], shift, 0, sinfo["side"])
                       + intent.mirror_blobs([r for r in regions if r["label"].startswith("intent")], shift, sinfo["side"], 0))
        if loops:
            loops = intent.mirror_loops(loops, shift, sinfo["side"], 0)
        if ring_specs:                    # same rings on both sides, back in the source's frame
            off = np.array([shift, 0.0, 0.0])
            ring_specs = [dict(L, c=np.asarray(L["c"], float) + off,
                               pts=None if L.get("pts") is None else np.asarray(L["pts"], float) + off)
                          for L in intent.mirror_loops(ring_specs, shift, sinfo["side"], 0)]
    auto = bool(getattr(s, "auto_optimize", False))
    level = getattr(s, "auto_quality", "STANDARD")
    attempts, base_arrays, best = [], None, None
    try:
        ref = quality.Reference(*detail.world_arrays(base)) if auto else None
        lo_t, hi_t = auto_bounds(kw["target_faces"], lo_frac=0.5 if kw.get("engine") == "QUADWILD" else 0.15)
        if getattr(s, "intent_deform", False):
            # something that bends (clothing): the face count asked for is what the folds and joints need, so it
            # is never searched downward - only checked, and raised if the shape does not survive at that count
            lo_t = int(kw["target_faces"])
            hi_t = min(hi_t, 2 * int(kw["target_faces"]))
        try:                              # never more faces than half the source's own triangles: that is no reduction
            src_tris = sum(len(p.vertices) - 2 for p in base.data.polygons) * (2 if sym else 1)
            hi_t = max(int(kw["target_faces"]), min(hi_t, src_tris // 4))
        except Exception:
            pass
        # start at the requested size: if it keeps the shape, walk down to the smallest count that still does;
        # if not, walk up until it does (bounded), so lossy results are avoided and reduction is maximised
        t, direction, tried, n = int(kw["target_faces"]), 0, set(), 0
        best_pass = best_fail = last_got = over_best = None
        draw_on, calmed, calm_i = base, [], 0
        t_start, cur_ref = time.time(), ref
        qw_timeout = quadwild.TIMEOUT
        # the calmer stand-in is for one-piece solid things; a character keeps its own careful preparation
        calm_ok = not sheet and (auto or not getattr(s, "detail_aware", False))
        if shell:
            # A clean sculpt made mostly of strands - hair, above all. No quad engine holds dozens of thin curls at
            # a game face count: they come out with strands missing, or far too heavy. So it is not attempted: the
            # real surface is reduced to the asked size and kept as a shell, true to the shape, every time the same.
            red = _plain_reduction(work, int(kw["target_faces"]), sym, shift)
            nf, nq = retopo._face_stats(red.data)
            log("hair shell: this model is mostly thin strands, so its own surface is reduced to the asked size and "
                "kept as a shell (%d faces, %d of them quads); no quad retopology is attempted" % (nf, nq))
            over_best = (red, dict(method="decimate+quads", faces=nf, quads=nq, shell=True, notes=[
                "Hair shell: a strand-like sculpt keeps its own surface, reduced to the asked size (mostly triangles, "
                "true to the shape). All-quad retopology is not attempted on strands"]))
        while not shell:
            cand, crep = _remesh_once(draw_on, regions, kw, t, "__try%d" % n, log, loops, sym)
            n += 1
            no_quads = crep.get("method") == "decimate+quads"     # no quad engine could draw this surface at all
            if (calm_ok and calm_i < len(CALM_DIVS)
                    and (no_quads or (crep.get("method") == "quadwild" and int(crep["quads"]) > 1.6 * t))):
                # the engine could not get near the count: keep this as the stand-by and try on a calmer surface
                worse = (calm_i > 0 and over_best is not None and not no_quads
                         and over_best[1].get("method") != "decimate+quads"
                         and int(crep["quads"]) >= int(over_best[1]["quads"]))
                if worse:
                    # the stand-in made it heavier, not lighter: this shape is as light as it gets on its own surface
                    log("auto: the stand-in did not help (%d quads against %d); back to the real surface"
                        % (int(crep["quads"]), int(over_best[1]["quads"])))
                    bpy.data.objects.remove(cand)
                    calm_i, draw_on, cur_ref, last_got = len(CALM_DIVS), base, ref, None
                    quadwild.TIMEOUT = qw_timeout
                    t, direction, tried = int(kw["target_faces"]), 0, set()
                    continue
                try:
                    if no_quads and calm_i == 0:
                        calm_i = 1
                    if time.time() - t_start > 240 and calm_i <= 1:
                        calm_i = len(CALM_DIVS) - 1       # a slow mesh: straight to the calmest stand-in, once
                    nb = _calm_shell(base, CALM_DIVS[calm_i], log)
                except Exception as e:
                    log("auto: the calmer stand-in could not be built (%s)" % e)
                    nb, calm_i = None, len(CALM_DIVS)
                if nb is not None:
                    calm_i += 1
                    calmed.append(nb)
                    if over_best is None or (int(crep["quads"]) < int(over_best[1]["quads"]) and not no_quads):
                        if over_best is not None:
                            bpy.data.objects.remove(over_best[0])
                        over_best = (cand, crep)
                    else:
                        bpy.data.objects.remove(cand)
                    draw_on, last_got = nb, None
                    quadwild.TIMEOUT = min(qw_timeout, 300)   # a stand-in that is slow too is not worth the wait
                    # judged against the stand-in it is drawn on: the fit to the real surface comes from the wrap
                    # afterwards, and measuring the stand-in's own smoothing here only drove the count up for nothing
                    try:
                        cur_ref = quality.Reference(*detail.world_arrays(nb)) if auto else None
                    except Exception:
                        cur_ref = ref
                    t, direction, tried = int(kw["target_faces"]), 0, set()
                    continue
            if sym:
                detail.snap_plane(cand, 0)
            raw_open = detail.open_edges(cand)
            open_e = quality.repair_holes(cand, log=log)
            if sheet:                     # rim back on the real edge before judging the result
                surface.snap_to_sheet(cand, base, log)
            crep["raw_open_edges"] = raw_open
            a = quality.assess(cand, cur_ref, 0 if sheet else open_e, level) if auto else None
            if auto:
                attempts.append(dict(a, target=int(t), quads=crep["quads"]))
                log("auto: %5d quads -> %s (open edges %d, worst %.2f%%, p99 %.2f%%, surface %.2f%%)" % (
                    crep["quads"], "OK" if a["pass"] else "too lossy", open_e, a["max"], a["p99"], a["p95_back"]))
            tried.add(t)
            if not auto:
                best = (cand, crep, a)
                break
            if a["pass"]:
                if best_pass is not None:
                    bpy.data.objects.remove(best_pass[0])
                best_pass = (cand, crep, a)
            else:
                if best_fail is not None:
                    bpy.data.objects.remove(best_fail[0]) if a["score"] < best_fail[2]["score"] else None
                if best_fail is None or a["score"] < best_fail[2]["score"]:
                    best_fail = (cand, crep, a)
                else:
                    bpy.data.objects.remove(cand)
            got = int(crep["quads"])
            stuck = last_got is not None and abs(got - last_got) <= 0.03 * max(last_got, 1)
            last_got = got
            if crep.get("method") == "decimate+quads":
                break                       # the stand-in when no quad engine could draw this mesh: nothing to search
            if stuck and direction != 0:
                log("auto: the face count did not change with the target (%d quads); search stopped" % got)
                break                       # the engine cannot move the count on this mesh: more tries repeat the result
            if direction == 0:
                direction = -1 if a["pass"] else 1
            elif (direction < 0) != bool(a["pass"]) or n >= 7:
                break                       # crossed the pass/fail boundary (or tried enough)
            t = int(t * (0.67 if direction < 0 else 1.5))
            if t < lo_t or t > hi_t or t in tried:
                if direction > 0 and not best_pass and hi_t not in tried and t > hi_t:
                    t = hi_t
                else:
                    break
        if auto or over_best is not None:
            if auto:
                best = best_pass or best_fail
                tol = quality.LEVELS[level]
                # on a model made of strands any miss means strands are missing, so there the bar is the tolerance itself
                bar = 1.0 if strands else 2.0
                # ...and when the quad engine needed far more faces than asked to hold the strands, a reduction at
                # the asked count that also keeps the shape is the better deal
                heavy = bool(strands and best is not None and (best[2] or {}).get("pass")
                             and int(best[1].get("quads", 0)) > 1.6 * int(kw["target_faces"]))
                if (best is not None and not sheet
                        and not (over_best is not None and over_best[1].get("method") == "decimate+quads")
                        and (heavy or (not (best[2] or {}).get("pass")
                                       and (best[2]["max"] > bar * tol["max"] or best[2]["p99"] > bar * tol["p99"]
                                            or best[2].get("far", 0.0) > 2.0 * tol["max"])))):
                    # Every quad result lost shape BADLY (twice the tolerance or worse: parts missing, strands gone).
                    # That is a broken model; a plain reduction of the real surface is merely less elegant. Make one
                    # and let the measurements decide. A near miss keeps its quads, as it always did.
                    try:
                        red = _plain_reduction(work, int(kw["target_faces"]), sym, shift)
                        r_open = detail.open_edges(red)      # left exactly as reduced: no hole filling either
                        r_qa = quality.assess(red, ref, r_open, level)
                        nf, nq = retopo._face_stats(red.data)
                        log("auto: plain reduction for comparison: %d faces (%d quads), worst %.2f%%, p99 %.2f%% "
                            "(best quad result: worst %.2f%%, p99 %.2f%%)" % (nf, nq, r_qa["max"], r_qa["p99"],
                                                                              best[2]["max"], best[2]["p99"]))
                        b_far = max(best[2]["max"], best[2].get("far", 0.0))
                        holds = (r_qa["max"] <= tol["max"] and r_qa["p99"] <= tol["p99"]
                                 and r_qa.get("far", 0.0) <= 2.0 * tol["max"])
                        if (heavy and holds) or (not heavy and max(r_qa["max"], r_qa.get("far", 0.0)) < 0.5 * b_far
                                                 and r_qa["p99"] < max(0.5 * best[2]["p99"], tol["p99"])):
                            force_red = True
                            if over_best is not None:
                                bpy.data.objects.remove(over_best[0])
                            over_best = (red, dict(method="decimate+quads", faces=nf, quads=nq, notes=[
                                "No all-quad result kept this model's shape at this face count, so its real surface "
                                "was reduced instead: mostly triangles, true to the shape"]))
                        else:
                            bpy.data.objects.remove(red)
                    except Exception as e:
                        log("auto: plain reduction for comparison failed (%s)" % e)
            if over_best is not None:
                worse = best is not None and not auto and (
                    best[1].get("method") == "decimate+quads"
                    or (over_best[1].get("method") != "decimate+quads"
                        and int(best[1]["quads"]) >= int(over_best[1]["quads"])))
                lighter = (auto and best is not None and over_best[1].get("method") != "decimate+quads"
                           and int(over_best[1]["quads"]) <= int(best[1]["quads"]))
                # quads that do not even follow the calm stand-in lose to the plain reduction, which hugs the real surface
                loose = (auto and best is not None and over_best[1].get("method") == "decimate+quads"
                         and not (best[2] or {}).get("pass"))
                if best is None or worse or lighter or loose or locals().get("force_red") or (best[1].get("method") == "decimate+quads" and not (best[2] or {}).get("pass")):
                    # nothing better came of the stand-ins: the first result, made on the real surface, stands
                    if best is not None and best[0].name in bpy.data.objects:
                        bpy.data.objects.remove(best[0])
                    best = (over_best[0], over_best[1], None)
                    best_pass = best_fail = None
                    if best[1].get("method") != "decimate+quads":
                        if sym:
                            detail.snap_plane(best[0], 0)
                        quality.repair_holes(best[0], log=log)
                else:
                    bpy.data.objects.remove(over_best[0])
            for extra in (best_pass, best_fail):
                if extra is not None and extra is not best and extra[0].name in bpy.data.objects:
                    bpy.data.objects.remove(extra[0])
        targets = [hi_t]
        low, rep, qa = best
        if auto and int(rep.get("quads", 0)) > 1.6 * int(kw["target_faces"]) and rep.get("method") == "quadwild":
            rep["notes"].append("This shape is too intricate for %d quads: %d is the fewest the quad engine could draw on it"
                                % (int(kw["target_faces"]), int(rep["quads"])))
            rep["over_target"] = True
        # A plain reduction IS the real surface with fewer faces: it already sits on it and faces the right way.
        # Fitting, flipping and relaxing are for quads an engine drew; on a reduction they only did harm (faces
        # turned one by one, thousands of open edges torn into a curly-hair mesh).
        plain = rep.get("method") == "decimate+quads"
        if plain:
            pass
        elif sheet:                       # normals pointing outward (the rim was snapped during the search)
            surface.orient_like(low, base)
        else:                             # never trust the engine for which way is out: ask the real surface
            try:
                if surface.orient_like(low, src) < 0:
                    log("quality: the result came back inside-out and was turned the right way round")
            except Exception as e:
                log("quality: orientation check skipped (%s)" % e)
        # What the result is fitted to: the REAL surface, mirrored - never the healed, calmed stand-in the quads were
        # drawn on, which has lost the fine shape on purpose.
        true_base = None
        if sym and getattr(s, "wrap_symmetric", False):
            try:
                true_base, _ti = symmetry.symmetrize(src, 0, "+" if sinfo["side"] > 0 else "-", lambda *a: None, snap=False)
            except Exception as e:
                log("symmetry: mirrored copy of the real surface failed (%s); fitting to the stand-in" % e)
        fit_to = true_base if true_base is not None else base
        base_arrays = detail.world_arrays(fit_to) if (sym and getattr(s, "wrap_symmetric", False)) else None
        ring_src = None
        if ring_specs and sym:            # the mirrored surface the low-poly is fitted to, back in the source's frame
            rv, rf = detail.world_arrays(fit_to)
            rv = np.array(rv, float)
            rv[:, 0] += shift
            ring_src = (rv, rf)
        if true_base is not None:
            me_ = true_base.data
            bpy.data.objects.remove(true_base)
            bpy.data.meshes.remove(me_)
    finally:
        quadwild.TIMEOUT = locals().get("qw_timeout") or quadwild.TIMEOUT
        if sym and base is not rsrc:
            bpy.data.objects.remove(base)
        if proxy is not None and proxy.name in bpy.data.objects:
            bpy.data.objects.remove(proxy)
        for c_ in (locals().get("calmed") or []):
            if c_.name in bpy.data.objects:
                bpy.data.objects.remove(c_)
        if surf is not None and surf.name in bpy.data.objects:
            bpy.data.objects.remove(surf)
    old = bpy.data.objects.get(name)
    if old is not None and old is not low:
        bpy.data.objects.remove(old)
    low.name = name
    low.data.name = name
    if auto:
        rep["auto"] = {"attempts": attempts, "passed": bool(qa and qa["pass"]), "level": level}
        if qa and qa["pass"]:
            rep["notes"].append("auto: %d quads is the smallest count that kept the shape (%s)" % (rep["quads"], level))
        else:
            rep["notes"].append("auto: could not fully avoid loss within %d quads; best attempt kept. "
                                "Raise the target for more" % max(targets))
    if sym and rep.get("method") != "decimate+quads":
        detail.snap_plane(low, 0)
        quality.repair_holes(low, log=log)          # the weld can leave a pin-hole or two on the seam
    wrap_rep = None
    if getattr(s, "wrap_source", False) and sheet:
        rep["notes"].append("wrap skipped: the sheet is already snapped onto the kept surface")
    elif getattr(s, "wrap_source", False) and rep.get("method") == "decimate+quads":
        rep["notes"].append("wrap skipped: a reduction of the real surface already sits on it")
    elif getattr(s, "wrap_source", False):
        # work in the frame the low-poly was made in (centre plane on x=0) so the seam can be locked
        if base_arrays is not None:
            target = base_arrays                      # symmetrised source: the mirror stays exact
        else:
            V, F = detail.world_arrays(src)
            V = V.copy()
            V[:, 0] -= shift
            target = (V, F)
        wrap_rep = wrap.wrap_to_source(low, target, s.wrap_factor, s.wrap_max_pct, 0 if sym else None, log=log)
        if sym:
            detail.snap_plane(low, 0)
    if shift:
        detail.shift_object(low, 0, shift)
    if srep:
        rep["surface"] = srep
        rep["notes"].append("surface: %d faces removed by paint, %d inner faces dropped" % (srep["painted"], srep["inner"]))
    if thick:
        rep["surface_open_edges"] = surface.thicken(low, s.surface_mm, s.surface_side, log)
        rep["notes"].append("thickness %.1f mm (%s)" % (s.surface_mm, s.surface_side))
        rep["quads"] = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
    if wrap_rep:
        rep["wrap"] = wrap_rep
    low[config.SOURCE_KEY] = src.name
    if sheet and "X" in s.symmetry:
        low["rb_nosym"] = True
        rep["notes"].append("X symmetry skipped: open sheets are not mirrored")
    if rep.get("_regions"):
        rs = rep.pop("_regions")
        if shift:
            rs = [dict(r, c=np.array(r["c"]) + np.array([shift, 0, 0])) for r in rs]
        rep["detail"] = detail.verify(src, low, rs, log)
    if sinfo:
        rep["notes"].append("X symmetry: kept %s half, plane x=%.4f" % ("+" if sinfo["side"] > 0 else "-", shift))
        rep["seam_open_edges"] = detail.open_edges(low)
    if ring_specs and not sheet:
        rr = rings.enforce(low, ring_specs, log, source=ring_src if sym else detail.world_arrays(src),
                           mirror_x=shift if sym else None)
        okn = sum(1 for r in rr if r["ok"])
        rep["rings"] = [dict(label=r["label"], ok=r["ok"], how=r.get("how"), edges=r.get("n", 0)) for r in rr]
        rep["quads"] = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
        rep["notes"].append("joint rings: %d of %d placed as closed edge loops%s" % (
            okn, len(rr), "" if okn == len(rr) or kw.get("engine") == "QUADWILD" else
            " (the QuadWild engine places them reliably)"))
        rings.LAST = ring_specs               # for tests and diagnostics
    if not sheet and rep.get("method") != "decimate+quads":
        try:
            quality.despike(low, detail.world_arrays(src), log)
        except Exception as e:
            log("quality: stray-vertex check skipped (%s)" % e)
    low["rb_asset"] = s.name or low.name      # later steps (bake, material, export) reuse this name
    rep["deviation"] = deviation.measure(low, src)
    return low, rep


def step_uv(low, s, log=config.log):
    mirror = s.symmetry[:1] if (s.mirror_seams and s.symmetry and not low.get("rb_nosym")) else None
    margin = s.uv_margin_px / float(s.res)
    return uv_unwrap.auto_uv(
        low, angle_deg=s.seam_angle, crease_deg=s.crease_angle, min_island_pct=s.min_uv_island_pct,
        respect_user_seams=s.respect_user_seams, mirror_axis=mirror, margin=margin, engine=s.uv_engine,
        pack_res=s.uv_pack_res, hide_seams=s.hide_seams, split=s.split_islands,
        front=_FRONT[s.front_axis])


def make_bake_job(low, sources, s, deviation_world=0.0, log=config.log):
    cfg = bake_mod.BakeConfig(
        name=s.name or low.name, outdir=s.outdir, res=s.res, margin_px=s.bake_margin_px, passes=list(s.passes),
        samples_geo=s.samples_geo, samples_ao=s.samples_ao, id_mode=s.id_mode, device=s.device,
        deviation=deviation_world, jpeg_base=s.jpeg_base, jpeg_quality=s.jpeg_quality)
    return bake_mod.BakeJob(low, sources, cfg, log=log)


def step_material(low, job_or_cfg, since, s):
    cfg = job_or_cfg.cfg if hasattr(job_or_cfg, "cfg") else job_or_cfg
    mat, maps = material.build_material(low, cfg.outdir, cfg.name, since=since, jpeg_base=s.jpeg_base,
                                        jpeg_quality=s.jpeg_quality)
    return mat, maps


def step_rig(src, low, s, log=config.log):
    """If the source is rigged, give the low-poly the same skin weights + Armature modifier."""
    arm = rig.find_armature(src)
    if not arm and getattr(s, "auto_rig", "NONE") != "NONE":
        # no rig to carry over, and the user asked for one: fit a skeleton to the result and skin it. A figure
        # that cannot be rigged (arms against the body, not a standing figure) still gets its game-ready mesh.
        from . import autorig
        try:
            return autorig.build(low, s.auto_rig, (low.get("rb_asset") or low.name) + "_rig", s.rig_max_influences, log)
        except autorig.RigError as e:
            log("rig: not added - %s" % e)
            return dict(error=str(e), auto=True)
    if not arm or not s.transfer_rig:
        return None
    rep = rig.transfer_weights(src, low, arm, s.rig_max_influences, log)
    if getattr(s, "rig_copy", False):
        new = rig.duplicate_armature(low, arm, (low.get("rb_asset") or low.name) + "_rig", log)
        rep["armature"] = new.name
    return rep


def step_export(low, s, cfg):
    target = getattr(s, "export_target", "GENERIC")
    path = s.export_path or os.path.join(cfg.outdir, cfg.name + (".glb" if s.export_format == "GLB" else ".fbx"))
    arm = rig.find_armature(low)
    out, warn = export_mod.export_for(target, low, path, s.export_format, extra=[arm] if arm else None)
    step_export.warnings = warn
    return out


def run_all_blocking(src, s, log=config.log):
    """Whole pipeline, synchronous (background mode / tests). Returns a report dict."""
    t0 = time.time()
    rep = {}
    low, rep["retopo"] = step_retopo(src, s, log)
    rep["uv"] = step_uv(low, s, log)
    dev = rep["retopo"]["deviation"]
    dev_world = dev["fwd"]["max"]
    job = make_bake_job(low, [src], s, dev_world, log)
    rep["bake"] = job.run_blocking()
    rep["bake_errors"] = job.errors
    if any(r.get("ok") for r in rep["bake"].values()):
        rep["rig"] = step_rig(src, low, s, log)
        mat, maps = step_material(low, job, job.since, s)
        rep["maps"] = maps
        rep["export"] = step_export(low, s, job.cfg)
    rep["seconds"] = round(time.time() - t0, 1)
    return low, rep
