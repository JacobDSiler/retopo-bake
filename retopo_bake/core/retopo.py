"""Retopology front end (approach A): clean -> Quadriflow -> verified, with fallbacks.

Quadriflow returns {'FINISHED'} even when it refuses a non-manifold input (it only prints a
warning), so every call is verified by inspecting the result.
"""
import bmesh
import os
import bpy
from mathutils import Matrix

from . import config, compat
from .mesh_clean import clean_object_to_mesh, bbox_diag


def _new_obj(name, me, collection=None):
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    return ob


def _remove_obj(ob):
    me = ob.data
    bpy.data.objects.remove(ob)
    if me and me.users == 0:
        bpy.data.meshes.remove(me)


def _face_stats(me):
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    return len(me.polygons), quads


QF_BIAS = 1.2          # Quadriflow typically lands ~20 % under the requested face count
QF_WORK_DIAG = 100.0   # Blender's precheck treats edges with every |axis delta| < 1e-4 as "zero length"
                       # (absolute units!), so Quadriflow runs on a copy scaled up to this bbox size.


QF_SANDBOX = not __import__("os").environ.get("RB_QF_INPROCESS")   # run Quadriflow in a Blender of its own
QF_TIMEOUT = 900                                                      # seconds before a hung run is given up on
QF_CRASHES = []                                                       # notes on runs that died (read by the caller)


def _quadriflow_sandboxed(me, target_faces, symmetry, preserve_sharp, preserve_boundary, seed):
    """Quadriflow on mesh ``me`` in a separate Blender (see qf_child.py). Returns the new mesh, or None if that
    Blender crashed, hung or produced nothing; the reason is added to QF_CRASHES."""
    import json
    import os
    import shutil
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="rb_qf_")
    try:
        bpy.data.libraries.write(os.path.join(d, "in.blend"), {me}, fake_user=True)
        with open(os.path.join(d, "args.json"), "w", encoding="utf-8") as f:
            json.dump(dict(target_faces=int(target_faces), use_symmetry=bool(symmetry), seed=int(seed),
                           mirror=["X" in symmetry, "Y" in symmetry, "Z" in symmetry],
                           preserve_sharp=bool(preserve_sharp), preserve_boundary=bool(preserve_boundary)), f)
        child = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qf_child.py")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            r = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1",
                                "--python", child, "--", d],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               timeout=QF_TIMEOUT, **kw)
            code, tail = r.returncode, (r.stdout or b"")[-300:].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            QF_CRASHES.append("Quadriflow did not finish in %d minutes at %d faces" % (QF_TIMEOUT // 60, target_faces))
            return None
        out = os.path.join(d, "out.blend")
        if not os.path.isfile(out):
            why = "wrong init" if "wrong init" in tail else "exit code %s" % code
            QF_CRASHES.append("Quadriflow stopped on this mesh at %d faces (%s)" % (target_faces, why))
            return None
        with bpy.data.libraries.load(out) as (src, dst):
            dst.meshes = list(src.meshes)[:1]
        return dst.meshes[0] if dst.meshes else None
    except Exception as e:
        QF_CRASHES.append("Quadriflow could not be run separately (%s)" % e)
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _canonical_order(me):
    """Put the mesh's vertices and faces in an order that depends only on its shape. Quadriflow itself is repeatable -
    the same mesh in gives the same quads out, every time - but it is sensitive to the ORDER of the vertices, and the
    voxel steps before it hand back the same surface in a different order from run to run. That alone made one model
    come out at 1,400 quads in one run and 1,700 in the next, with holes in one and none in the other."""
    try:
        bm = bmesh.new()
        bm.from_mesh(me)
        q = 1.0e6 / (bbox_diag(me) or 1.0)
        bm.verts.sort(key=lambda v: (round(v.co.x * q), round(v.co.y * q), round(v.co.z * q)))
        bm.verts.index_update()
        bm.faces.sort(key=lambda f: tuple(sorted(v.index for v in f.verts)))
        bm.faces.index_update()
        bm.edges.sort(key=lambda e: tuple(sorted(v.index for v in e.verts)))
        bm.edges.index_update()
        bm.to_mesh(me)
        bm.free()
        me.update()
    except Exception:
        pass


def _run_quadriflow(ob, target_faces, symmetry, preserve_sharp, preserve_boundary, seed):
    """Run Quadriflow on ``ob`` in place. Scales up for the run and back afterwards.

    By default the run happens in a Blender of its own, so a mesh that makes Quadriflow stop the program only costs
    that attempt: a second go with another seed and a slightly different count follows, and after that the caller's
    own fallbacks."""
    me = ob.data
    _canonical_order(me)
    if os.environ.get("RB_DEBUG_HASH"):
        import hashlib
        import numpy as _np
        co = _np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        d_ = bbox_diag(me) or 1.0
        hs = [hashlib.md5(_np.sort(_np.round(co.reshape(-1, 3) / d_ * k).astype(_np.int64), axis=0).tobytes()).hexdigest()[:8]
              for k in (1e6, 1e4, 1e3)]
        fl = _np.empty(len(me.loops), _np.int64) if False else None
        config.log("qf-in: %d verts %d faces target %d | position hash fine %s medium %s coarse %s | raw %s" % (
            len(me.vertices), len(me.polygons), int(target_faces), hs[0], hs[1], hs[2],
            hashlib.md5(co.astype(_np.float32).tobytes()).hexdigest()[:8]))
    diag = bbox_diag(me) or 1.0
    s = QF_WORK_DIAG / diag
    if s > 1.0:
        me.transform(Matrix.Scale(s, 4))
        me.update()
    me.use_mirror_x = "X" in symmetry
    me.use_mirror_y = "Y" in symmetry
    me.use_mirror_z = "Z" in symmetry
    if QF_SANDBOX:
        new = None
        for k, (ds, scale) in enumerate(((0, 1.0), (1, 1.06))):
            new = _quadriflow_sandboxed(me, int(target_faces * scale), symmetry, preserve_sharp, preserve_boundary,
                                        seed + ds)
            if new is not None:
                break
        if new is not None:
            old = ob.data
            ob.data = new
            if old.users == 0:
                bpy.data.meshes.remove(old)
        else:
            # the mesh is untouched (still scaled up): put it back and say plainly that there is no result
            if s > 1.0:
                ob.data.transform(Matrix.Scale(1.0 / s, 4))
                ob.data.update()
            return (False,) + _face_stats(ob.data)
    else:
        with compat.object_override(ob):
            compat.call_op(
                bpy.ops.object.quadriflow_remesh,
                mode="FACES", target_faces=int(target_faces),
                use_mesh_symmetry=bool(symmetry), use_preserve_sharp=preserve_sharp,
                use_preserve_boundary=preserve_boundary, preserve_attributes=False,
                smooth_normals=True, seed=int(seed))
    if s > 1.0:
        ob.data.transform(Matrix.Scale(1.0 / s, 4))
        ob.data.update()
    n, q = _face_stats(ob.data)
    # success = Quadriflow really replaced the mesh: mostly quads, count in the neighbourhood of target
    ok = n > 0 and q >= n * 0.9 and 0.4 * target_faces <= n <= 2.5 * target_faces
    return ok, n, q


VX_SANDBOX = True       # voxel remesh on one thread in a Blender of its own: the only way it repeats exactly
VX_TIMEOUT = 900


def _voxel_remesh(ob, voxel):
    """Voxel-remesh ``ob`` in place. Done on a single thread in a separate Blender (vx_child.py) so the result is the
    same every time; if that cannot be run, falls back to the ordinary in-process remesh."""
    if VX_SANDBOX and _voxel_remesh_single(ob, voxel):
        return
    ob.data.remesh_voxel_size = voxel
    ob.data.remesh_voxel_adaptivity = 0.0
    with compat.object_override(ob):
        bpy.ops.object.voxel_remesh()


def _voxel_remesh_single(ob, voxel):
    import json
    import shutil
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="rb_vx_")
    try:
        bpy.data.libraries.write(os.path.join(d, "in.blend"), {ob.data}, fake_user=True)
        with open(os.path.join(d, "args.json"), "w", encoding="utf-8") as f:
            json.dump(dict(voxel=float(voxel), matrix=[x for row in ob.matrix_world for x in row]), f)
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "-t", "1", "--python-exit-code", "1",
                        "--python", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vx_child.py"), "--", d],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                       timeout=VX_TIMEOUT, **kw)
        out = os.path.join(d, "out.blend")
        if not os.path.isfile(out):
            return False
        with bpy.data.libraries.load(out) as (src, dst):
            dst.meshes = list(src.meshes)[:1]
        if not dst.meshes or not len(dst.meshes[0].polygons):
            return False
        old = ob.data
        new = dst.meshes[0]
        for m in old.materials:
            new.materials.append(m)
        ob.data = new
        if old.users == 0:
            bpy.data.meshes.remove(old)
        return True
    except Exception as e:
        config.log("voxel remesh could not be run on its own (%s); done in this Blender instead" % e)
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fused_skin(ob, voxel, log=config.log):
    """Turn a mesh the quad engines cannot take as it is into one clean, closed skin they can: every sheet is given
    a little thickness first, so the voxel fuse keeps open and paper-thin pieces (hair strands, cards, torn shells)
    instead of dropping them, then crumbs are removed and the voxel stair-steps calmed. Without the thickening a
    hair mesh made of hundreds of open pieces came out of the fuse in shreds, and the quads drawn on the shreds
    had holes, spikes and inside-out faces. The result is fitted back to the real surface afterwards."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    open_e = sum(1 for e in bm.edges if len(e.link_faces) < 2)
    n_e = max(len(bm.edges), 1)
    bm.free()
    thick = open_e > 0.002 * n_e
    if thick:
        m = ob.modifiers.new("rb_thick", "SOLIDIFY")
        m.thickness, m.offset, m.use_rim = 2.5 * voxel, 0.0, True
        with compat.object_override(ob):
            bpy.ops.object.modifier_apply(modifier=m.name)
    _voxel_remesh(ob, voxel)
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    total = sum(f.calc_area() for f in bm.faces) or 1.0
    seen, crumbs, parts = set(), [], 0
    for f in bm.faces:
        if f in seen:
            continue
        comp, stack = [], [f]
        seen.add(f)
        while stack:
            g = stack.pop()
            comp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h not in seen:
                        seen.add(h)
                        stack.append(h)
        parts += 1
        if sum(g.calc_area() for g in comp) < 0.003 * total:
            crumbs += comp
    if crumbs and len(crumbs) < len(bm.faces):
        bmesh.ops.delete(bm, geom=crumbs, context="FACES")
    bm.to_mesh(me)
    bm.free()
    me.update()
    m = ob.modifiers.new("rb_calm", "CORRECTIVE_SMOOTH")
    m.iterations, m.factor = 4, 0.5
    with compat.object_override(ob):
        bpy.ops.object.modifier_apply(modifier=m.name)
    log("retopo: fused skin for the quad engine (%.1f mm voxels%s, %d parts, %d crumb faces dropped, %d faces)" % (
        voxel * 1000.0, ", sheets thickened" if thick else "", parts, len(crumbs), len(ob.data.polygons)))
    return thick


def _decimate_quads(ob, target_faces):
    me = ob.data
    tris_now = sum(len(p.vertices) - 2 for p in me.polygons)
    want_tris = target_faces * 2
    if tris_now <= want_tris:
        ratio = 1.0
    else:
        ratio = want_tris / tris_now
    md = ob.modifiers.new("rb_dec", "DECIMATE")
    md.ratio = ratio
    with compat.object_override(ob):
        bpy.ops.object.modifier_apply(modifier=md.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.join_triangles(bm, faces=bm.faces[:], angle_face_threshold=0.7, angle_shape_threshold=1.4)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _tidy_result(me, diag):
    """Quadriflow occasionally emits zero-area / collapsed faces; remove them (they wreck UV density)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    eps = max(diag * 1e-6, 1e-9)
    bmesh.ops.dissolve_degenerate(bm, dist=eps, edges=bm.edges[:])
    bad = [f for f in bm.faces if f.calc_area() < eps * eps * 100]
    if bad:
        bmesh.ops.delete(bm, geom=bad, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()


def make_lowpoly(src, target_faces=6000, symmetry="", preserve_sharp=False, preserve_boundary=True,
                 seed=0, weld_dist=1e-5, fill_holes=True, min_island_pct=0.05, name=None,
                 allow_fallback=True, refine_count=True, log=config.log, open_ok=False,
                 engine="QUADRIFLOW", field_fn=None, loop_polys=()):
    """Create (or replace) the low-poly for ``src``. Returns (low_obj, report).

    The low-poly lives in world space with an identity transform, is linked to the source via the
    ``config.SOURCE_KEY`` custom property, and never modifies the source.
    """
    name = name or (src.name + config.LOW_SUFFIX)
    report = {"method": None, "target_faces": int(target_faces), "notes": []}
    del QF_CRASHES[:]

    clean_me, crep = clean_object_to_mesh(src, weld_dist, fill_holes, min_island_pct, open_ok=open_ok)
    report["clean"] = crep
    work = _new_obj(config.TMP_PREFIX + "work", clean_me.copy())   # clean_me stays pristine for retries
    try:
        diag = bbox_diag(clean_me)
        quad_ok = False
        n = q = 0
        if crep["manifold"] and engine == "QUADWILD" and not open_ok:
            from . import qwengine
            if "X" in symmetry:
                ok, info = qwengine.quadrangulate_half(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=loop_polys)
            else:
                ok, info = qwengine.quadrangulate(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=loop_polys)
            if not ok and loop_polys:
                # the joint rings are cut into QuadWild's mesh as hard edges, and on some shapes that makes its last
                # stage crash; the rings are placed afterwards anyway (rings.py), so try again without the cuts
                log("quadwild: failed with the joint rings cut in (%s); retrying without them" % info)
                if "X" in symmetry.upper():
                    ok, info = qwengine.quadrangulate_half(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=())
                else:
                    ok, info = qwengine.quadrangulate(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=())
            if ok:
                n, q = _face_stats(work.data)
                quad_ok = q >= n * 0.9 and n > 0
                if quad_ok:
                    report["method"] = "quadwild"
                    report["notes"].append("QuadWild%s, scale %.2f" % (" + deformation field" if info.get("field") else "", info.get("scale", 1)))
            if not quad_ok:
                report["notes"].append("QuadWild unavailable or failed; used Quadriflow")
        if crep["manifold"] and not quad_ok:
            quad_ok, n, q = _run_quadriflow(work, int(target_faces * QF_BIAS), symmetry, preserve_sharp, preserve_boundary, seed)
            if quad_ok:
                report["method"] = "quadriflow"
                # Quadriflow rarely lands on the requested count; one corrective pass from the clean mesh
                if abs(n - target_faces) > 0.10 * target_faces and refine_count:
                    corrected = int(target_faces * (target_faces * QF_BIAS) / max(n, 1))
                    retry = _new_obj(config.TMP_PREFIX + "retry", clean_me.copy())
                    ok2, n2, q2 = _run_quadriflow(retry, corrected, symmetry, preserve_sharp,
                                                  preserve_boundary, seed)
                    if ok2 and abs(n2 - target_faces) < abs(n - target_faces):
                        _remove_obj(work)
                        work, n, q = retry, n2, q2
                        report["notes"].append("count corrected %d -> %d" % (target_faces, corrected))
                    else:
                        _remove_obj(retry)
        if crep["manifold"] and not quad_ok and engine != "QUADWILD" and not open_ok:
            # Quadriflow gave up or stopped on this mesh: the other quad engine before anything cruder
            try:
                from . import qwengine
                old = work.data
                work.data = clean_me.copy()
                if old.users == 0:
                    bpy.data.meshes.remove(old)
                if "X" in symmetry.upper():
                    ok, info = qwengine.quadrangulate_half(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=())
                else:
                    ok, info = qwengine.quadrangulate(work, int(target_faces), field_fn=field_fn, seed=seed, log=log, loops=())
                if ok:
                    n, q = _face_stats(work.data)
                    quad_ok = q >= n * 0.9 and n > 0
                if quad_ok:
                    report["method"] = "quadwild"
                    report["notes"].append("Quadriflow could not process this mesh; used QuadWild")
                    report["notes"] += QF_CRASHES[-1:]
                    log("retopo: Quadriflow could not process this mesh (%s); QuadWild did"
                        % (QF_CRASHES[-1] if QF_CRASHES else "no result"))
                else:
                    old = work.data
                    work.data = clean_me.copy()
                    if old.users == 0:
                        bpy.data.meshes.remove(old)
            except Exception as e:
                log("retopo: QuadWild as a stand-in failed too (%s)" % e)
        if not crep["manifold"]:
            report["notes"].append("clean mesh is not fully manifold after repair")

        if not quad_ok and allow_fallback:
            # voxel-remesh merges fused shells / interior junk and yields a manifold surface
            for div in ((350, 220) if not open_ok else ()):     # a voxel remesh would destroy an open sheet
                tmp = _new_obj(config.TMP_PREFIX + "vox", clean_me.copy())
                try:
                    _voxel_remesh(tmp, diag / div)     # (_fused_skin was tried here: slower on big scans, no better)
                    quad_ok, n, q = _run_quadriflow(tmp, target_faces, symmetry, preserve_sharp,
                                                    preserve_boundary, seed)
                    if quad_ok:
                        old = work
                        work = tmp
                        tmp = None
                        _remove_obj(old)
                        report["method"] = "voxel+quadriflow"
                        report["notes"].append("voxel size diag/%d" % div)
                        break
                finally:
                    if tmp is not None:
                        _remove_obj(tmp)
        if not quad_ok and allow_fallback:
            _decimate_quads(work, target_faces)
            n, q = _face_stats(work.data)
            quad_ok = n > 0
            report["method"] = "decimate+quads"
            report["notes"].append("Quadriflow could not process this mesh; used decimation")
            report["notes"] += QF_CRASHES[-2:]
        if not quad_ok:
            raise RuntimeError("Retopology failed: " + "; ".join(report["notes"]))

        _tidy_result(work.data, diag)

        # finalise: move the result to the named low-poly object
        old = bpy.data.objects.get(name)
        if old:
            _remove_obj(old)
        work.data.name = name
        work.name = name
        for p in work.data.polygons:
            p.use_smooth = True
        work.data.update()
        work[config.SOURCE_KEY] = src.name
        report["faces"], report["quads"] = _face_stats(work.data)
        report["tris"] = sum(len(p.vertices) - 2 for p in work.data.polygons)
        report["verts"] = len(work.data.vertices)
        log("retopo:", report["method"], "faces", report["faces"], "quads", report["quads"])
        return work, report
    except Exception:
        _remove_obj(work)
        raise
