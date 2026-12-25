"""One model through the automatic path (auto-detect, then retopo), measured, with a picture. For sweeping a library.
QW_LINUX=... blender -b --python tests/t_batch_one.py -- <model.glb|fbx|obj> <outdir>
Writes <outdir>/<name>.json (always, even on failure) and <outdir>/<name>.png."""
import os, sys, time, tempfile, json, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
args = sys.argv[sys.argv.index("--") + 1:]
path, out = args[0], args[1]
os.makedirs(out, exist_ok=True)
name = os.path.splitext(os.path.basename(path))[0]
R = dict(file=os.path.basename(path), ok=False, stage="start")
LOG = []
def save():
    R["log_tail"] = LOG[-25:]
    with open(os.path.join(out, name + ".json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
try:
    import retopo_bake
    from retopo_bake import props
    from retopo_bake.core import pipeline, quadwild, detail, rig
    if os.environ.get("QW_LINUX"):
        d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
    retopo_bake.register()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    R["stage"] = "import"
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"): bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx": bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj": bpy.ops.wm.obj_import(filepath=path)
    else: raise RuntimeError("file type %s is not handled by this sweep" % ext)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes: raise RuntimeError("no mesh in the file")
    src = max(meshes, key=lambda o: len(o.data.vertices))          # what the panel picks after an import
    me = src.data
    R.update(meshes=len(meshes), armatures=sum(o.type == "ARMATURE" for o in bpy.data.objects), picked=src.name,
             src_faces=len(me.polygons), src_tris=int(sum(len(p.vertices) - 2 for p in me.polygons)),
             rigged=bool(rig.find_armature(src)), shape_keys=bool(me.shape_keys), uv=bool(me.uv_layers),
             materials=len(me.materials))
    V, F = detail.world_arrays(src)
    diag = float(np.linalg.norm(V.max(0) - V.min(0))); R["size_m"] = [round(float(x), 3) for x in (V.max(0) - V.min(0))]
    R["stage"] = "detect"
    rb = bpy.context.scene.rb
    rb.source = src
    s = props.settings_to_pipeline(rb, "auto")
    R.update(kind=rb.detected_kind, why=rb.detect_why, summary=rb.profile_summary, engine=s.engine,
             target=int(s.target_faces), symmetry=str(s.symmetry))
    save()
    R["stage"] = "retopo"
    t = time.time()
    low, rep = pipeline.step_retopo(src, s, log=lambda *a: (LOG.append(" ".join(str(x) for x in a)), print("T_B log:", *a, flush=True)))
    R["seconds"] = round(time.time() - t, 1)
    R["stage"] = "measure"
    # the result is built in the source's REST shape (so the rig's weights carry over); measure against that shape.
    # In files whose skeleton poses the mesh somewhere else (the Mannequin exports) the posed shape is a different
    # place entirely, and measuring against it reported 98% of a perfectly good result as "missing".
    _arm = [m for m in src.modifiers if m.type == "ARMATURE" and m.show_viewport]
    if _arm:
        for m in _arm: m.show_viewport = False
        bpy.context.view_layer.update()
        V, F = detail.world_arrays(src)
        for m in _arm: m.show_viewport = True
        bpy.context.view_layer.update()
    bm = bmesh.new(); bm.from_mesh(low.data); bm.transform(low.matrix_world)
    nf = len(bm.faces); nq = sum(len(f.verts) == 4 for f in bm.faces)
    tree = BVHTree.FromBMesh(bm)
    idx = np.random.RandomState(0).choice(len(V), min(len(V), 40000), replace=False)
    dd = np.array([tree.find_nearest(Vector(V[i]))[3] for i in idx]) / diag * 100.0     # % of the model's diagonal
    st = BVHTree.FromPolygons([tuple(p) for p in np.asarray(V).tolist()], [tuple(int(i) for i in f) for f in F])
    W = np.array([v.co[:] for v in bm.verts])
    ld = np.array([st.find_nearest(Vector(p))[3] for p in W]) / diag * 100.0
    def squish(f):
        a = f.calc_area(); per = sum(e.calc_length() for e in f.edges); return 16 * a / (per * per + 1e-20)
    inner = [v for v in bm.verts if not v.is_boundary]
    val = np.array([len(v.link_edges) for v in inner]) if inner else np.array([4])
    R.update(method=rep.get("method"), faces=nf, quads=nq, nonquads=nf - nq, tris_out=int(sum(len(f.verts) - 2 for f in bm.faces)),
             open_edges=sum(len(e.link_faces) == 1 for e in bm.edges), nonmanifold=sum(len(e.link_faces) > 2 for e in bm.edges),
             zero_area=sum(f.calc_area() < 1e-12 * diag * diag for f in bm.faces),
             src_open_edges=None,
             fit_p95=round(float(np.percentile(dd, 95)), 3), fit_worst=round(float(dd.max()), 3), missing_pct=round(float(100 * (dd > 0.5).mean()), 2),
             spike_worst=round(float(ld.max()), 3), spikes=int((ld > 0.5).sum()),
             poles_pct=round(float(100 * (val != 4).mean()), 2), poles6=int((val >= 6).sum()),
             squashed_pct=round(float(100 * np.mean([squish(f) < 0.3 for f in bm.faces])), 2),
             notes=rep.get("notes"), rings=("%d of %d" % (sum(r["ok"] for r in rep["rings"]), len(rep["rings"])) if rep.get("rings") else ""))
    bm.free()
    R["ok"] = True
    arm = rig.find_armature(src)
    if arm:                                   # the rig half: weights across, then bend it and compare with the source
        R["stage"] = "rig"; save()
        try:
            from retopo_bake.core import skin_check
            if os.environ.get("RB_INF"): s.rig_max_influences = int(os.environ["RB_INF"])
            rr = pipeline.step_rig(src, low, s, log=lambda *a: LOG.append(" ".join(str(x) for x in a)))
            if rr is None:
                rr = dict(already=True, groups=len(low.vertex_groups), missed=0)
            deform = {b.name for b in arm.data.bones if b.use_deform}
            names = {g.index: g.name for g in low.vertex_groups}
            bare = sum(1 for v in low.data.vertices if not any(names.get(g.group) in deform and g.weight > 1e-4 for g in v.groups))
            mods = [m for m in low.modifiers if m.type == "ARMATURE" and m.object]
            ck = skin_check.check(src, low, mods[0].object if mods else arm, log=lambda *a: None)
            poses = ck.get("poses", [])
            R["rig"] = dict(groups=rr.get("groups"), missed=rr.get("missed"), bare_vertices=bare, modifier=bool(mods),
                            bones=len(arm.data.bones), poses=len(poses),
                            rest_mean=round(100 * ck.get("rest_mean", 0) / diag, 3),
                            pose_p95=round(100 * max([p["p95"] for p in poses] or [0]) / diag, 3),
                            pose_max=round(100 * max([p["max"] for p in poses] or [0]) / diag, 3),
                            worst=[(p["name"], p.get("worst_bone"), round(100 * p["max"] / diag, 2)) for p in sorted(poses, key=lambda p: -p["max"])[:3]])
        except Exception as e:
            R["rig"] = dict(error="%s: %s" % (type(e).__name__, e), trace=traceback.format_exc()[-1200:])
        save()
    R["stage"] = "render"
    save()
    sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x, sc.render.resolution_y = 900, 450
    sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "MATERIAL"
    for o in bpy.data.objects: o.hide_render = o is not low
    mg = bpy.data.materials.new("g"); mg.diffuse_color = (.78, .78, .82, 1); mk = bpy.data.materials.new("k"); mk.diffuse_color = (.02, .02, .02, 1)
    low.data.materials.clear(); low.data.materials.append(mg); low.data.materials.append(mk)
    for m in list(low.modifiers): low.modifiers.remove(m)
    w = low.modifiers.new("w", "WIREFRAME"); w.thickness = diag * 0.0009; w.use_replace = False; w.material_offset = 1
    cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"
    c = (W.max(0) + W.min(0)) / 2; ext3 = W.max(0) - W.min(0)
    imgs = []
    for k, dvec in enumerate(((0.0, 1.0, -0.12), (0.8, -0.6, -0.25))):
        dv = Vector(dvec).normalized(); co.location = Vector(c) - dv * diag * 3; co.rotation_euler = dv.to_track_quat('-Z', 'Y').to_euler()
        cam.ortho_scale = max(ext3[2], float(np.hypot(ext3[0], ext3[1]))) * 1.08; cam.clip_end = diag * 10; cam.clip_start = diag * 0.01
        sc.render.resolution_x = 450; sc.render.filepath = os.path.join(out, "%s_%d.png" % (name, k)); bpy.ops.render.render(write_still=True)
    R["stage"] = "done"
except Exception as e:
    R["error"] = "%s: %s" % (type(e).__name__, e); R["trace"] = traceback.format_exc()[-1800:]
    print("T_B FAILED", R["error"], flush=True)
save()
print("T_B", json.dumps({k: R.get(k) for k in ("file", "ok", "stage", "kind", "faces", "nonquads", "fit_p95", "fit_worst", "seconds", "error")}))
