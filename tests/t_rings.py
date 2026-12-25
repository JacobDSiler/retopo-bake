"""Joint rings: after retopo, is there a closed edge loop on every hot-spot joint plane?
QW_LINUX=... blender -b --python tests/t_rings.py -- model.glb   (env ENGINES, SNAP=0/1, TF, SYM, OUT=dir for renders)"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, quadwild, rings, rig
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
cands = [o for o in bpy.data.objects if o.type == "MESH" and not o.name.endswith("low") and rig.find_armature(o) is not None]
src = max(cands, key=lambda o: len(o.data.vertices))
print("T_RG source", src.name, len(src.data.vertices))
for eng in os.environ.get("ENGINES", "QUADWILD,QUADRIFLOW").split(","):
    for snap in [int(x) for x in os.environ.get("SNAP", "0,1").split(",")]:
        s = pipeline.Settings(target_faces=int(os.environ.get("TF", 9000)), name="rg_%s_%d" % (eng, snap), auto_optimize=False, heal=True,
                              intent=True, detail_aware=True, engine=eng, engine_field=False, intent_loops=True,
                              symmetry=os.environ.get("SYM", "X"))
        s.ring_snap = True; s.spread_limbs = os.environ.get("SPREAD", "1") == "1"
        t = time.time()
        if not snap:                       # baseline: same run, rings located but not moved
            _e = rings.enforce; rings.enforce = lambda low, specs, log=None, **k: [dict(label=L["label"], ok=False) for L in specs]
        try:
            low, rep = pipeline.step_retopo(src, s)
        finally:
            if not snap: rings.enforce = _e
        res = rings.check(low, rings.LAST)
        ok = sum(r["ok"] for r in res)
        quads = sum(1 for p in low.data.polygons if len(p.vertices) == 4); other = len(low.data.polygons) - quads
        VV = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices]); SV = np.array([tuple(src.matrix_world @ v.co) for v in src.data.vertices])
        EL = np.array([np.linalg.norm(VV[e.vertices[0]] - VV[e.vertices[1]]) for e in low.data.edges])
        print("T_RG   bbox low %s %s | src %s %s | longest edge %.3f median %.4f | dev %s" % (VV.min(0).round(3), VV.max(0).round(3), SV.min(0).round(3), SV.max(0).round(3), EL.max(), np.median(EL), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep["deviation"].items() if not isinstance(v, (list, dict))}))
        print("T_RG %s snap=%d method %s quads %d non-quads %d | rings on plane %d of %d (pipeline says %s) | worst dev %.2f%% | %.0fs" % (
            eng, snap, rep["method"], quads, other, ok, len(res), sum(r["ok"] for r in rep.get("rings", [])), rep["deviation"].get("worst_pct", -1), time.time() - t))
        import bmesh as _b
        _bm = _b.new(); _bm.from_mesh(low.data); _bm.transform(low.matrix_world)
        nq = [f for f in _bm.faces if len(f.verts) != 4]; za = [f for f in _bm.faces if f.calc_area() < 1e-9]
        asp = []
        for f in _bm.faces:
            if len(f.verts) == 4:
                l = [e.calc_length() for e in f.edges]; a_ = (l[0] + l[2]) / max(l[1] + l[3], 1e-12); asp.append(max(a_, 1 / max(a_, 1e-12)))
        asp = np.array(asp); val = np.bincount([len(v.link_edges) for v in _bm.verts], minlength=8)
        print("T_RG   non-quads at %s | zero-area faces %d at %s | aspect median %.2f p95 %.2f, over 3:1 %.1f%% | poles: valence3 %d valence5 %d valence6+ %d of %d verts" % (
            [tuple(np.round(f.calc_center_median(), 2)) for f in nq[:6]], len(za), [tuple(np.round(f.calc_center_median(), 2)) for f in za[:4]],
            np.median(asp), np.percentile(asp, 95), 100 * (asp > 3).mean(), val[3], val[5], val[6:].sum(), len(_bm.verts)))
        if os.environ.get("ZA"):
            lay_ = _bm.verts.layers.int.get("rb_joint_ring")
            for f in za[:6]:
                print("T_RG   ZA face", [(tuple(np.round(np.array(v.co) * 1000, 2)), v[lay_] if lay_ else None, len(v.link_edges)) for v in f.verts])
        _bm.free()
        for r in res:
            print("T_RG    %-34s %s  loop %3d edges, off-plane %s of an edge" % (r["label"], "RING" if r["ok"] else ("near" if r["found"] else "none"),
                  r["n"], "-" if r["max_off"] is None else "%.2f" % (r["max_off"] / r["ell"])))
        if os.environ.get("OUT") and snap:
            import math
            from mathutils import Vector
            out = os.environ["OUT"]; os.makedirs(out, exist_ok=True)
            for o in bpy.data.objects:
                o.hide_render = o is not low
            # ring edges as a separate dark tube mesh so they stand out
            import bmesh
            bm = bmesh.new(); bm.from_mesh(low.data)
            lay = bm.verts.layers.int.get("rb_joint_ring")
            ring = bmesh.new()
            if lay is not None:
                m = {}
                for e in bm.edges:
                    if e.verts[0][lay] and e.verts[1][lay]:
                        vs = [m.setdefault(v.index, ring.verts.new(low.matrix_world @ v.co)) for v in e.verts]
                        ring.edges.new(vs)
            rme = bpy.data.meshes.new("ringviz"); ring.to_mesh(rme); ro = bpy.data.objects.new("ringviz", rme); bpy.context.scene.collection.objects.link(ro)
            sk = ro.modifiers.new("s", "SKIN")
            for v in rme.skin_vertices[0].data: v.radius = (0.0016, 0.0016)
            mat = bpy.data.materials.new("r"); mat.diffuse_color = (0.9, 0.1, 0.05, 1); rme.materials.append(mat)
            for m_ in list(low.modifiers):
                if m_.type == "WIREFRAME": low.modifiers.remove(m_)
            w = low.modifiers.new("w", "WIREFRAME"); w.thickness = 0.0007; w.use_replace = False; w.material_offset = 1
            mb = bpy.data.materials.new("b"); mb.diffuse_color = (0.75, 0.75, 0.78, 1); mk = bpy.data.materials.new("k"); mk.diffuse_color = (0.05, 0.05, 0.05, 1)
            low.data.materials.clear(); low.data.materials.append(mb); low.data.materials.append(mk)
            sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = sc.render.resolution_y = 1400
            sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "MATERIAL"
            if sc.world is None: sc.world = bpy.data.worlds.new("w")
            sc.world.color = (0.9, 0.9, 0.9)
            cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"
            V = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices]); mid = (V.min(0) + V.max(0)) / 2; h = V[:, 2].max() - V[:, 2].min()
            views = {"full": (mid, h * 1.08, (0, -3, 0), (math.pi / 2, 0, 0)), "legs": (mid + np.array([0, 0, -h * .25]), h * .55, (0, -3, 0), (math.pi / 2, 0, 0)),
                     "arm": (mid + np.array([h * .3, 0, h * .3]), h * .42, (0, -3, 0), (math.pi / 2, 0, 0)),
                     "back": (mid, h * 1.08, (0, 3, 0), (math.pi / 2, 0, math.pi)), "torso": (mid + np.array([0, 0, h * .22]), h * .5, (0, -3, 0), (math.pi / 2, 0, 0))}
            for nm, (c_, sz, off, rot) in views.items():
                cam.ortho_scale = sz; co.location = Vector(c_) + Vector(off); co.rotation_euler = rot
                sc.render.filepath = os.path.join(out, "%s_%s.png" % (eng.lower(), nm)); bpy.ops.render.render(write_still=True)
            bpy.data.objects.remove(ro)
        # symmetry of the result
        if "X" in s.symmetry:
            from mathutils.kdtree import KDTree as _K
            VV = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices]); kd_ = _K(len(VV))
            for i_, p_ in enumerate(VV): kd_.insert(p_, i_)
            kd_.balance(); x0 = (VV[:, 0].min() + VV[:, 0].max()) / 2
            g = np.array([kd_.find((2 * x0 - p_[0], p_[1], p_[2]))[2] for p_ in VV])
            print("T_RG   mirror gap: max %.4f mm, verts off by >0.01 mm: %d" % (g.max() * 1000, (g > 1e-5).sum()))
