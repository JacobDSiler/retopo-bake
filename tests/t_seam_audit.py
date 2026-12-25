"""Run Morna through step_retopo with X symmetry and audit the centre-line seam: open/non-manifold edges and sliver faces near x=0.
QW_LINUX=... blender -b --python tests/t_seam_audit.py -- model.glb   (env ENGINES, AUTO, HEAL, TARGET)"""
import os, sys, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from retopo_bake.core import pipeline, quadwild
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
for eng in os.environ.get("ENGINES", "QUADRIFLOW,QUADWILD").split(","):
    s = pipeline.Settings(target_faces=int(os.environ.get("TARGET", 12000)), name="a_" + eng, auto_optimize=os.environ.get("AUTO", "0") == "1",
                          heal=os.environ.get("HEAL", "1") == "1", intent=True, detail_aware=True, engine=eng, symmetry="X", spread_limbs=os.environ.get("SPREAD", "1") == "1")
    t = time.time(); low, rep = pipeline.step_retopo(src, s)
    bm = bmesh.new(); bm.from_mesh(low.data); bm.transform(low.matrix_world)
    V = np.array([v.co[:] for v in bm.verts]); cx = (V[:, 0].min() + V[:, 0].max()) / 2
    A = np.array([f.calc_area() for f in bm.faces]); med = np.median(A)
    sl = [f for f in bm.faces if f.calc_area() < 0.02 * med]
    near = lambda f: abs(np.mean([v.co.x for v in f.verts]) - cx) < 0.002
    bad = [e for e in bm.edges if len(e.link_faces) != 2]
    nbad = sum(1 for e in bad if abs((e.verts[0].co.x + e.verts[1].co.x) / 2 - cx) < 0.002)
    print("T_SEAM %s method %s quads %d | slivers %d (on seam %d) | bad edges %d (on seam %d) | notes %s %.0fs" % (
        eng, rep["method"], rep["quads"], len(sl), sum(1 for f in sl if near(f)), len(bad), nbad, rep["notes"], time.time() - t))
    for e in bad:
        m = (e.verts[0].co + e.verts[1].co) / 2
        print("T_SEAM   bad edge (%d faces) at x-cx %.5f y %.3f z %.3f len %.2fmm" % (len(e.link_faces), m.x - cx, m.y, m.z, e.calc_length() * 1000))
    for f in sl[:6]:
        c = f.calc_center_median(); print("T_SEAM   sliver area %.2e (med %.2e) verts %d at x-cx %.5f z %.3f" % (f.calc_area(), med, len(f.verts), c.x - cx, c.z))
    if os.environ.get("FAR"):
        from mathutils.bvhtree import BVHTree as _T
        dg = bpy.context.evaluated_depsgraph_get(); t_ = _T.FromObject(src, dg)
        W = [low.matrix_world @ v.co for v in low.data.vertices]; mi = src.matrix_world.inverted()
        dd = np.array([t_.find_nearest(mi @ p)[3] for p in W]); far = np.nonzero(dd > 0.05)[0]
        print("T_SEAM   FAR verts >5cm from source: %d of %d; bbox low %s %s" % (len(far), len(W), np.array(W).min(0).round(2), np.array(W).max(0).round(2)))
        for i in far[:6]: print("T_SEAM   FAR", i, tuple(round(x, 3) for x in W[i]), round(float(dd[i]), 3), "link faces", sum(1 for p in low.data.polygons if i in p.vertices))
