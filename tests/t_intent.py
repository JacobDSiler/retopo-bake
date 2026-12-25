"""Intent: deformation map from the rig -> blobs -> density; compare with/without on Morna.
blender -b --python tests/t_intent.py -- [morna.glb]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, detail, intent, rig
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0] if args else os.path.join(here, "Morna_multi_retopo.glb"))
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
arm = rig.find_armature(src)
t = time.time()
strain, per = intent.rig_strain(src, arm)
w = intent.normalise(strain)
print("T_INTENT map %.1fs: %d verts, >0.35: %d, >0.7: %d" % (time.time() - t, len(w), (w > .35).sum(), (w > .7).sum()))
V, F = detail.world_arrays(src)
diag = float(np.linalg.norm(V.max(0) - V.min(0)))
bl = intent.blobs(V, w, diag)
for b in bl:
    print("T_INTENT blob", np.round(b["c"], 3), "R %.3f" % b["R"], "x%.2f" % b["m"])
assert 3 <= len(bl) <= 24
# which bones sit near the strongest blobs
bones = [(b.name, np.array(arm.matrix_world @ b.head_local)) for b in arm.data.bones]
for b in bl[:8]:
    n = min(bones, key=lambda nb: np.linalg.norm(nb[1] - b["c"]))
    print("T_INTENT blob near bone", n[0], "dist %.3f" % np.linalg.norm(n[1] - b["c"]))
def edge_near(low, c, R):
    me = low.data; mw = low.matrix_world; L = []
    P = np.array([tuple(mw @ v.co) for v in me.vertices])
    for p in me.polygons:
        vs = list(p.vertices)
        if np.linalg.norm(P[vs].mean(0) - c) < R:
            for a, b2 in zip(vs, vs[1:] + vs[:1]):
                L.append(np.linalg.norm(P[a] - P[b2]))
    return np.mean(L) if L else float("nan")
res = {}
for use in (False, True):
    s = pipeline.Settings(target_faces=6000, name="m", auto_optimize=False, heal=False, intent=use, detail_aware=True)
    t = time.time()
    low, rep = pipeline.step_retopo(src, s)
    res[use] = [edge_near(low, b["c"], b["R"]) for b in bl[:8]]
    print("T_INTENT intent=%s quads %d %.0fs notes %s" % (use, rep["quads"], time.time() - t, rep["notes"]))
    bpy.data.objects.remove(low)
for b, a, c in zip(bl[:8], res[False], res[True]):
    print("T_INTENT blob %s mean edge %.1f -> %.1f mm (%.0f%%)" % (np.round(b["c"], 2), a * 1000, c * 1000, 100 * (c / a - 1)))
gain = np.nanmean([c / a for a, c in zip(res[False], res[True])])
print("T_INTENT mean edge ratio in blobs %.2f" % gain)
assert gain < 0.95
# painted group wins over the measured map
import retopo_bake
retopo_bake.register()
bpy.context.scene.rb.source = src
bpy.context.scene.rb.intent_humanoid = False
assert bpy.ops.rb.intent_analyse() == {"FINISHED"}
g = intent.read_painted(src)
assert g is not None and (g > 0.35).sum() > 500
print("T_INTENT group written: %d verts" % (g > 0.35).sum())
paint = np.zeros(len(src.data.vertices))
for v in src.data.vertices:
    q = src.matrix_world @ v.co
    if abs(q.x) < 0.05 and 0.1 < q.z < 0.2: paint[v.index] = 1.0
intent.write_group(src, paint)
s = pipeline.Settings(target_faces=3000, name="m", auto_optimize=False, heal=False, intent=True, detail_aware=False)
ir, w = intent.regions(src, s)
print("T_INTENT painted blobs:", [(np.round(b["c"], 2).tolist(), round(b["R"], 3)) for b in ir])
assert paint.sum() > 50 and ir and all(abs(b["c"][0]) < 0.12 for b in ir)
assert bpy.ops.rb.intent_clear() == {"FINISHED"} and intent.read_painted(src) is None
# mirrored run
s = pipeline.Settings(target_faces=4000, name="m", symmetry="X", auto_optimize=False, heal=False, intent=True, detail_aware=True)
low, rep = pipeline.step_retopo(src, s)
print("T_INTENT sym quads %d seam open %s" % (rep["quads"], rep.get("seam_open_edges")))
assert rep.get("seam_open_edges", 0) == 0
print("T_INTENT OK")
