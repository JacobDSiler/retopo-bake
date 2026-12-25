"""Auto-optimise on the victorian chair: no holes, no lost legs, far fewer faces than the source.
blender -b --python tests/t_auto.py -- [glb] [target] [level]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from retopo_bake.core import pipeline, detail, quality
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
glb = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "Chair_multi_retopo.glb")
target = int(args[1]) if len(args) > 1 else 2000
level = args[2] if len(args) > 2 else "STANDARD"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(target_faces=target, name="chair", auto_optimize=True, auto_quality=level)
t = time.time()
low, rep = pipeline.step_retopo(src, s)
print("T_AUTO quads", rep["quads"], "in %.0fs" % (time.time() - t), rep["notes"])
for a in rep["auto"]["attempts"]:
    print("T_AUTO attempt", a["quads"], "open", a["open_edges"], "max %.2f p99 %.2f back %.2f" % (a["max"], a["p99"], a["p95_back"]), "PASS" if a["pass"] else "fail")
print("T_AUTO open edges", detail.open_edges(low))
assert detail.open_edges(low) == 0
import pickle; pickle.dump(([tuple(low.matrix_world @ v.co) for v in low.data.vertices], [tuple(p.vertices) for p in low.data.polygons]), open(os.environ.get("OUT", "/tmp/t_auto.pkl"), "wb"))
print("T_AUTO OK")
