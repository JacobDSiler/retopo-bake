"""Detail-aware retopo on the rigged Morna: hands/feet/head regions found, fingers kept.
blender -b --python tests/t_detail.py -- [glb] [target_faces]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from retopo_bake.core import pipeline, config
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
glb = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "Morna_multi_retopo.glb")
target = int(args[1]) if len(args) > 1 else 6000
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo_node")][0]
s = pipeline.Settings(target_faces=target, name="morna", symmetry=os.environ.get("SYM", ""),
                       wrap_source=bool(os.environ.get("WRAP")), wrap_symmetric=bool(os.environ.get("WRAPSYM")))
t = time.time()
low, rep = pipeline.step_retopo(src, s)
print("T_DETAIL deviation", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep["deviation"].items() if not isinstance(v, (list, dict))})
print("T_DETAIL quads", rep["quads"], "in %.0fs" % (time.time() - t), rep["notes"])
for d in rep.get("detail", []):
    print("T_DETAIL", d["label"], "p90 %.2fmm" % (1000 * d["dev_p90"]), "gaps", d["gaps"], "bridged", d["bridged"])
if rep.get("wrap"): print("T_DETAIL wrap", {k: round(v, 5) for k, v in rep["wrap"].items()})
assert rep.get("detail"), "no detail regions found"
if os.environ.get("SYM"):
    print("T_DETAIL seam open edges", rep["seam_open_edges"])
    import numpy as np
    from mathutils.kdtree import KDTree
    P = np.array([tuple(v.co) for v in low.data.vertices]); kd = KDTree(len(P)); [kd.insert(tuple(p), i) for i, p in enumerate(P)]; kd.balance()
    R = P.copy(); R[:, 0] = 2 * (P[:, 0].min() + P[:, 0].max()) / 2 - R[:, 0]
    d = np.array([kd.find(tuple(p))[2] for p in R])
    print("T_DETAIL mirror pairs within 0.1mm: %.1f%%" % (100 * (d < 1e-4).mean()))
low.name = "RESULT"
import pickle, numpy as np
pickle.dump(([tuple(low.matrix_world @ v.co) for v in low.data.vertices], [tuple(p.vertices) for p in low.data.polygons]), open(os.environ.get("OUT", "/tmp/t_detail.pkl"), "wb"))
if os.environ.get("SYM"):
    assert rep["seam_open_edges"] <= 4, "seam not closed: %d open edges" % rep["seam_open_edges"]
print("T_DETAIL OK")
