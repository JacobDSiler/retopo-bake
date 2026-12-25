import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, quadwild, detail
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
Ps = detail.world_arrays(src)[0]
s = pipeline.Settings(target_faces=13000, name="m", auto_optimize=False, heal=True, intent=True, detail_aware=True, engine="QUADWILD", engine_field=False, symmetry="X")
low, rep = pipeline.step_retopo(src, s)
P = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices])
print("T_ST src bbox", Ps.min(0).round(3), Ps.max(0).round(3))
print("T_ST low bbox", P.min(0).round(3), P.max(0).round(3))
from mathutils.bvhtree import BVHTree
F = detail.world_arrays(src)[1]
t = BVHTree.FromPolygons([tuple(map(float, v)) for v in Ps], [tuple(int(i) for i in f) for f in F])
dist = np.array([t.find_nearest(tuple(map(float, p)))[3] for p in P])
bad = np.argsort(-dist)[:6]
print("T_ST worst vert dists", dist[bad].round(4), "diag", np.linalg.norm(Ps.max(0) - Ps.min(0)).round(3))
print("T_ST worst vert pos", P[bad[:3]].round(3))
vd = {v.index: [e for e in v.link_edges] for v in []}
import bmesh
bm = bmesh.new(); bm.from_mesh(low.data)
L = np.array([e.calc_length() for e in bm.edges]); print("T_ST edge len med/max", np.median(L).round(4), L.max().round(4), "n>10*med", int((L > 10 * np.median(L)).sum()))
