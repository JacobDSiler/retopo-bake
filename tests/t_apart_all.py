"""HIGH-style heal (scope ALL): the thigh gap must stay open. blender -b --python tests/t_apart_all.py -- morna.glb"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, detail
from mathutils.bvhtree import BVHTree
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
V, F = detail.world_arrays(src)
t = BVHTree.FromPolygons([tuple(map(float, v)) for v in V], [tuple(int(i) for i in f) for f in F])
for scope in ("MARKED", "ALL"):
    s = pipeline.Settings(target_faces=8000, name="m" + scope, auto_optimize=False, heal=True, heal_scope=scope, intent=False, symmetry="")
    low, rep = pipeline.step_retopo(src, s)
    P = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices])
    d = np.array([t.find_nearest(Vector(p.tolist()))[3] for p in P])
    lo = V[:, 2].min() + 0.0
    print("T_APART %s quads %d worst %.1f mm, verts >3mm off the source: %d" % (scope, rep["quads"], d.max() * 1000, int((d > 0.003).sum())))
    bpy.data.objects.remove(low)
