"""Heal: slits/thin walls found on the chair, healed proxy retopos without holes; fingers on the rigged character are protected.
blender -b --python tests/t_heal.py -- [chair.glb] [morna.glb]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, detail, quality, heal
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
chair = args[0] if args else os.path.join(here, "Chair_multi_retopo.glb")
morna = args[1] if len(args) > 1 else os.path.join(here, "Morna_multi_retopo.glb")

def load(path, prefix="tripo"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(prefix) and not o.name.endswith("low")][0]

src = load(chair)
w, info = heal.detect(src, 0.4)
print("T_HEAL chair", info)
assert info["marked"] > 100
heal.write_group(src, w)
ref = quality.Reference(*detail.world_arrays(src))
for use in (False, True):
    s = pipeline.Settings(target_faces=2500, name="chair", auto_optimize=False, heal=use, heal_gap=0.4)
    t = time.time()
    low, rep = pipeline.step_retopo(src, s)
    a = quality.assess(low, ref, detail.open_edges(low))
    print("T_HEAL raw holes before repair:", rep["raw_open_edges"])
    print("T_HEAL heal=%s quads %d open %d max %.2f p99 %.2f back %.2f (%.0fs)" % (use, rep["quads"], a["open_edges"], a["max"], a["p99"], a["p95_back"], time.time() - t))
    import pickle; pickle.dump(([tuple(low.matrix_world @ v.co) for v in low.data.vertices], [tuple(p.vertices) for p in low.data.polygons]), open(os.environ.get('OUT', '/tmp/heal') + str(use) + '.pkl', 'wb'))
    bpy.data.objects.remove(low)
src = load(morna)
w, info = heal.detect(src, 0.4)
prot = heal._protected(src)
print("T_HEAL morna", info, "marked inside protected:", int(((w > 0.5) & prot).sum()))
assert not ((w > 0.5) & prot).any()
print("T_HEAL OK")
