"""Which hot-spot rings does QuadWild's quantiser survive? (diagnostic) QW_LINUX=... blender -b --python tests/t_qw_rings.py -- morna.glb"""
import os, sys, tempfile, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, quadwild, qwengine, symmetry, intent
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(intent=True, intent_deform=True)
loops = intent.hot_loops(src, s, log=lambda *a: None)
base, info = symmetry.symmetrize(src, 0, "AUTO", log=lambda *a: None)
loops = intent.mirror_loops(loops, info["plane"], info["side"], 0)
print("T_RG loops", [(i, q["label"]) for i, q in enumerate(loops)])
def attempt(sel):
    w = base.copy(); w.data = base.data.copy(); bpy.context.scene.collection.objects.link(w)
    ok, inf = qwengine.quadrangulate_half(w, 8000, loops=[loops[i] for i in sel], log=lambda *a: None)
    n = len(w.data.polygons) if ok else 0
    bpy.data.objects.remove(w)
    return ok, n, inf.get("error", "")[:60]
for i in (0, 2, 6):
    print("T_RG single", i, loops[i]["label"], attempt([i]))
