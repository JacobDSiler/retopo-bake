import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, quadwild
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(target_faces=6000, name="m", auto_optimize=False, heal=True, intent=True, detail_aware=True, engine="QUADWILD", engine_field=False, symmetry="X")
low, rep = pipeline.step_retopo(src, s)
print("T_UV retopo", rep["method"], rep["quads"], "nosym" in str(low.keys()))
r = pipeline.step_uv(low, s)
uv = low.data.uv_layers.active
print("T_UV uv layer", uv.name if uv else None, "report", {k: (v if not isinstance(v, (list, dict)) else '...') for k, v in (r or {}).items()} if isinstance(r, dict) else r)
U = np.array([tuple(l.uv) for l in uv.data])
print("T_UV uv range", U.min(0).round(3), U.max(0).round(3), "n loops", len(U))
