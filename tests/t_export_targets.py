"""Every export target on a small retopo of Morna (rigged): files exist, contents plausible.
blender -b --python tests/t_export_targets.py -- morna.glb"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from retopo_bake.core import pipeline, export, rig
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(target_faces=2500, name="morna", auto_optimize=False, heal=False, intent=False, symmetry="")
low, rep = pipeline.step_retopo(src, s)
pipeline.step_uv(low, s)
d = tempfile.mkdtemp()
for t in export.TARGETS:
    path, warn = export.export_for(t, low, os.path.join(d, "morna.glb"), "GLB", extra=None)
    print("T_EXP", t, os.path.basename(path), os.path.getsize(path), "bytes", warn)
    assert os.path.isfile(path) and os.path.getsize(path) > 1000
print("T_EXP files", sorted(os.listdir(d)))
