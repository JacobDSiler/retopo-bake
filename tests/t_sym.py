"""X-mirrored game-ready on the rigged Morna: seam closed, topology mirrored, base colour baked from the source.
blender -b --python tests/t_sym.py -- [glb]"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
import retopo_bake
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
glb = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "Morna_multi_retopo.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register()
bpy.ops.import_scene.gltf(filepath=glb)
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo_node") and not o.name.endswith("low")][0]
for o in list(bpy.data.objects):
    if o.type == "MESH" and o is not src:
        bpy.data.objects.remove(o)
out = tempfile.mkdtemp(prefix="rb_sym_")
rb = bpy.context.scene.rb
rb.source = src; rb.outdir = out; rb.res = "1024"; rb.target_faces = 6000; rb.sym_x = True; rb.rig_copy = bool(os.environ.get("COPY")); rb.wrap_source = bool(os.environ.get("WRAP"))
rb.uv_pack_res = "512"; rb.pass_ao = False; rb.pass_roughness = False; rb.pass_metallic = False; rb.samples_geo = 1
print("RUN", bpy.ops.rb.game_ready())
low = [o for o in bpy.data.objects if o.name.endswith("_low")][0]
from retopo_bake.core import detail
print("T_SYM open edges", detail.open_edges(low), "quads", sum(1 for p in low.data.polygons if len(p.vertices) == 4), "of", len(low.data.polygons))
print("T_SYM out", out, os.listdir(out))
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "sym.blend"))
assert detail.open_edges(low) == 0
from retopo_bake.core import rig, skin_check
arm = rig.find_armature(low)
print("T_SYM armature", arm.name, "own copy", arm.name.endswith("_rig"), "groups", len(low.vertex_groups))
r = skin_check.check(bpy.data.objects[low["rb_source"]], low, arm)
assert max(p["max"] for p in r["poses"]) < 0.01, "skinning drifts more than 1 cm"
print("T_SYM OK")
