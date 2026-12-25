"""Heal operators through the addon registration. blender -b --python tests/t_heal_ops.py -- [chair.glb]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, retopo_bake
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register()
bpy.ops.import_scene.gltf(filepath=args[0] if args else os.path.join(here, "Chair_multi_retopo.glb"))
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
rb = bpy.context.scene.rb
rb.source = src; rb.heal = True
print("T_HOPS detect", bpy.ops.rb.heal_detect())
assert src.vertex_groups.get("RB_Heal")
print("T_HOPS preview", bpy.ops.rb.heal_preview())
assert bpy.data.objects.get(src.name + "_heal")
print("T_HOPS clear", bpy.ops.rb.heal_clear())
assert src.vertex_groups.get("RB_Heal") is None and bpy.data.objects.get(src.name + "_heal") is None
print("T_HOPS OK")
