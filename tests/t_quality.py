"""Quality levels set the clean-up options. blender -b --python tests/t_quality.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, retopo_bake
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register()
rb = bpy.context.scene.rb
rb.auto_quality = "DRAFT"
assert not (rb.heal or rb.hidden_cull or rb.wrap_source)
rb.auto_quality = "HIGH"
assert rb.heal and rb.heal_scope == "ALL" and rb.hidden_cull and rb.wrap_source and rb.heal_voxel > 0
rb.auto_quality = "STANDARD"
assert rb.heal and rb.heal_scope == "MARKED" and not rb.hidden_cull and not rb.wrap_source
print("T_QUALITY OK")
