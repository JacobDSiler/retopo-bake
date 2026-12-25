"""Addon-level test in background mode: register, run each operator, check results."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import retopo_bake
S = os.environ.get("RB_SCRATCH", os.path.join(os.environ.get("TEMP", "/tmp"), "rb_test_")) 
retopo_bake.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register() if not hasattr(bpy.types.Scene, "rb") else None
bpy.ops.import_scene.gltf(filepath=os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test-models", "morna-high.glb")))
src = [o for o in bpy.data.objects if o.type == "MESH"][0]
sc = bpy.context.scene
rb = sc.rb
rb.source = src
rb.asset_name = "morna"
rb.res = os.environ.get("RES", "1024")
rb.target_faces = int(os.environ.get("TARGET", 5000))
rb.samples_ao = 8; rb.samples_geo = 2
rb.outdir = os.environ.get("OUTDIR", S + "out")
rb.pass_thickness = True; rb.pass_id = True; rb.pass_curvature = True
rb.jpeg_base = True
bpy.context.view_layer.objects.active = src
print("STEP retopo", bpy.ops.rb.retopo()); print(rb.rep_retopo); print(rb.rep_dev)
print("STEP uv", bpy.ops.rb.uv()); print(rb.rep_uv)
print("STEP bake", bpy.ops.rb.bake()); print(rb.rep_bake)
print("EXPORT", rb.last_export, os.path.exists(rb.last_export) and os.path.getsize(rb.last_export))
print("STATUS", rb.status)
bpy.ops.wm.save_as_mainfile(filepath=S + "t_addon_bg.blend")
