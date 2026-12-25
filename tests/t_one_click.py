"""One click: import a model, let the watcher pick it up and load the recommendation, press Game-Ready.
blender -b --python tests/t_one_click.py -- <model.glb>"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
retopo_bake.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
retopo_bake._watch()
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
ms = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.endswith("_low")]
bpy.context.view_layer.objects.active = max(ms, key=lambda o: len(o.data.vertices))
retopo_bake._watch()
print("T_OC picked %s as %s: %s" % (rb.source.name, rb.detected_kind, rb.profile_summary.replace("\n", " / ")), flush=True)
rb.res = "1024"; rb.export_dir = os.environ.get("OUT", "/tmp")
t = time.time()
r = bpy.ops.rb.game_ready()
while rb.busy and time.time() - t < 1500:
    time.sleep(0.5)
low = rb.lowpoly
print("T_OC game_ready %s in %.0fs | status: %s | result: %s, %s faces" % (r, time.time() - t, rb.status, low.name if low else None, len(low.data.polygons) if low else "-"))
