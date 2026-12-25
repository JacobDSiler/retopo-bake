"""Basic mode: picking a model detects it and loads the recommended settings; the watcher picks up a new import.
blender -b --python tests/t_basic_ui.py -- <folder with test .glb files>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
retopo_bake.register()
T = sys.argv[sys.argv.index("--") + 1].rstrip("/\\") + os.sep
rb = bpy.context.scene.rb
def state(tag):
    print("T_UI %-28s source %-22s kind %-9s (choice %s) quads %-6d engine %-10s symX %-5s loops %-5s intent %-5s auto %-5s res %s | %s" % (
        tag, rb.source.name[:22] if rb.source else None, rb.detected_kind, rb.asset_kind, rb.target_faces, rb.engine, rb.sym_x, rb.intent_loops, rb.intent, rb.auto_optimize, rb.res, rb.profile_summary.replace("\n", " / ")[:150]), flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
print("T_UI watcher registered:", bpy.app.timers.is_registered(retopo_bake._watch))
retopo_bake._watch()                                   # first tick: remembers what is there
bpy.ops.import_scene.gltf(filepath=T + "Chair_multi_retopo.glb")
retopo_bake._watch(); state("after importing the chair")
rb.detail_level = "HIGH"; state("detail High")
rb.detail_level = "LOW"; state("detail Light")
rb.detail_level = "STANDARD"; rb.asset_kind = "ACCESSORY"; state("user says Accessory")
bpy.ops.import_scene.gltf(filepath=T + "Morna_multi_retopo.glb")
body = max([o for o in bpy.context.selected_objects if o.type == "MESH" and not o.name.endswith("_low")], key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = body
retopo_bake._watch(); state("after importing Morna")
print("T_UI redetect:", bpy.ops.rb.redetect())
# every panel draws without error (poll + draw with a stand-in layout is not possible headless; check registration)
print("T_UI panels:", [c.__name__ for c in retopo_bake.panels._classes], "advanced shown:", retopo_bake.panels.RB_PT_retopo.poll(bpy.context))
rb.ui_advanced = True; print("T_UI advanced on ->", retopo_bake.panels.RB_PT_retopo.poll(bpy.context))
