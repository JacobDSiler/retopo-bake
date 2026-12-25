"""The target follows the user: cleared when deleted, picked up on import only when no target is set.
blender -b --python tests/t_target_follow.py -- <folder with test .glb files>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
retopo_bake.register()
T = sys.argv[sys.argv.index("--") + 1].rstrip("/\\") + os.sep
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
ok = True
def check(tag, cond):
    global ok; ok &= bool(cond)
    print("T_TF %-58s %s | target %s kind %r" % (tag, "OK" if cond else "WRONG", rb.source.name[:24] if rb.source else None, rb.detected_kind), flush=True)
retopo_bake._watch()
bpy.ops.import_scene.gltf(filepath=T + "Chair_multi_retopo.glb"); retopo_bake._watch()
chair = rb.source
check("import with no target -> the import becomes the target", chair is not None and rb.detected_kind == "PROP")
bpy.ops.import_scene.gltf(filepath=T + "Morna_multi_retopo.glb"); retopo_bake._watch()
check("second import while a target is set -> target kept", rb.source is chair)
bpy.data.objects.remove(chair); retopo_bake._watch()
check("target deleted -> no target, summary cleared", rb.source is None and rb.detected_kind == "" and rb.profile_summary == "")
retopo_bake._watch()
check("stays empty (does not grab another model by itself)", rb.source is None)
bpy.ops.import_scene.gltf(filepath=T + "morna-base-layer-8k.glb"); retopo_bake._watch()
check("import with no target -> rigged character picked", rb.source is not None and rb.detected_kind == "CHAR_RIG" and not rb.source.name.endswith("_low"))
src = rb.source; bpy.ops.object.select_all(action="DESELECT"); src.select_set(True); bpy.context.view_layer.objects.active = src
bpy.ops.object.delete(); retopo_bake._watch()
check("deleted with X in the viewport -> no target", rb.source is None)
bpy.ops.ed.undo_push(message="x")
print("T_TF", "ALL OK" if ok else "FAILURES")
