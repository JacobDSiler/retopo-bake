"""Every long step as its own background task: retopo, UV, bake, measure, export - one after another on the same
result, the way the Advanced buttons run them. The result object is replaced in place each time.
blender -b --python tests/t_background_steps.py -- <model.glb>"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
from retopo_bake import jobs, props, ops
from retopo_bake.core import rig, bake as bake_mod
retopo_bake.register()
args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
retopo_bake._watch()
bpy.ops.import_scene.gltf(filepath=args[0])
for o in list(bpy.data.objects):
    if o.name.endswith("_low") or o.name.startswith("Icosphere"): bpy.data.objects.remove(o)
ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.context.view_layer.objects.active = max(ms, key=lambda o: len(o.data.vertices))
retopo_bake._seen = None; retopo_bake._watch()
rb.res = "1024"; rb.outdir = os.environ.get("OUT", "/tmp/rb_bgs")
src = rb.source
def census(): return (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images), len(bpy.data.armatures))
def run(task, **kw):
    t = time.time(); worst = 0.0
    jobs.start(bpy.context.scene, task, props.settings_to_pipeline(rb, "steps"), **kw)
    while jobs.running() and time.time() - t < 1500:
        time.sleep(0.3); t1 = time.time(); jobs._poll(); worst = max(worst, time.time() - t1)
    low = rb.lowpoly
    print("T_BS %-8s %4.0fs slowest tick %.3fs | %s | low %s uv %s mats %s groups %d arm %s | obj/mesh/mat/img/arm %s" % (
        task, time.time() - t, worst, rb.status, low.name if low else None, bool(low and low.data.uv_layers), [m.name for m in low.data.materials] if low else None,
        len(low.vertex_groups) if low else 0, (rig.find_armature(low).name if low and rig.find_armature(low) else None), census()), flush=True)
    return low
print("T_BS start census", census(), "target", src.name, rb.detected_kind)
low = run("retopo", src=src) if not os.environ.get("HEALONLY") else None
if low is not None:
    marker = bpy.data.objects.new("points_at_low", None); bpy.context.scene.collection.objects.link(marker); marker.parent = low
    low = run("uv", low=low)
    print("T_BS   a child of the old result now follows the new one:", marker.parent is low, "| report:", rb.rep_uv[:60])
    low[retopo_bake.core_config.SOURCE_KEY] = src.name
    low = run("bake", src=src, low=low, dev_world=rb.dev_world, auto_export=False)
    print("T_BS   bake report:", rb.rep_bake.replace("\n", "; ")[:160])
    low = run("bake", src=src, low=low, dev_world=rb.dev_world, auto_export=False)
    print("T_BS   re-bake leaves no duplicate materials/images:", [m.name for m in bpy.data.materials if "steps" in m.name], [i.name for i in bpy.data.images if "steps" in i.name])
    rb.rep_dev = ""; run("measure", src=src, low=low); print("T_BS   deviation:", rb.rep_dev)
    s = props.settings_to_pipeline(rb, "steps")
    run("export", low=low); print("T_BS   exported:", rb.last_export, os.path.exists(rb.last_export) and os.path.getsize(rb.last_export))
from retopo_bake.core import heal
g = src.vertex_groups.get(heal.GROUP)
if g: src.vertex_groups.remove(g)
run("heal_detect", src=src); w = heal.read_group(src); print("T_BS   heal marks on the source:", int((w > 0).sum()) if w is not None else None)
run("heal_preview", src=src); print("T_BS   preview object:", [o.name for o in bpy.data.objects if o.name.endswith("_heal")], "| result slot still", rb.lowpoly.name if rb.lowpoly else None)
