"""Game-Ready in the background worker: the scene stays untouched and free while it runs, stopping works at once,
the result arrives hooked to the user's own armature.
blender -b --python tests/t_background_job.py -- <model.glb> [STOP]     (env QW_LINUX for the Linux QuadWild build)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
from retopo_bake import jobs, props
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
rb.res = "1024"; rb.outdir = os.environ.get("OUT", "/tmp/rb_bg"); rb.engine = os.environ.get("ENGINE", rb.engine)
src = rb.source
print("T_BG target %s (%s), %d objects, %d armatures" % (src.name, rb.detected_kind, len(bpy.data.objects), len(bpy.data.armatures)), flush=True)
n_obj, n_arm = len(bpy.data.objects), len(bpy.data.armatures)
t = time.time()
jobs.start(bpy.context.scene, "game_ready", props.settings_to_pipeline(rb, "bgtest"), src=src, auto_export=rb.auto_export)
print("T_BG hand-over took %.2fs; busy %s" % (time.time() - t, rb.busy), flush=True)
worst, seen, stop_at = 0.0, [], (8.0 if len(args) > 1 and args[1] == "STOP" else None)
while jobs.running() and time.time() - t < 1500:
    time.sleep(0.4)
    if stop_at and time.time() - t > stop_at:
        pid = jobs.JOB["proc"].pid; d = jobs.JOB["dir"]
        jobs.cancel(); stop_at = None
        t1 = time.time(); jobs._poll()
        time.sleep(0.5)
        alive = os.path.exists("/proc/%d" % pid) and open("/proc/%d/stat" % pid).read().split()[2] != "Z"
        print("T_BG STOP: took %.2fs, worker still alive %s, job folder removed %s, status %r, busy %s, objects %d (was %d)" % (
            time.time() - t1 - 0.5, alive, not os.path.exists(d), rb.status, rb.busy, len(bpy.data.objects), n_obj))
        break
    t1 = time.time(); jobs._poll(); worst = max(worst, time.time() - t1)
    if rb.status not in seen:
        seen.append(rb.status); print("T_BG   %5.0fs %3.0f%% %s | %s" % (time.time() - t, rb.progress * 100, rb.status, rb.status_detail[:70]), flush=True)
low = rb.lowpoly
if low:
    from retopo_bake.core import rig
    arm = rig.find_armature(low); sarm = rig.find_armature(src)
    print("T_BG result %s: %d faces, in scene %s, material %s, images %s, armature %s (same as source's: %s), groups %d, armatures in file %d (was %d), objects +%d" % (
        low.name, len(low.data.polygons), low.name in bpy.context.scene.objects, low.data.materials[0].name if low.data.materials else None,
        [im.name for im in bpy.data.images if im.filepath and "bgtest" in im.filepath][:6], arm.name if arm else None, arm is sarm, len(low.vertex_groups), len(bpy.data.armatures), n_arm, len(bpy.data.objects) - n_obj))
    print("T_BG reports: %s | %s | %s | export %s" % (rb.rep_retopo.split(chr(10))[0], rb.rep_uv[:50], rb.rep_bake.replace(chr(10), "; ")[:120], rb.last_export))
print("T_BG final: status %r busy %s; slowest tick in this Blender %.3fs; total %.0fs" % (rb.status, rb.busy, worst, time.time() - t))
