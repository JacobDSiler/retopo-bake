"""The Restart Blender button: what it would launch, that it saves first when asked, never quits on a failed save,
and refuses while a job runs. Nothing is really launched or quit.   blender -b --python tests/t_restart.py"""
import os, sys, subprocess, tempfile
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retopo_bake
retopo_bake.register()
from retopo_bake import ops, jobs
calls, quits = [], []
subprocess.Popen = lambda cmd, **k: calls.append((cmd, k))
bpy.app.timers.register = lambda fn, **k: quits.append(fn)
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print("T_RS %-58s %s" % (name, "ok" if cond else "FAIL"))
# 1 unsaved, never-saved file: launches Blender alone
r = bpy.ops.rb.restart_blender(unsaved="DISCARD")
check("no file: launches this Blender with no file", r == {"FINISHED"} and calls[-1][0] == [bpy.app.binary_path] and len(quits) == 1)
# 2 saved file, changed, SAVE
f = os.path.join(tempfile.mkdtemp(), "x.blend"); bpy.ops.wm.save_as_mainfile(filepath=f)
bpy.ops.mesh.primitive_cube_add(); bpy.context.active_object.name = "KEEP_ME"
r = bpy.ops.rb.restart_blender(unsaved="SAVE")
import_back = []
with bpy.data.libraries.load(f) as (src, dst): import_back = list(src.objects)
check("saved file: saved first, relaunched on that file", r == {"FINISHED"} and calls[-1][0] == [bpy.app.binary_path, f] and "KEEP_ME" in import_back)
# 3 save fails -> no launch, no quit
n, q = len(calls), len(quits)
real = bpy.ops.wm.save_mainfile
class Boom:
    def __call__(self, *a, **k): raise RuntimeError("disk full")
bpy.ops.mesh.primitive_cube_add()
ops.bpy.ops.wm.__class__  # (ops are looked up by name each call; patch through the module the operator uses)
import types
fake_wm = types.SimpleNamespace(save_mainfile=Boom(), quit_blender=lambda: None)
fake_ops = types.SimpleNamespace(wm=fake_wm)
fake_bpy = types.SimpleNamespace(data=types.SimpleNamespace(is_dirty=True, filepath=f), ops=fake_ops, app=bpy.app, types=bpy.types, props=bpy.props)
keep = ops.bpy; ops.bpy = fake_bpy
try:
    op = types.SimpleNamespace(unsaved="SAVE", report=lambda *a: None, command=ops.RB_OT_restart.command)
    r = ops.RB_OT_restart.execute(op, bpy.context)
finally:
    ops.bpy = keep
check("save fails: Blender is not restarted", r == {"CANCELLED"} and len(calls) == n and len(quits) == q)
# 4 a job running -> refused
jobs.JOBS.append({"scene": bpy.context.scene.name, "queue": True})
check("job running: button refuses", not ops.RB_OT_restart.poll(bpy.context))
del jobs.JOBS[:]
check("idle: button available", ops.RB_OT_restart.poll(bpy.context))
print("T_RS", "ALL OK" if ok else "FAILED")
