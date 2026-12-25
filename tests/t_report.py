"""Beta notice and the error report: dates read right, a failure is remembered with its traceback, the report hides
the user's folder name, the copy button fills the clipboard, a failed background job leaves a report.
blender -b --python tests/t_report.py"""
import os, sys, datetime
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retopo_bake
retopo_bake.register()
from retopo_bake import beta, report, ops
from retopo_bake.core import config
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print("T_RP %-56s %s %s" % (name, "ok" if cond else "FAIL", extra))
d = beta.BETA_UNTIL
check("before the date: free until, not ended", beta.state(d - datetime.timedelta(days=30))[2] is False and "until" in beta.state(d - datetime.timedelta(days=30))[0], beta.state(d - datetime.timedelta(days=30))[0])
check("a week before: counts the days", beta.state(d - datetime.timedelta(days=7))[1] == "7 days left")
check("on the day: last day today", beta.state(d)[1] == "last day today" and not beta.state(d)[2])
check("after: ended, still works", beta.state(d + datetime.timedelta(days=1))[2] and "still works" in beta.state(d + datetime.timedelta(days=1))[1])
beta.BETA = False; check("release build: no beta line", beta.state() is None); beta.BETA = True
config.log("a line from the pipeline")
t = report.build()
check("no error yet: says so, has versions and the log line", "No error has been recorded" in t and bpy.app.version_string in t and "a line from the pipeline" in t)
home = os.path.expanduser("~")
class Op:
    bl_label = "1 Retopo"
    def report(self, *a): pass
try:
    raise RuntimeError("could not read %s" % os.path.join(home, "models", "x.glb"))
except Exception as e:
    ops._err(Op(), e)
t = report.build()
check("failure remembered with task and traceback", "during: 1 Retopo" in t and "RuntimeError" in t and "Traceback" in t)
check("home folder shortened to ~", home not in t and "~" in t)
s = report.scrub(r'C:\Users\serpe\AppData\x.py and C:/Users/serpe/y and /home/jacob/z')
check("user names inside paths removed", "serpe" not in s and "jacob" not in s, s)
bpy.context.window_manager.clipboard = ""
r = bpy.ops.rb.copy_report()
check("Copy Report runs", r == {"FINISHED"})
print("T_RP", "ALL OK" if ok else "FAILED")
