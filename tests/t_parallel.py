"""Game-Ready on several models at once: each part is set up as what it is without disturbing the panel, a few run
side by side and the rest wait, one can be stopped without touching the others, a model cannot be sent twice, and
every finished part arrives in the scene. Also draws the panel in the many-jobs states.
blender -b --python tests/t_parallel.py -- <model1> <model2> <model3> <model4>     (env QW_LINUX, OUT)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
from retopo_bake import jobs, props, panels
retopo_bake.register()
files = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
FAILS = []
def check(name, ok, info=""):
    print("T_PL %-62s %s %s" % (name, "ok " if ok else "FAIL", info), flush=True)
    if not ok: FAILS.append(name)

parts = []
for f in files:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f)
    ms = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    parts.append(max(ms, key=lambda o: len(o.data.vertices)))
rb.source = parts[0]
rb.res = "1024"; rb.outdir = os.environ.get("OUT", "/tmp/rb_par"); rb.auto_export = False
rb.asset_name = "PanelName"; rb.target_faces = 4321                       # the user's own tweaks on the panel

def panel_state():
    out = {}
    for p in rb.bl_rna.properties:
        if p.identifier != "rna_type" and not p.is_readonly:
            v = getattr(rb, p.identifier)
            out[p.identifier] = tuple(v) if getattr(p, "is_array", False) else (v.name if hasattr(v, "name") else v)
    return out

# 1. every part gets its own settings; the panel is left exactly as it was
was = panel_state()
S = [props.settings_for(rb, o, "par%d" % i) for i, o in enumerate(parts)]
now = panel_state()
changed = [k for k in was if was[k] != now[k]]
check("panel untouched by setting up the other parts", not changed, str(changed[:6]))
check("the panel's own model keeps the user's tweaks", S[0].target_faces == 4321, str(S[0].target_faces))
check("other parts get their own recommendation, not the panel's", all(s.target_faces != 4321 for s in S[1:]),
      str([s.target_faces for s in S]))

# 2. queue: two side by side, the rest wait; no duplicates; a single-step job cannot barge in
jobs.MAX_PARALLEL = 2
n_obj = len(bpy.data.objects)
for o, s in zip(parts, S):
    jobs.start(bpy.context.scene, "game_ready", s, src=o, queue=True, auto_export=False)
run = [j for j in jobs.JOBS if j["proc"] is not None]
check("two run side by side, two wait", len(run) == 2 and len(jobs.JOBS) == 4, "%d running of %d" % (len(run), len(jobs.JOBS)))
check("busy while they run", rb.busy and jobs.running())
try:
    jobs.start(bpy.context.scene, "game_ready", S[1], src=parts[1], queue=True); dup = False
except RuntimeError as e:
    dup = "already being worked on" in str(e)
check("the same model cannot be sent twice", dup)
try:
    jobs.start(bpy.context.scene, "retopo", S[0], src=parts[0]); barge = False
except RuntimeError:
    barge = True
check("a single-step job cannot start while the queue runs", barge)
check("another Game-Ready may be added", jobs.can_add())

# the panel draws in this state (per-model lines, Stop buttons)
class Lay:
    def __init__(self): self.alert = self.enabled = self.active = True; self.scale_y = 1.0
    def _sub(self, *a, **k): return Lay()
    row = column = box = split = grid_flow = column_flow = _sub
    def label(self, **k): pass
    def separator(self, **k): pass
    def prop(self, data, name, **k): assert name in data.bl_rna.properties, name
    prop_search = prop
    def operator(self, idname, **k):
        mod, fn = idname.split("."); assert getattr(getattr(bpy.ops, mod), fn).get_rna_type()
        class P:
            def __setattr__(s, n, v): assert n in getattr(getattr(bpy.ops, mod), fn).get_rna_type().properties, "no operator property %r" % n
        return P()
    def template_ID(self, *a, **k): pass
    def menu(self, *a, **k): pass
def draw_all():
    class Self: layout = None
    for c in panels._classes:
        if hasattr(c, "poll") and not c.poll(bpy.context): continue
        s = Self(); s.layout = Lay(); c.draw(s, bpy.context)
try:
    draw_all(); drawn = True
except Exception as e:
    drawn = repr(e)
check("panel draws with four jobs", drawn is True, "" if drawn is True else drawn)

# 3. stop one that waits and one that runs; the others carry on
time.sleep(6); jobs._poll()
waiting = [j for j in jobs.JOBS if j["proc"] is None]
victim_w, victim_r = waiting[-1], run[0]
pid, d_r, d_w = victim_r["proc"].pid, victim_r["dir"], victim_w["dir"]
jobs.cancel(victim_w["id"]); jobs.cancel(victim_r["id"]); jobs._poll(); time.sleep(0.6)
alive = os.path.exists("/proc/%d" % pid) and open("/proc/%d/stat" % pid).read().split()[2] != "Z"
check("stopped worker is gone and both job folders removed", not alive and not os.path.exists(d_r) and not os.path.exists(d_w))
check("the other two carry on, the waiting one took the free place",
      len(jobs.JOBS) == 2 and all(j["proc"] is not None for j in jobs.JOBS) and rb.busy,
      "%d left, %d running" % (len(jobs.JOBS), sum(j["proc"] is not None for j in jobs.JOBS)))
check("scene untouched by the stops", len(bpy.data.objects) == n_obj)
survivors = [j["source"] for j in jobs.JOBS]

# 4. let them finish
t, seen, worst = time.time(), [], 0.0
while jobs.running() and time.time() - t < 1500:
    time.sleep(0.4); t1 = time.time(); jobs._poll(); worst = max(worst, time.time() - t1)
    if rb.status not in seen:
        seen.append(rb.status); print("T_PL   %4.0fs %3.0f%% %s" % (time.time() - t, rb.progress * 100, rb.status), flush=True)
lows = [o for o in bpy.data.objects if o.get("rb_source") in survivors]
check("both results are in the scene", len(lows) == 2, str([o.name for o in lows]))
check("results sit next to their own sources", all(o.name in bpy.context.scene.objects for o in lows))
check("each result has its own material and maps", len({o.data.materials[0].name for o in lows if o.data.materials}) == 2)
check("panel free again", not rb.busy and not jobs.running(), rb.status)
ok_n = sum(1 for d in jobs.DONE if d["ok"]); st_n = sum(1 for d in jobs.DONE if d.get("stopped"))
check("round report: 2 finished, 2 stopped", ok_n == 2 and st_n == 2, str([(d["name"][:14], d["text"][:30]) for d in jobs.DONE]))
check("final status names the count", rb.status.startswith("Finished 2 of 4"), rb.status)
mine = parts[0].name in survivors
check("panel result is the panel's own model's (or none)", (rb.lowpoly is not None and rb.lowpoly.get("rb_source") == parts[0].name) if mine else rb.lowpoly is None,
      "%s / panel model %s" % (rb.lowpoly.name if rb.lowpoly else None, "finished" if mine else "was stopped"))
try:
    draw_all(); drawn = True
except Exception as e:
    drawn = repr(e)
check("panel draws after the round", drawn is True, "" if drawn is True else drawn)
print("T_PL slowest tick %.3fs" % worst)
print("T_PL %s" % ("ALL OK" if not FAILS else "FAILED: " + "; ".join(FAILS)), flush=True)
