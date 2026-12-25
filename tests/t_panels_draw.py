"""Every panel's draw() run against a stand-in layout, in every state that changes what is drawn: no model, a model,
advanced on and off, busy, heal/wrap/intent on and off. Catches a misspelt property or operator before a user does.
blender -b --python tests/t_panels_draw.py"""
import os, sys, itertools
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retopo_bake
retopo_bake.register()
from retopo_bake import panels, stale

class Lay:
    def __init__(self): self.alert = self.enabled = self.active = True; self.scale_y = 1.0
    def _sub(self, *a, **k): return Lay()
    row = column = box = split = grid_flow = column_flow = _sub
    def label(self, **k): pass
    def separator(self, **k): pass
    def prop(self, data, name, **k):
        assert name in data.bl_rna.properties, "no property %r" % name
    def prop_search(self, data, name, *a, **k):
        assert name in data.bl_rna.properties, "no property %r" % name
    def operator(self, idname, **k):
        mod, fn = idname.split(".")
        assert hasattr(getattr(bpy.ops, mod), fn) and getattr(getattr(bpy.ops, mod), fn).get_rna_type(), "no operator %r" % idname
        class P:
            def __setattr__(s, n, v): pass
        return P()
    def template_ID(self, *a, **k): pass
    def menu(self, *a, **k): pass

class Self:
    layout = None

rb = bpy.context.scene.rb
bpy.ops.mesh.primitive_monkey_add()
ob = bpy.context.active_object
bools = [n for n in ("ui_advanced", "auto_optimize", "sym_x", "intent", "heal", "wrap_source", "surface_thick", "busy") if n in rb.bl_rna.properties]
n = 0
for src in (None, ob):
    rb.source = src
    for combo in itertools.product((False, True), repeat=len(bools)):
        for k, v in zip(bools, combo):
            setattr(rb, k, v)
        for st in (False, True):
            stale._stale = st
            for c in panels._classes:
                if hasattr(c, "poll") and not c.poll(bpy.context):
                    continue
                s = Self(); s.layout = Lay()
                c.draw(s, bpy.context)
                if hasattr(c, "draw_header"):
                    c.draw_header(s, bpy.context)
                n += 1
# the failure and beta states: a failed run with the report buttons, the beta over, with and without the links set
import datetime
from retopo_bake import beta
rb.source = ob
for k in bools:
    setattr(rb, k, False)
for status in ("", "Could not finish: test", "Stopped: by you"):
    rb.status = status
    for until in (datetime.date(2099, 1, 1), datetime.date(2000, 1, 1)):
        for url in ("", "https://example.invalid/"):
            beta.BETA_UNTIL, beta.FEEDBACK_URL, beta.GET_URL = until, url, url
            for c in panels._classes:
                if hasattr(c, "poll") and not c.poll(bpy.context):
                    continue
                s = Self(); s.layout = Lay()
                c.draw(s, bpy.context)
                n += 1
print("T_PD %d panel draws without an error (%d panels)" % (n, len(panels._classes)))
