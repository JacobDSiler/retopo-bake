"""Surface stage through step_retopo: outer skin + thickness, with and without X symmetry, plus the edit-mode operators.
blender -b --python tests/t_surface_pipe.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(here, "t_surface.py")).read().split("src = skirt()")[0])
from retopo_bake.core import pipeline, deviation
src = skirt()
for sym in ("", "X"):
    s = pipeline.Settings(target_faces=1500, name="skirt", symmetry=sym, auto_optimize=True, auto_quality="STANDARD", heal=True,
                          surface_outer=True, surface_thick=True, surface_mm=4.0)
    low, rep = pipeline.step_retopo(src, s)
    oe = detail.open_edges(low)
    P = np.array([tuple(v.co) for v in low.data.vertices])
    print("T_SPIPE sym=%r quads %d faces %d open %d notes %s" % (sym, rep["quads"], len(low.data.polygons), oe, rep["notes"]))
    print("T_SPIPE fwd max %.3f%% rev max %.3f%%" % (rep["deviation"]["fwd"]["max_pct"], rep["deviation"]["rev"]["max_pct"]))
    assert oe == 0 and rep["quads"] > 300
    # thickness: nothing is more than 4 mm + tolerance from the source's outer-or-inner skin
    assert rep["deviation"]["fwd"]["max_pct"] < 2.5
    assert not [o for o in bpy.data.objects if o.name.startswith("__rb") or "__try" in o.name], [o.name for o in bpy.data.objects]
    bpy.data.objects.remove(low)
# paint-only: no outer, no thickness, stays an open sheet
w = np.array([1.0 if v.co.z > 0.9 else 0.0 for v in src.data.vertices])
surface.write_group(src, surface.REMOVE, w)
s = pipeline.Settings(target_faces=1500, name="skirt", auto_optimize=False, heal=False)
low, rep = pipeline.step_retopo(src, s)
print("T_SPIPE paint-only quads %d open %d" % (rep["quads"], detail.open_edges(low)))
assert detail.open_edges(low) > 0
assert max(v.co.z for v in low.data.vertices) < 0.93
# operators
import retopo_bake
retopo_bake.register()
from retopo_bake import ops
bpy.context.scene.rb.source = src
bpy.context.view_layer.objects.active = src
src.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="DESELECT")
import bmesh
bm = bmesh.from_edit_mesh(src.data); bm.faces.ensure_lookup_table(); bm.faces[0].select_set(True); bmesh.update_edit_mesh(src.data)
assert bpy.ops.rb.surface_fill() == {"FINISHED"}
bm = bmesh.from_edit_mesh(src.data); n = sum(f.select for f in bm.faces)
print("T_SPIPE fill selected", n)
assert n > 1000
assert bpy.ops.rb.surface_mark(group="RB_Keep") == {"FINISHED"}
bpy.ops.object.mode_set(mode="OBJECT")
assert surface.read_group(src, surface.KEEP).any()
assert bpy.ops.rb.surface_invert() == {"FINISHED"}
assert bpy.ops.rb.surface_preview() == {"FINISHED"}
assert bpy.ops.rb.surface_clear() == {"FINISHED"}
assert src.vertex_groups.get(surface.REMOVE) is None
print("T_SPIPE OK")
