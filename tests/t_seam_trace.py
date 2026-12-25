"""Trace where seam defects appear: counts of open / non-manifold edges around snap_plane and repair_holes."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh
from retopo_bake.core import pipeline, detail, quality
def cnt(ob, tag):
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    o = sum(1 for e in bm.edges if len(e.link_faces) == 1); n = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    print("T_TR %-22s %s verts %d faces %d open %d nonmanifold %d" % (tag, ob.name, len(bm.verts), len(bm.faces), o, n)); bm.free()
_sp, _rh = detail.snap_plane, quality.repair_holes
def sp(low, axis, rel=2e-4): cnt(low, "before snap_plane"); _sp(low, axis, rel); cnt(low, "after snap_plane")
def rh(low, *a, **k): cnt(low, "before repair_holes"); r = _rh(low, *a, **k); cnt(low, "after repair_holes"); return r
detail.snap_plane, quality.repair_holes = sp, rh
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(target_faces=12000, name="tr", auto_optimize=False, heal=True, intent=True, detail_aware=True, engine="QUADRIFLOW", symmetry="X")
low, rep = pipeline.step_retopo(src, s); cnt(low, "final")
