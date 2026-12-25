import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np, bmesh
from retopo_bake.core import pipeline, quadwild
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
from retopo_bake.core import detail, quality, retopo
def badc(ob):
    b = bmesh.new(); b.from_mesh(ob.data); n = sum(1 for e in b.edges if len(e.link_faces) != 2); b.free(); return n
def wrap(mod, name):
    f = getattr(mod, name)
    def g(ob, *a, **k):
        b0 = badc(ob) if hasattr(ob, "data") else -1
        r = f(ob, *a, **k)
        print("T_SEAM %s: bad edges %d -> %d" % (name, b0, badc(ob) if hasattr(ob, "data") else -1))
        return r
    setattr(mod, name, g)
wrap(detail, "unwarp_object"); wrap(detail, "snap_plane"); wrap(quality, "repair_holes")
s = pipeline.Settings(target_faces=int(os.environ.get("TF", 13000)), name="m", auto_optimize=False, heal=True, intent=True, detail_aware=True, engine="QUADWILD", engine_field=False, symmetry="X")
low, rep = pipeline.step_retopo(src, s)
bm = bmesh.new(); bm.from_mesh(low.data)
be = [e for e in bm.edges if len(e.link_faces) != 2]
print("T_SEAM method", rep["method"], "quads", rep["quads"], "bad edges", len(be), [(tuple(round(c, 3) for c in e.verts[0].co), len(e.link_faces)) for e in be[:6]])
P = np.array([tuple(v.co) for v in low.data.vertices])
mir = {tuple(np.round(p * [-1, 1, 1], 5)) for p in P}
miss = sum(1 for p in P if tuple(np.round(p, 5)) not in mir)
print("T_SEAM verts without exact mirror twin:", miss, "of", len(P), "on plane:", int((np.abs(P[:, 0]) < 1e-6).sum()))
