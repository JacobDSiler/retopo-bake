"""Joint loops: grooves at hinge joints make Quadriflow put a closed, planar edge loop there.
blender -b --python tests/t_loops.py -- [morna.glb] [sym]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, detail, intent, rig
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0] if args else os.path.join(here, "Morna_multi_retopo.glb"))
sym = "X" if "sym" in args else ""
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
loops = intent.joint_loops(src)
print("T_LOOPS joints:", [L["label"] for L in loops])
assert len(loops) >= 4

def ring_stats(low, L, tol=0.0015):
    me = low.data; mw = low.matrix_world
    P = np.array([tuple(mw @ v.co) for v in me.vertices])
    d = P - L["c"]; t = d @ L["n"]; a = np.linalg.norm(d - t[:, None] * L["n"], axis=1)
    sel = (np.abs(t) < tol) & (a < 1.4 * L["rho"])
    ids = set(np.nonzero(sel)[0])
    ce = sum(1 for e in me.edges if e.vertices[0] in ids and e.vertices[1] in ids)
    return len(ids), ce
res = {}
for use in (False, True):
    s = pipeline.Settings(target_faces=6000, name="m", symmetry=sym, auto_optimize=False, heal=False, intent=True,
                          intent_loops=use, detail_aware=True)
    t = time.time()
    low, rep = pipeline.step_retopo(src, s)
    res[use] = [ring_stats(low, L) for L in loops]
    print("T_LOOPS loops=%s quads %d open %d %.0fs notes %s" % (use, rep["quads"], detail.open_edges(low), time.time() - t, [n for n in rep["notes"] if "loop" in n or "symm" in n]))
    print("T_LOOPS deviation worst %.2f%% p95 %.2f%%" % (rep["deviation"]["worst_pct"], rep["deviation"]["p95_pct"]))
    if use: kept = low
    else: bpy.data.objects.remove(low)
for L, a, b in zip(loops, res[False], res[True]):
    print("T_LOOPS %-28s verts/edges in plane: without %2d/%2d  with %2d/%2d  (radius %.0f mm)" % (L["label"][:28], a[0], a[1], b[0], b[1], 1000 * L["rho"]))
gain = sum(b[1] for b in res[True]) / max(1, sum(a[1] for a in res[False]))
print("T_LOOPS total planar-loop edges x%.1f" % gain)
import pickle
pickle.dump(([tuple(kept.matrix_world @ v.co) for v in kept.data.vertices], [tuple(p.vertices) for p in kept.data.polygons]), open(os.environ.get("OUT", "/tmp/loops") + ".pkl", "wb"))
# experimental: closed rings form reliably on clean limbs (synthetic tube) and at the wrists here; elbows/knees/neck are hit and miss
wr = [b[1] for L, b in zip(loops, res[True]) if L["label"].startswith("wrist")]
assert max(wr) >= 8, wr
print("T_LOOPS OK")
