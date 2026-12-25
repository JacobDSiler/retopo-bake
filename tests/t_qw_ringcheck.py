"""Do the hot-spot rings appear as closed edge loops in the QuadWild result? QW_LINUX=... blender -b --python tests/t_qw_ringcheck.py -- morna.glb"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np, bmesh
from retopo_bake.core import pipeline, quadwild, intent
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s0 = pipeline.Settings(intent=True, intent_deform=True)
loops = intent.hot_loops(src, s0, log=lambda *a: None)
LP = os.environ.get("LOOPS", "1") == "1"
s = pipeline.Settings(target_faces=int(os.environ.get("TF", 9000)), name="m", auto_optimize=False, heal=True, intent=True, detail_aware=True,
                      engine="QUADWILD", engine_field=False, intent_loops=LP, symmetry="X")
low, rep = pipeline.step_retopo(src, s)
print("T_RC method", rep["method"], "quads", rep["quads"], rep["notes"][:3])
bm = bmesh.new(); bm.from_mesh(low.data); bm.verts.ensure_lookup_table()
P = np.array([tuple(low.matrix_world @ v.co) for v in bm.verts])
good = 0
for q in loops:
    pts = q["pts"]; c = pts.mean(0); u, sv, vt = np.linalg.svd(pts - c); n = vt[2]
    ell = float(np.median([e.calc_length() for e in bm.edges]))
    sd = (P - c) @ n
    r = np.linalg.norm((P - c) - sd[:, None] * n, axis=1)
    cand = np.nonzero((np.abs(sd) < 0.25 * ell) & (r < q["rho"] * 1.8) & (r > q["rho"] * 0.4))[0]
    cs = set(cand.tolist())
    # edge-connected cycle among candidates
    adj = {i: [v.index for e in bm.verts[i].link_edges for v in e.verts if v.index != i and v.index in cs] for i in cs}
    seen, best = set(), 0
    for i in cs:
        if i in seen: continue
        stack, comp = [i], 0
        seen.add(i)
        while stack:
            u_ = stack.pop(); comp += 1
            for w_ in adj[u_]:
                if w_ not in seen: seen.add(w_); stack.append(w_)
        best = max(best, comp)
    circ = 2 * np.pi * q["rho"]
    ok = best * ell > 0.8 * circ
    good += ok
    print("T_RC ring %-22s candidate verts %3d, largest connected chain %3d (ring needs ~%d) %s" % (q["label"], len(cs), best, int(circ / ell), "RING" if ok else "no"))
print("T_RC rings present: %d of %d" % (good, len(loops)))
