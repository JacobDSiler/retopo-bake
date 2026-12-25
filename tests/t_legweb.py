"""Do separate legs stay separate? Runs the retopo on a rigged character and measures how far below the real
crotch the low-poly still joins the legs. QW_LINUX=... blender -b --python tests/t_legweb.py -- model.glb  (env VARIANTS, ENGINE)"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from retopo_bake.core import pipeline, quadwild, rig
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
for o in list(bpy.data.objects):                    # earlier results in the file are not part of the test
    if o.name.endswith("_low") or o.name.startswith("Icosphere"):
        bpy.data.objects.remove(o)
cands = [o for o in bpy.data.objects if o.type == "MESH" and rig.find_armature(o) is not None]
src = max(cands, key=lambda o: len(o.data.vertices))


def outlines(o, z, xr):
    """Closed outlines of the horizontal section at height z whose x extent lies within xr (the leg area)."""
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1), dist=1e-7)
    adj = {}
    for e in r["geom_cut"]:
        if isinstance(e, bmesh.types.BMEdge):
            a, b = e.verts
            adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    seen, n = set(), 0
    for v in adj:
        if v in seen:
            continue
        st, xs = [v], []
        seen.add(v)
        while st:
            u = st.pop(); xs.append(u.co.x)
            for w in adj[u]:
                if w not in seen:
                    seen.add(w); st.append(w)
        if len(xs) > 10 and min(xs) > xr[0] and max(xs) < xr[1]:
            n += 1
    bm.free()
    return n


V = np.array([tuple(src.matrix_world @ v.co) for v in src.data.vertices]); H = V[:, 2].max() - V[:, 2].min(); z0 = V[:, 2].min()
cx = (V[:, 0].min() + V[:, 0].max()) / 2; xr = (cx - 0.22 * H, cx + 0.22 * H)
zs = z0 + H * np.linspace(0.50, 0.30, 81)
two = [z for z in zs if outlines(src, z, xr) >= 2]            # heights where the source has two separate legs
print("T_LW source: legs are separate from z=%.3f down" % two[0])


def web(low):
    """mm of height, below the source's crotch, where the low-poly's section is still one piece."""
    bad = [z for z in two if outlines(low, z, xr) < 2]
    return (0.0, 0) if not bad else ((two[0] - min(bad)) * 1000, len(bad))


from retopo_bake.core import heal as _heal, retopo as _retopo
if os.environ.get("TRACE"):
    _mp = _heal.make_proxy
    def mp(*a, **k):
        ob = _mp(*a, **k)
        import bmesh as _bm
        b = _bm.new(); b.from_mesh(ob.data); opn = sum(1 for e in b.edges if len(e.link_faces) == 1)
        seen, isl = set(), []
        for f in b.faces:
            if f in seen: continue
            st, n = [f], 0; seen.add(f)
            while st:
                c = st.pop(); n += 1
                for e in c.edges:
                    for g in e.link_faces:
                        if g not in seen: seen.add(g); st.append(g)
            isl.append(n)
        import numpy as _np
        P = _np.array([v.co[:] for v in b.verts]); src_ = a[0]; S_ = _np.array([tuple(src_.matrix_world @ v.co) for v in src_.data.vertices])
        print("T_LW   trace: heal proxy of %s: open edges %d, pieces %s, bbox %s %s (source bbox %s %s)" % (src_.name[:18], opn, sorted(isl, reverse=True)[:6], P.min(0).round(2), P.max(0).round(2), S_.min(0).round(2), S_.max(0).round(2)), flush=True)
        b.free()
        return ob
    _heal.make_proxy = mp
    _ml = _retopo.make_lowpoly
    def ml(src_, *a, **k):
        print("T_LW   trace: retopo input '%s' joins the legs over %.0f mm" % (src_.name, web(src_)[0]), flush=True)
        r = _ml(src_, *a, **k)
        print("T_LW   trace: retopo output joins the legs over %.0f mm" % web(r[0])[0], flush=True)
        return r
    _retopo.make_lowpoly = ml
base = dict(target_faces=int(os.environ.get("TF", 12000)), auto_optimize=False, heal=True, heal_scope="MARKED", heal_keep_apart=True,
            intent=True, intent_loops=True, detail_aware=True, wrap_source=True, spread_limbs=True, engine=os.environ.get("ENGINE", "QUADWILD"), symmetry=os.environ.get("SYM", ""))
variants = {"as-run": {}, "heal-off": dict(heal=False), "wrap-off": dict(wrap_source=False), "intent-off": dict(intent=False, intent_loops=False),
            "detail-off": dict(detail_aware=False), "loops-off": dict(intent_loops=False), "no-spread": dict(spread_limbs=False), "plain": dict(heal=False, wrap_source=False, intent=False, intent_loops=False, detail_aware=False)}
for name in os.environ.get("VARIANTS", "as-run,plain").split(","):
    s = pipeline.Settings(name="lw_" + name.replace("-", "_"), **dict(base, **variants[name]))
    t = time.time()
    low, rep = pipeline.step_retopo(src, s, log=lambda *a: print("T_LW   log:", *a) if (os.environ.get("LOGALL") or str(a[0]).startswith(("spread", "rings: no"))) else None)
    mm, n = web(low)
    print("T_LW %-10s %s quads %d | legs joined over %.0f mm of height that is open air in the source | worst dev %.2f%% | rings %s | %.0fs" % (
        name, rep["method"], rep["quads"], mm, rep["deviation"].get("worst_pct", -1),
        "%d of %d" % (sum(r["ok"] for r in rep["rings"]), len(rep["rings"])) if rep.get("rings") else "-", time.time() - t), flush=True)
    if os.environ.get("KEEP"):
        arm_ = rig.find_armature(src)
        rig.transfer_weights(src, low, arm_, 4, lambda *a: None)       # so the saved file can be posed
        # faces that tie the two legs' skin together
        g_ = {vg.index: vg.name for vg in low.vertex_groups}
        def side_(v):
            L = sum(x.weight for x in v.groups if g_[x.group].startswith("L_") and any(k in g_[x.group] for k in ("Thigh", "Calf", "Foot", "Toe")))
            R_ = sum(x.weight for x in v.groups if g_[x.group].startswith("R_") and any(k in g_[x.group] for k in ("Thigh", "Calf", "Foot", "Toe")))
            return L, R_
        sd = [side_(v) for v in low.data.vertices]
        webf = [p_ for p_ in low.data.polygons if max(sd[i][0] for i in p_.vertices) > 0.5 and max(sd[i][1] for i in p_.vertices) > 0.5]
        print("T_LW   faces tying left-leg skin to right-leg skin: %d (%.1f cm2)" % (len(webf), sum(p_.area for p_ in webf) * 1e4), flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.environ["KEEP"], "legweb_%s_%s.blend" % (base["engine"].lower(), name)))
