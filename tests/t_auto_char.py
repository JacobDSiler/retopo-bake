"""The automatic path on a rigged character, measured where it has gone wrong before: fingers, mirror seam, flanks.
QW_LINUX=... blender -b --python tests/t_auto_char.py -- <model.glb> <outdir>     (env SET="prop=value,..." overrides)"""
import os, sys, time, tempfile, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import retopo_bake
from retopo_bake import props
from retopo_bake.core import pipeline, quadwild, detail, rig
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
retopo_bake.register()
args = sys.argv[sys.argv.index("--") + 1:]; out = args[1]; os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
bpy.ops.import_scene.gltf(filepath=args[0])
for o in list(bpy.data.objects):
    if o.type == "MESH" and (o.name.endswith("_low") or o.name.startswith("Icosphere") or any(m and m.name.endswith("_mat") for m in o.data.materials)): bpy.data.objects.remove(o)
ms = [o for o in bpy.context.scene.objects if o.type == "MESH" and rig.find_armature(o)] or [o for o in bpy.context.scene.objects if o.type == "MESH"]
src = max(ms, key=lambda o: len(o.data.vertices))
if os.environ.get("STRIP"):                                # the same character with its rig thrown away
    for m in list(src.modifiers): src.modifiers.remove(m)
    src.vertex_groups.clear()
    M = src.matrix_world.copy(); src.parent = None; src.matrix_world = M
    for o in [o for o in bpy.data.objects if o.type == "ARMATURE"]: bpy.data.objects.remove(o)
rb.source = src
for kv in filter(None, os.environ.get("SET", "").split(",")):
    k, v = kv.split("="); cur = getattr(rb, k); setattr(rb, k, type(cur)(v) if not isinstance(cur, bool) else v == "1")
s = props.settings_to_pipeline(rb, "auto")
for kv in filter(None, os.environ.get("PSET", "").split(",")):          # pipeline settings that have no panel property yet
    k, v = kv.split("="); cur = getattr(s, k); setattr(s, k, (v == "1") if isinstance(cur, bool) else type(cur)(v))
print("T_AC %s as %s | engine %s target %d sym %r loops %s spread %s detail %s heal %s/%s wrap %s" % (src.name[:20], rb.detected_kind, s.engine, s.target_faces, s.symmetry, s.intent_loops, s.spread_limbs, s.detail_aware, s.heal, s.heal_scope, s.wrap_source), flush=True)
t = time.time()
low, rep = pipeline.step_retopo(src, s, log=lambda *a: print("T_AC   log:", *a, flush=True))
V, F = detail.world_arrays(src)
bm = bmesh.new(); bm.from_mesh(low.data); bm.transform(low.matrix_world)
ell = float(np.median([e.calc_length() for e in bm.edges]))
nq = sum(len(f.verts) == 4 for f in bm.faces)
print("T_AC result: %s, %d faces (%d quads, %d other) in %.0fs | open edges %d, edges on 3+ faces %d, zero-area %d | rings %s" % (
    rep["method"], len(bm.faces), nq, len(bm.faces) - nq, time.time() - t, sum(len(e.link_faces) == 1 for e in bm.edges), sum(len(e.link_faces) > 2 for e in bm.edges),
    sum(f.calc_area() < 1e-10 for f in bm.faces), "%d of %d" % (sum(r["ok"] for r in rep["rings"]), len(rep["rings"])) if rep.get("rings") else "-"))
print("T_AC notes:", rep["notes"])
# 1. how much of the source is missing from the result (bites): source vertices far from the low surface, by body part
tree = BVHTree.FromBMesh(bm)
dd = np.array([tree.find_nearest(Vector(p))[3] for p in V]); diag = float(np.linalg.norm(V.max(0) - V.min(0)))
arm = rig.find_armature(src)
names = [g.name for g in src.vertex_groups]
top = np.array([max(((g.weight, g.group) for g in v.groups), default=(0, -1))[1] for v in src.data.vertices])
def part(n):
    n = n.lower()
    for key, lab in (("thumb", "fingers"), ("index", "fingers"), ("middle", "fingers"), ("ring", "fingers"), ("pinky", "fingers"), ("little", "fingers"), ("finger", "fingers"), ("hand", "hand"), ("toe", "foot"), ("foot", "foot"), ("head", "head"), ("neck", "neck")):
        if key in n: return lab
    return "body"
parts = np.array([part(names[g]) if g >= 0 else "body" for g in top])
print("T_AC fit: source->result typical(p95) %.2f mm, p99 %.2f mm, worst %.1f mm, missing(>3mm) %.2f%%, (>1.5mm) %.2f%%" % (np.percentile(dd, 95) * 1000, np.percentile(dd, 99) * 1000, dd.max() * 1000, 100 * (dd > 0.003).mean(), 100 * (dd > 0.0015).mean()))
print("T_AC missing surface (source further than 3 mm from the result): total %d verts, worst %.1f mm" % ((dd > 0.003).sum(), dd.max() * 1000))
for lab in ("fingers", "hand", "foot", "head", "neck", "body"):
    m = parts == lab
    if m.any(): print("T_AC   %-8s %6d verts: %5d missing (%.1f%%), worst %.1f mm, typical(p95) %.2f mm" % (lab, m.sum(), (dd[m] > 0.003).sum(), 100 * (dd[m] > 0.003).mean(), dd[m].max() * 1000, np.percentile(dd[m], 95) * 1000))
# 2. mirror: exact partners about the centre plane
W = np.array([v.co[:] for v in bm.verts]); import re
mm = re.search(r"plane x=([-\d.]+)", " ".join(rep["notes"])); x0 = float(mm.group(1)) if mm else 0.0
xs = np.sort(W[np.abs(W[:, 0] - x0) < 0.5 * ell, 0]); x0 = float(np.median(xs)) if len(xs) else x0
kd = KDTree(len(W)); [kd.insert(p, i) for i, p in enumerate(W)]; kd.balance()
md = np.array([kd.find((2 * x0 - p[0], p[1], p[2]))[2] for p in W])
print("T_AC mirror about x=%.4f: %.1f%% of vertices have an exact partner (<0.01 mm); %d off by more than 0.5 mm" % (x0, 100 * (md < 1e-5).mean(), (md > 5e-4).sum()))
# 3. seam quality: faces touching the centre line
cen = [v for v in bm.verts if abs(v.co.x - x0) < 1e-5]
sf = {f for v in cen for f in v.link_faces}
def squish(f):
    a = f.calc_area(); per = sum(e.calc_length() for e in f.edges); return 16 * a / (per * per + 1e-20)
bad = [f for f in sf if len(f.verts) != 4 or squish(f) < 0.5]
val = np.bincount([len(v.link_edges) for v in cen], minlength=8)
print("T_AC seam: %d centre-line vertices, %d faces on it, %d poor (non-quad or squashed); valence 3/4/5/6+ = %d/%d/%d/%d; near-centre strays (<0.3 edge, not on it) %d" % (
    len(cen), len(sf), len(bad), val[3], val[4], val[5], val[6:].sum(), sum(1 for v in bm.verts if 1e-5 <= abs(v.co.x - x0) < 0.3 * ell)))
if bad: print("T_AC   poor seam faces by height:", np.histogram([f.calc_center_median().z for f in bad], bins=10, range=(V[:, 2].min(), V[:, 2].max()))[0].tolist())
# 4. spikes / jaggies: low vertices far from the source
st = BVHTree.FromPolygons([tuple(p) for p in np.asarray(V).tolist()], [tuple(int(i) for i in f) for f in F])
ld = np.array([st.find_nearest(Vector(p))[3] for p in W])
print("T_AC low->source: typical(p95) %.2f mm, worst %.1f mm, %d vertices off by more than 2 mm" % (np.percentile(ld, 95) * 1000, ld.max() * 1000, (ld > 0.002).sum()))
allq = np.array([squish(f) for f in bm.faces]); print("T_AC face shape: %d squashed (<0.3) of %d" % ((allq < 0.3).sum(), len(allq)))
bm.free()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "auto_char.blend"))
