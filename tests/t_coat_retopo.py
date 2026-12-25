"""The coat, placed and fitted on rigged Morna, then retopo'd (QuadWild, density from rig deformation, joint loops,
wrap to source), re-weighted, posed and rendered beside the original coat.
QW_LINUX=... blender -b --python tests/t_coat_retopo.py -- outdir [body.glb]   (env TF, SYM, LOOPS, ENGINE)"""
import os, sys, math, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from mathutils import Vector, Matrix
from retopo_bake.core import garment, rig, pipeline, quadwild
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
T = os.path.dirname(os.path.abspath(__file__)) + os.sep
if not os.path.exists(T + "morna-embroidered-coat-8k.glb"): T = "/mnt/user-data/uploads/retopo-bake/tests/"
args = sys.argv[sys.argv.index("--") + 1:]; out = args[0]; bodyf = args[1] if len(args) > 1 else "Morna_multi_retopo.glb"
os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=T + bodyf)
for o in list(bpy.data.objects):
    if o.name.endswith("_low") or o.name.startswith("Icosphere") or o.name.endswith("_rig"): bpy.data.objects.remove(o)
body = max([o for o in bpy.data.objects if o.type == "MESH" and rig.find_armature(o) is not None], key=lambda o: len(o.data.vertices)); arm = rig.find_armature(body)
before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=T + "morna-embroidered-coat-8k.glb"); coat = [o for o in bpy.data.objects if o not in before and o.type == "MESH"][0]
coat.name = "coat"
garment.auto_align(coat, body, arm, log=lambda *a: None); garment.fit([coat], body, arm, log=lambda *a: None)
bm = bmesh.new(); bm.from_mesh(coat.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
print("T_CR source coat: %d tris, open edges %d, edges on 3+ faces %d" % (len(bm.faces), sum(1 for e in bm.edges if len(e.link_faces) == 1), sum(1 for e in bm.edges if len(e.link_faces) > 2))); bm.free()
keep = ("spread", "heal", "quadwild", "rings", "retopo", "symmetry", "detail: region", "detail: warped", "detail: falling", "intent: hot", "intent: blob", "surface", "wrap", "quality", "garment")
s = pipeline.Settings(target_faces=int(os.environ.get("TF", 9000)), name="coat", auto_optimize=False, heal=True, intent=True, intent_loops=os.environ.get("LOOPS", "1") == "1",
                      detail_aware=os.environ.get("DETAIL", "1") == "1", wrap_source=True, engine=os.environ.get("ENGINE", "QUADWILD"), symmetry=os.environ.get("SYM", ""))
if os.environ.get("SURF"):                 # the cloth route: outer skin only, thickness added back afterwards
    s.heal = False; s.surface_outer = True; s.surface_thick = os.environ["SURF"] == "2"
t = time.time()
low, rep = pipeline.step_retopo(coat, s, log=lambda *a: print("T_CR   log:", *a) if str(a[0]).startswith(keep) else None)
quads = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
bm = bmesh.new(); bm.from_mesh(low.data)
print("T_CR result: method %s, %d faces (%d quads), open edges %d, edges on 3+ faces %d, zero-area %d | deviation worst %.2f%% typical(p95) %.2f%% | rings %s | %.0fs" % (
    rep["method"], len(low.data.polygons), quads, sum(1 for e in bm.edges if len(e.link_faces) == 1), sum(1 for e in bm.edges if len(e.link_faces) > 2),
    sum(1 for f in bm.faces if f.calc_area() < 1e-10), rep["deviation"]["worst_pct"], rep["deviation"]["p95_pct"],
    "%d of %d" % (sum(r["ok"] for r in rep["rings"]), len(rep["rings"])) if rep.get("rings") else "-", time.time() - t)); bm.free()
print("T_CR notes:", rep["notes"])
pipeline.step_rig(coat, low, s, log=lambda *a: None)
info = garment.skeleton_info(arm)
def pose(spec):
    for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4); pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    for b, ax, dg in spec:
        pb = arm.pose.bones[b]; Rr = (arm.matrix_world @ pb.bone.matrix_local).to_3x3().normalized()
        pb.rotation_quaternion = (Rr.inverted() @ Matrix.Rotation(math.radians(dg), 3, Vector(ax)) @ Rr).to_quaternion()
    bpy.context.view_layer.update()
Lt, Rt = info["legs"][0]["thigh"], info["legs"][1]["thigh"]
ups = sorted([b.name for b in arm.data.bones if garment._UPARM.search(garment._bn(b.name)) and "twist" not in b.name.lower()], key=lambda n: (arm.matrix_world @ arm.data.bones[n].head_local).x)
POSES = {"rest": [], "stride": [(Lt, (1, 0, 0), -40), (Rt, (1, 0, 0), 30)], "armsdown": [(ups[0], (0, 1, 0), -65), (ups[-1], (0, 1, 0), 65)]}
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = sc.render.resolution_y = 1100
sh = sc.display.shading; sh.light = "STUDIO"; sc.world = bpy.data.worlds.new("w"); sc.world.color = (.85, .85, .85)
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"; cam.ortho_scale = 1.1
mg = bpy.data.materials.new("g"); mg.diffuse_color = (.7, .7, .74, 1); mk = bpy.data.materials.new("k"); mk.diffuse_color = (.03, .03, .03, 1)
low.data.materials.clear(); low.data.materials.append(mg); low.data.materials.append(mk)
# wire copy without degenerate faces so the wireframe modifier behaves
w = low.modifiers.new("w", "WIREFRAME"); w.thickness = 0.0007; w.use_replace = False; w.material_offset = 1
for pn, spec in POSES.items():
    pose(spec)
    for which in ("src", "low"):
        for o in bpy.data.objects: o.hide_render = not (o is body or o is (coat if which == "src" else low))
        sh.color_type = "TEXTURE" if which == "src" else "MATERIAL"
        for vn, dvec in (("front", (0.3, -1, 0.1)), ("back", (-0.3, 1, 0.1))):
            dv = Vector(dvec).normalized(); co.location = Vector((0, 0, 0.5)) + dv * 3; co.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(out, "%s_%s_%s.png" % (pn, which, vn)); bpy.ops.render.render(write_still=True)
if os.environ.get("KEEP"): bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "coat_retopo.blend"))
