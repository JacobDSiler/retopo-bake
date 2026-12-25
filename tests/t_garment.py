"""Fit Clothing: a made-up robe (bodice + sleeves from the body, a cone skirt) is weighted to the character's rig.
Compares plain body-copy weights with the skirt handling, in a stride and a sit pose.
blender -b --python tests/t_garment.py -- model.glb [outdir]"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from mathutils import Vector, Matrix
from retopo_bake.core import garment, rig
args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0])
out = args[1] if len(args) > 1 else None
for o in list(bpy.data.objects):
    if o.name.endswith("_low") or o.name.startswith("Icosphere"):
        bpy.data.objects.remove(o)
body = max([o for o in bpy.data.objects if o.type == "MESH" and rig.find_armature(o) is not None], key=lambda o: len(o.data.vertices))
arm = rig.find_armature(body)
info = garment.skeleton_info(arm)
print("T_GM skeleton:", {k: (v if k != "legs" else [(l["thigh"], l["calf"]) for l in v]) for k, v in info.items() if k != "arms"}, "arm bones", len(info["arms"]))
mw = body.matrix_world
V = np.array([tuple(mw @ v.co) for v in body.data.vertices]); N = np.array([tuple((mw.to_3x3() @ v.normal).normalized()) for v in body.data.vertices])
hipz = (info["legs"][0]["hip"][2] + info["legs"][1]["hip"][2]) / 2; ankz = min(l["ankle"][2] for l in info["legs"]); H = V[:, 2].max() - V[:, 2].min()

def make_robe(pieces):
    """bodice + sleeves: the body's own faces between hips and neck (not hands), pushed out 12 mm; skirt: a cone."""
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(mw)
    keep_z = (V[:, 2] > hipz - 0.02) & (V[:, 2] < V[:, 2].min() + 0.86 * H) & (np.abs(V[:, 0]) < 0.36)
    bm.verts.ensure_lookup_table()
    for v in bm.verts: v.co = Vector(V[v.index] + N[v.index] * 0.012)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not keep_z[v.index]], context="VERTS")
    top = bpy.data.meshes.new("robe_top"); bm.to_mesh(top); bm.free()
    sk = bmesh.new(); rings, seg = 26, 48
    cx, cy = float(V[:, 0].mean()), float(np.median(V[np.abs(V[:, 2] - hipz) < 0.03, 1]))
    rws = []
    for i in range(rings + 1):
        t = i / rings; z = hipz + 0.03 - t * (hipz + 0.03 - (ankz + 0.06)); rx = 0.165 + 0.16 * t; ry = 0.115 + 0.17 * t
        rws.append([sk.verts.new((cx + rx * math.cos(2 * math.pi * k / seg), cy + ry * math.sin(2 * math.pi * k / seg), z)) for k in range(seg)])
    for i in range(rings):
        for k in range(seg):
            sk.faces.new((rws[i][k], rws[i][(k + 1) % seg], rws[i + 1][(k + 1) % seg], rws[i + 1][k]))
    skm = bpy.data.meshes.new("robe_skirt"); sk.to_mesh(skm); sk.free()
    obs = []
    for me in (top, skm):
        o = bpy.data.objects.new(me.name, me); bpy.context.scene.collection.objects.link(o); obs.append(o)
    if pieces == 1:
        b = bmesh.new(); b.from_mesh(top); b.from_mesh(skm); one = bpy.data.meshes.new("robe"); b.to_mesh(one); b.free()
        for o in obs: bpy.data.objects.remove(o)
        o = bpy.data.objects.new("robe", one); bpy.context.scene.collection.objects.link(o); obs = [o]
    return obs

def pose(spec):
    for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4); pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    for b, ax, dg in spec:
        pb = arm.pose.bones[b]; Rr = (arm.matrix_world @ pb.bone.matrix_local).to_3x3().normalized()
        pb.rotation_quaternion = (Rr.inverted() @ Matrix.Rotation(math.radians(dg), 3, Vector(ax)) @ Rr).to_quaternion()
    bpy.context.view_layer.update()

def stretch(obs):
    """worst edge stretch of the posed cloth against its rest length (tearing shows up as a big number)"""
    dg = bpy.context.evaluated_depsgraph_get(); w = 1.0; p95 = []
    for o in obs:
        e = o.evaluated_get(dg); m = e.to_mesh(); P = np.array([v.co[:] for v in m.vertices]); R = np.array([v.co[:] for v in o.data.vertices])
        E = np.array([e_.vertices[:] for e_ in m.edges]); a = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / np.maximum(np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1), 1e-9)
        e.to_mesh_clear(); w = max(w, float(a.max())); p95.append(float(np.percentile(a, 99)))
    return w, max(p95)

Lt, Rt = info["legs"][0]["thigh"], info["legs"][1]["thigh"]; Lc, Rc = info["legs"][0]["calf"], info["legs"][1]["calf"]
POSES = {"stride": [(Lt, (1, 0, 0), -40), (Rt, (1, 0, 0), 30)], "sit": [(Lt, (1, 0, 0), -85), (Rt, (1, 0, 0), -85), (Lc, (1, 0, 0), 85), (Rc, (1, 0, 0), 85)],
         "side": [(Lt, (0, 1, 0), 35)]}
shots = []
for label, pieces, kw in (("body-copy only", 1, dict(skirt="OFF")), ("with skirt handling", 1, dict(skirt="AUTO")), ("two pieces", 2, dict(skirt="AUTO"))):
    pose([]); obs = make_robe(pieces)
    rep = garment.fit(obs, body, arm, log=lambda *a: None, **kw)
    line = "T_GM %-20s skirt verts %s unweighted %s |" % (label, [r["skirt"] for r in rep], [r["unweighted"] for r in rep])
    for pn, spec in POSES.items():
        pose(spec); c, wst = garment.poke_through(obs, body); st, s99 = stretch(obs)
        line += " %s: body pokes through at %d verts (worst %.0f mm), cloth stretch worst x%.1f, 99%% under x%.2f |" % (pn, c, wst * 1000, st, s99)
    print(line, flush=True)
    if out and pieces == 1:
        shots.append((label, obs))
    else:
        for o in obs: bpy.data.objects.remove(o)
# follow override: the whole skirt of the last robe told to follow the pelvis fully
pose([]); obs = make_robe(1)
ob = obs[0]; Pz = np.array([(ob.matrix_world @ v.co).z for v in ob.data.vertices])
garment.set_follow(ob, info["pelvis"], 1.0, np.nonzero(Pz < hipz - 0.25)[0])
rep = garment.fit(obs, body, arm, log=lambda *a: None)
pose(POSES["stride"]); dg = bpy.context.evaluated_depsgraph_get(); e = ob.evaluated_get(dg); m = e.to_mesh()
mv = np.array([np.linalg.norm(np.array(m.vertices[i].co) - np.array(ob.data.vertices[i].co)) for i in np.nonzero(Pz < hipz - 0.32)[0]]); e.to_mesh_clear()
print("T_GM follow: %s; hem told to follow %s moves at most %.1f mm in the stride pose" % (rep[0]["follow"], info["pelvis"], mv.max() * 1000))
bpy.data.objects.remove(ob)
if out:
    os.makedirs(out, exist_ok=True)
    sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = sc.render.resolution_y = 1000
    sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "OBJECT"; sc.world = bpy.data.worlds.new("w"); sc.world.color = (.85, .85, .85)
    cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"; cam.ortho_scale = 1.15
    body.color = (.8, .62, .5, 1)
    for label, obs in shots:
        for o in bpy.data.objects: o.hide_render = not (o is body or o in obs)
        for o in obs: o.color = (.25, .2, .45, 1)
        for pn in ("stride", "sit"):
            pose(POSES[pn])
            for vn, d in (("front", (0.35, -1, 0.1)), ("side", (1, -0.15, 0.05))):
                d = Vector(d).normalized(); co.location = Vector((0, 0, 0.5)) + d * 3; co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
                sc.render.filepath = os.path.join(out, "%s_%s_%s.png" % (label.split()[0], pn, vn)); bpy.ops.render.render(write_still=True)
