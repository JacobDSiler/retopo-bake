"""The body rig for an unrigged character: every rig type gets its bone names, every vertex follows at most four
bones adding up to one, left and right match, bending the joints does not tear the skin, and a figure that cannot
be rigged is refused in plain words. With JOB=1 also runs Game-Ready in the background with the rig switched on.
blender -b --python tests/t_autorig.py -- <character.glb>      (env QW_LINUX, OUT, JOB)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
import retopo_bake
from retopo_bake import jobs, props
from retopo_bake.core import autorig, rig
retopo_bake.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
FAILS = []
def check(name, ok, info=""):
    print("T_AR %-58s %s %s" % (name, "ok " if ok else "FAIL", info), flush=True)
    if not ok: FAILS.append(name)

bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
def stand_in():
    low = src.copy(); low.data = src.data.copy(); bpy.context.scene.collection.objects.link(low)
    m = low.modifiers.new("d", "DECIMATE"); m.ratio = min(1.0, 24000.0 / max(len(low.data.polygons), 1))
    with bpy.context.temp_override(active_object=low, object=low, selected_objects=[low]):
        bpy.ops.object.modifier_apply(modifier="d")
    return low

for kind, want in (("UNREAL", ["root", "pelvis", "spine_03", "neck_01", "clavicle_l", "upperarm_r", "lowerarm_l", "calf_r", "ball_l"]),
                   ("MIXAMO", ["mixamorig:Hips", "mixamorig:Spine2", "mixamorig:LeftArm", "mixamorig:RightUpLeg", "mixamorig:LeftToeBase"]),
                   ("GENERIC", ["root", "hips", "upper_arm.L", "shin.R", "toe.L"])):
    low = stand_in()
    t = time.time()
    r = autorig.build(low, kind, "T_%s_rig" % kind)
    arm = bpy.data.objects[r["armature"]]
    names = [b.name for b in arm.data.bones]
    check("%s: bone names" % kind, all(n in names for n in want), "%d bones, %s, %.1fs" % (len(names), r["method"], time.time() - t))
    gi = {g.index for g in low.vertex_groups if g.name in names}
    cnt = np.array([sum(1 for g in v.groups if g.group in gi) for v in low.data.vertices])
    tot = np.array([sum(g.weight for g in v.groups if g.group in gi) for v in low.data.vertices])
    check("%s: every vertex weighted, at most 4 bones, sums to 1" % kind, cnt.min() >= 1 and cnt.max() <= 4 and abs(tot - 1).max() < 1e-3,
          "bones/vertex %d-%d, sum %.3f-%.3f" % (cnt.min(), cnt.max(), tot.min(), tot.max()))
    check("%s: mesh follows the rig" % kind, rig.find_armature(low) is arm)
    L, R = arm.data.bones[autorig.bone_name(kind, "forearm.L")], arm.data.bones[autorig.bone_name(kind, "forearm.R")]
    H = max(v.co.z for v in low.data.vertices) - min(v.co.z for v in low.data.vertices)
    cxm = 0.5 * (L.head_local.x + R.head_local.x)
    sym = abs((L.head_local.x - cxm) + (R.head_local.x - cxm)) / H + abs(L.head_local.z - R.head_local.z) / H
    check("%s: elbows at matching height, knees in front" % kind, sym < 0.03, "%.3f" % sym)
    st = autorig.stress(low, arm, kind)
    check("%s: joints bend without tearing the skin" % kind, st < 3.5, "longest stretched edge x%.2f" % st)
    hand = arm.data.bones[autorig.bone_name(kind, "hand.L")]
    hv = [v.index for v in low.data.vertices if (low.matrix_world @ v.co).x > hand.head_local.x + 0.3 * hand.length]
    gh = low.vertex_groups[hand.name].index
    own = np.mean([max((g.weight for g in low.data.vertices[i].groups if g.group == gh), default=0.0) for i in hv]) if hv else 0
    check("%s: the hand follows the hand bone" % kind, own > 0.6, "%.2f over %d vertices" % (own, len(hv)))
    bpy.data.objects.remove(low); bpy.data.objects.remove(arm)

# a figure that cannot be rigged is refused in plain words
bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=1.8, location=(0, 0, 0.9))
post = bpy.context.active_object
try:
    autorig.build(post, "UNREAL"); refused = ""
except autorig.RigError as e:
    refused = str(e)
check("a post is refused, and no armature is left behind", "arm" in refused and not [o for o in bpy.data.objects if o.type == "ARMATURE"], refused[:70])
bpy.data.objects.remove(post)

if os.environ.get("JOB"):
    rb = bpy.context.scene.rb
    rb.source = src; props.refresh_profile(rb, redetect=True)
    rb.res = "1024"; rb.outdir = os.environ.get("OUT", "/tmp/rb_ar"); rb.auto_rig = "UNREAL"; rb.export_format = "FBX"
    s = props.settings_to_pipeline(rb, "rigjob")
    check("job: the rig is asked for only for an unrigged character", s.auto_rig == "UNREAL" and rb.detected_kind == "CHAR", rb.detected_kind)
    jobs.start(bpy.context.scene, "game_ready", s, src=rb.source, auto_export=True)
    t = time.time()
    while jobs.running() and time.time() - t < 1500:
        time.sleep(0.4); jobs._poll()
    low = rb.lowpoly
    arm = rig.find_armature(low) if low else None
    check("job: finished with a rig in the scene", low is not None and arm is not None and arm.name in bpy.context.scene.objects, rb.status)
    check("job: status says so", "with its rig" in rb.status, rb.status)
    exp = rb.last_export
    check("job: exported file exists", bool(exp) and os.path.exists(exp), str(exp))
    if exp and os.path.exists(exp):
        before = set(bpy.data.objects)
        (bpy.ops.import_scene.fbx if exp.lower().endswith(".fbx") else bpy.ops.import_scene.gltf)(filepath=exp)
        new = [o for o in bpy.data.objects if o not in before]
        arms = [o for o in new if o.type == "ARMATURE"]
        check("job: the export carries the skeleton and a skinned mesh",
              bool(arms) and "pelvis" in arms[0].data.bones and any(o.type == "MESH" and len(o.vertex_groups) > 10 for o in new),
              "%d bones" % (len(arms[0].data.bones) if arms else 0))
print("T_AR %s" % ("ALL OK" if not FAILS else "FAILED: " + "; ".join(FAILS)), flush=True)
