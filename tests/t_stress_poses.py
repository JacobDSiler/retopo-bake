"""The test animation's poses bend the right way on real rigs: fingers curl towards the palm (not backwards), knees
fold the foot up behind, helper bones (twist, share) are never turned, a head turn stays under 60 degrees in total.
blender -b --python tests/t_stress_poses.py -- rigged1.glb [rigged2.glb ...]"""
import os, sys, re, math
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from retopo_bake.core import skin_check
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print("T_SP   %-52s %s %s" % (name, "ok" if cond else "FAIL", extra))
for f in sys.argv[sys.argv.index("--") + 1:]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=f)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    print("T_SP", os.path.basename(f), len(arm.pose.bones), "bones")
    poses = dict(skin_check.stress_poses(arm))
    wh = lambda b: arm.matrix_world @ b.head
    def apply(ops):
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0)
        for pb, axis, deg in ops:
            pb.rotation_quaternion = skin_check._world_rot(arm, pb, axis, deg)
        bpy.context.view_layer.update()
    turned = {pb.name for ops in poses.values() for pb, a, d in ops}
    check("no twist/share/toe bone is turned as a limb or finger", not [n for n in turned if re.search(r"share|toe", n, re.I) or (re.search("twist", n, re.I) and not re.search("neck", n, re.I))], str(sorted(n for n in turned if re.search("twist|share|toe", n, re.I))[:4]))
    for side in ("l", "r"):
        tips = [b for b in arm.pose.bones if re.search(r"index_?0?3", b.name, re.I) and re.search(skin_check._SIDE[side], b.name, re.I)]
        hand = [b for b in arm.pose.bones if re.search(r"hand", b.name, re.I) and re.search(skin_check._SIDE[side], b.name, re.I)]
        foot = [b for b in arm.pose.bones if re.search(r"foot", b.name, re.I) and re.search(skin_check._SIDE[side], b.name, re.I)]
        apply([]); t0, h0, f0 = wh(tips[0]).copy(), wh(hand[0]).copy(), wh(foot[0]).copy()
        apply(poses["fingers curled"]); t1 = wh(tips[0]).copy()
        check("%s index finger curls down towards the palm" % side, t1.z < t0.z - 0.004 and (t1 - h0).length < (t0 - h0).length, "tip z %.3f -> %.3f" % (t0.z, t1.z))
        apply(poses["knees bent"]); f1 = wh(foot[0]).copy()
        check("%s knee folds the foot up and back" % side, f1.z > f0.z + 0.1 and f1.y > f0.y + 0.1, "foot y %.2f->%.2f z %.2f->%.2f" % (f0.y, f1.y, f0.z, f1.z))
        apply(poses["arms down"]); h1 = wh(hand[0]).copy()
        check("%s arm comes down to the side" % side, h1.z < h0.z - 0.1 and abs(h1.x) < abs(h0.x))
        apply(poses["elbows bent"]); h1 = wh(hand[0]).copy()
        check("%s elbow brings the hand forward" % side, h1.y < h0.y - 0.1)
    check("head turn adds up to 55 degrees", "head turn" in poses and abs(sum(d for b, a, d in poses["head turn"]) - 55) < 0.5, str([(b.name, round(d)) for b, a, d in poses.get("head turn", [])]))
    check("spine bend adds up to 35 degrees", "spine bend" in poses and abs(sum(d for b, a, d in poses["spine bend"]) + 35) < 0.5, str([b.name for b, a, d in poses.get("spine bend", [])]))
print("T_SP", "ALL OK" if ok else "FAILED")
