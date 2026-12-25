"""Build the animated deformation demo, step through its peak frames, check the rig really moves and that
Stop restores everything. blender -b <blend with src+low+armature> --python tests/t_skin_anim.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import skin_check, rig
low = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("_low")][0]
src = bpy.data.objects[low["rb_source"]]
arm = rig.find_armature(low)
rest = np.array([tuple(low.matrix_world @ v.co) for v in low.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
a, b = skin_check.build_animation(src, low, arm)
print("T_ANIM frames", a, b, "action", arm.animation_data.action.name)
sc = bpy.context.scene
for name, f in skin_check.peak_frames(arm):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    P = np.array([tuple(low.matrix_world @ v.co) for v in low.evaluated_get(dg).data.vertices])
    d, _ = skin_check._measure_pair(src, low)
    print("T_ANIM %-15s frame %3d low moved up to %.0f mm, drift max %.2f mm" % (name, f, 1000 * np.linalg.norm(P - rest, axis=1).max(), 1000 * d.max()))
    assert np.linalg.norm(P - rest, axis=1).max() > 0.03, "rig did not move"
sc.frame_set(1)
assert skin_check.clear_animation(arm, src, low)
dg = bpy.context.evaluated_depsgraph_get()
P = np.array([tuple(low.matrix_world @ v.co) for v in low.evaluated_get(dg).data.vertices])
assert np.abs(P - rest).max() < 1e-6, "rest pose not restored"
assert arm.animation_data is None or arm.animation_data.action is None
print("T_ANIM OK")
