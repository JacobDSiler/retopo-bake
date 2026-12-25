"""Pose the rig through stress poses and compare skinned low vs skinned source.
blender -b <blend with src+low+armature> --python tests/t_skin.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from retopo_bake.core import skin_check, rig
low = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("_low")][0]
src = bpy.data.objects[low["rb_source"]]
arm = rig.find_armature(low)
print("T_SKIN low", low.name, "arm", arm.name, "groups", len(low.vertex_groups))
r = skin_check.check(src, low, arm)
print("T_SKIN rest mean %.2f mm" % (1000 * r["rest_mean"]), "poses", len(r["poses"]))
