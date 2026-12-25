"""Headless checks for core/rig.py and core/naming.py. Run: blender -b --python tests/t_rig.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, mathutils
from retopo_bake.core import rig, naming, config

bpy.ops.wm.read_factory_settings(use_empty=True)
ok = True
def check(c, msg):
    global ok
    print(("PASS " if c else "FAIL ") + msg)
    ok = ok and bool(c)

# --- naming
check(naming.unique_asset("morna") == "morna", "free name stays")
bpy.data.objects.new("morna" + config.LOW_SUFFIX, bpy.data.meshes.new("x"))
n2 = naming.unique_asset("morna")
check(n2 == "morna_v2", "second run is versioned (%s)" % n2)
bpy.data.materials.new("morna_v2_mat")
check(naming.unique_asset("morna") == "morna_v3", "material collision skips to v3")

# --- rigged source
bpy.ops.mesh.primitive_cylinder_add(vertices=32, depth=2.0, radius=0.3, location=(0, 0, 0))
src = bpy.context.active_object; src.name = "src"
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(number_cuts=8); bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.armature_add(location=(0, 0, 0)); arm = bpy.context.active_object
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones; eb[0].name = "lower"; eb[0].head = (0, 0, -1); eb[0].tail = (0, 0, 0)
b2 = eb.new("upper"); b2.head = (0, 0, 0); b2.tail = (0, 0, 1); b2.parent = eb["lower"]
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT"); src.select_set(True); arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
check(rig.find_armature(src) == arm, "find_armature on source")
check(len(src.vertex_groups) >= 2, "source has bone vertex groups")

bpy.ops.mesh.primitive_cylinder_add(vertices=12, depth=2.0, radius=0.3, location=(0, 0, 0))
low = bpy.context.active_object; low.name = "low"
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(number_cuts=3); bpy.ops.object.mode_set(mode="OBJECT")
r = rig.transfer_weights(src, low, arm, 4)
check(r["groups"] >= 2 and r["missed"] == 0, "weights transferred: %s" % r)
check(any(m.type == "ARMATURE" and m.object == arm for m in low.modifiers), "armature modifier on low")
tot = [sum(g.weight for g in v.groups) for v in low.data.vertices]
check(min(tot) > 0.99 and max(tot) < 1.01, "weights normalised (%.3f..%.3f)" % (min(tot), max(tot)))
check(max(len(v.groups) for v in low.data.vertices) <= 4, "max 4 influences")
# top of the low should follow 'upper', bottom 'lower'
top = max(low.data.vertices, key=lambda v: v.co.z); bot = min(low.data.vertices, key=lambda v: v.co.z)
w = lambda v, n: sum(g.weight for g in v.groups if low.vertex_groups[g.group].name == n)
print("W", w(top,"upper"), w(top,"lower"), w(bot,"upper"), w(bot,"lower"))
check(w(top, "upper") > 0.7 and w(bot, "lower") > 0.7, "weights point at the right bones")

# --- attach to bone
bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.5, 0, 0.8)); c1 = bpy.context.active_object
bpy.ops.mesh.primitive_cube_add(size=0.2, location=(-0.5, 0, 0.8)); c2 = bpy.context.active_object
before1, before2 = c1.matrix_world.copy(), c2.matrix_world.copy()
done, sk = rig.attach_to_bone([c1], arm, "upper", "PARENT")
done2, sk2 = rig.attach_to_bone([c2], arm, "upper", "SKIN")
def same(a, b): return all(abs(a[i][j] - b[i][j]) < 1e-4 for i in range(4) for j in range(4))
check(same(c1.matrix_world, before1), "PARENT keeps world transform")
check(same(c2.matrix_world, before2), "SKIN keeps world transform")
check(c1.parent_type == "BONE" and c1.parent_bone == "upper", "PARENT is a bone parent")
check(any(m.type == "ARMATURE" for m in c2.modifiers) and "upper" in c2.vertex_groups, "SKIN has group + modifier")
# pose the bone: both cubes must follow
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
arm.pose.bones["upper"].rotation_mode = "XYZ"
arm.pose.bones["upper"].rotation_euler = (0.0, 0.8, 0.0)
bpy.ops.object.mode_set(mode="OBJECT"); bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
check(not same(c1.evaluated_get(dg).matrix_world, before1), "PARENT cube follows the posed bone")
ev = c2.evaluated_get(dg)
p0 = before2.translation; mv = ev.data.vertices[0].co if False else None
vs = [ev.matrix_world @ v.co for v in ev.to_mesh().vertices]
cen = sum(vs, mathutils.Vector()) / len(vs)
check((cen - p0).length > 0.05, "SKIN cube follows the posed bone (moved %.2f)" % (cen - p0).length)
print("ALL OK" if ok else "SOME FAILED")
