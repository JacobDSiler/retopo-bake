"""Auto-detect: every test model should be named the right kind, with a sensible budget.
blender -b --python tests/t_profiles.py -- <folder with the test .glb files>"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from mathutils import Matrix
from retopo_bake.core import profiles, rig, garment
T = sys.argv[sys.argv.index("--") + 1].rstrip("/\\") + os.sep
def load(f):
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=T + f)
    for o in list(bpy.data.objects):
        if o.name.endswith("_low") or o.name.startswith("Icosphere") or o.name.endswith("_rig"): bpy.data.objects.remove(o)
    return max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
def show(tag, ob, want):
    t = time.time(); d = profiles.detect(ob, bpy.context.scene); f = d["facts"]
    s, lines = profiles.recommend(d["kind"], "STANDARD", f)
    print("T_PF %-34s -> %-9s %s | %s | thin %.2f hollow %s mirror %.2f intricacy %.2f | %s | %.1fs" % (
        tag, d["kind"], "OK  " if d["kind"] == want else "WRONG (want %s)" % want, d["why"], f.get("thin", 0), f.get("hollow"), f.get("mirror_x", 0), f.get("intricacy", 0), "; ".join(lines), time.time() - t), flush=True)
    return d["kind"] == want
ok = []
for f, want in (("Morna_multi_retopo.glb", "CHAR_RIG"), ("morna-base-layer-8k.glb", "CHAR_RIG"), ("Multi armature character.glb", "CHAR_RIG")):
    if not os.path.exists(T + f): continue
    ob = load(f); ok.append(show(f, ob, want))
    # the same figure with its rig stripped
    for m in list(ob.modifiers): ob.modifiers.remove(m)
    w = ob.matrix_world.copy(); ob.parent = None; ob.matrix_world = w; ob.vertex_groups.clear()
    for o in list(bpy.data.objects):
        if o.type == "ARMATURE": bpy.data.objects.remove(o)
    ok.append(show(f + " (rig removed)", ob, "CHAR"))
if os.path.exists(T + "morna-embroidered-coat-8k.glb"):
    ob = load("morna-embroidered-coat-8k.glb"); ok.append(show("coat, alone", ob, "CLOTHING"))
    body = load("Morna_multi_retopo.glb"); arm = rig.find_armature(body)
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=T + "morna-embroidered-coat-8k.glb"); coat = [o for o in bpy.data.objects if o not in before and o.type == "MESH"][0]
    garment.auto_align(coat, body, arm, log=lambda *a: None); ok.append(show("coat, placed on Morna", coat, "CLOTHING"))
    garment.fit([coat], body, arm, log=lambda *a: None); ok.append(show("coat, fitted to the rig", coat, "CLOTHING"))
    ok.append(show("Morna with the coat in the scene", body, "CHAR_RIG"))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.03, minor_radius=0.006, location=(0.371, 0.049, 0.786), rotation=(0, 1.57, 0)); ok.append(show("bracelet on her wrist", bpy.context.active_object, "ACCESSORY"))
if os.path.exists(T + "Chair_multi_retopo.glb"):
    ok.append(show("Chair", load("Chair_multi_retopo.glb"), "PROP"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_monkey_add(); ok.append(show("Suzanne", bpy.context.active_object, "PROP"))
bpy.ops.mesh.primitive_cube_add(); ok.append(show("cube", bpy.context.active_object, "PROP"))
print("T_PF %d of %d right" % (sum(ok), len(ok)))
