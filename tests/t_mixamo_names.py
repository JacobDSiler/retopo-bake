"""Joint detection must work with Mixamo bone names as well as AccuRIG/CC names.
blender -b --python tests/t_mixamo_names.py -- morna-base-layer-8k.glb"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
from retopo_bake.core import intent, rig
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = bpy.data.objects["meshes_0_"]; arm = rig.find_armature(src)
def labels():
    j = intent.joint_loops(src, arm)
    return sorted(l["label"].split()[0] for l in j)
base = labels(); print("T_MX cc names   ", len(base), base)
M = {"Upperarm": "Arm", "Forearm": "ForeArm", "Hand": "Hand", "Thigh": "UpLeg", "Calf": "Leg", "Foot": "Foot"}
n = 0
for b in arm.data.bones:
    nm = b.name
    for side, full in (("_L_", "Left"), ("_R_", "Right")):
        for k, v in M.items():
            if nm == "CC_Base" + side + k:
                new = "mixamorig:" + full + v
                vg = src.vertex_groups.get(nm)
                if vg: vg.name = new
                b.name = new; n += 1
    if nm == "CC_Base_Head":
        new = "mixamorig:Head"; vg = src.vertex_groups.get(nm)
        if vg: vg.name = new
        b.name = new; n += 1
print("T_MX renamed", n)
mx = labels(); print("T_MX mixamo names", len(mx), mx)
print("T_MX same joints:", base == mx)

if os.environ.get("RUN"):
    import tempfile
    from retopo_bake.core import pipeline, quadwild
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
    st = pipeline.Settings(target_faces=9000, name="mx", auto_optimize=False, heal=True, intent=True, detail_aware=True,
                           engine="QUADWILD", intent_loops=True, symmetry="X")
    low, rep = pipeline.step_retopo(src, st)
    print("T_MX run", rep["method"], rep["quads"], rep["notes"])
