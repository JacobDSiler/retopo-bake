"""Morna at 13000 with QuadWild (deformation flow off) vs Quadriflow: stats + shaded/wire renders.
QW_LINUX=/path/to/linux blender -b --python tests/t_qw_shots.py -- morna.glb outdir"""
import os, sys, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from mathutils import Vector
from retopo_bake.core import pipeline, quadwild, detail
a = sys.argv[sys.argv.index("--") + 1:]
glb, out = a[0], a[1]; os.makedirs(out, exist_ok=True)
if os.environ.get("QW_LINUX"):
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
res = {}
for eng in os.environ.get("ENGINES", "QUADWILD,QUADRIFLOW").split(","):
    s = pipeline.Settings(target_faces=13000, name="m_" + eng, auto_optimize=os.environ.get('AUTO', '1') == '1', heal=os.environ.get('HEAL', '1') == '1', intent=True,
                          detail_aware=True, engine=eng, engine_field=False, intent_loops=os.environ.get('LOOPS', '0') == '1', symmetry="X")
    t = time.time()
    low, rep = pipeline.step_retopo(src, s)
    res[eng] = low
    print("T_SH %s method %s faces %d quads %d verts %d %.0fs" % (eng, rep["method"], rep["faces"], rep["quads"], rep["verts"], time.time() - t))
    for k in ("deviation", "dev", "dev_max", "dev_mean", "open_edges"):
        if k in rep: print("T_SH %s %s=%s" % (eng, k, rep[k]))
    print("T_SH %s notes %s" % (eng, rep["notes"]))
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.scene.collection.objects.link(cam)
sc = bpy.context.scene; sc.camera = cam; sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.type = "SOLID"; sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "SINGLE"
sc.display.shading.single_color = (0.75, 0.75, 0.75); sc.render.resolution_x = 1400; sc.render.resolution_y = 1400
cam.data.clip_end = 100
P = detail.world_arrays(src)[0]; mid = P.mean(0); h = float(np.ptp(P[:, 2]))
views = {"full": (mid, h * 1.35), "torso": (mid + np.array([0, 0, h * .18]), h * .5),
         "hips": (mid - np.array([0, 0, h * .12]), h * .45), "head": (mid + np.array([0, 0, h * .42]), h * .22),
         "knee": (mid + np.array([0.05, 0, -h * .25]), h * .3), "arm": (mid + np.array([0.45, 0, h * .15]), h * .35)}
cam.data.type = "ORTHO"
for name, (ctr, dist) in views.items():
    cam.data.ortho_scale = dist * 1.6 if name == "full" else dist * 1.2
    cam.location = Vector(ctr) + Vector((0, -5, 0)); cam.rotation_euler = (1.5708, 0, 0)
    for label, ob in [("raw", src)] + [(k, v) for k, v in res.items()]:
        for o in bpy.data.objects:
            if o.type == "MESH": o.hide_render = o is not ob
        for mode in ("solid", "wire"):
            if label == "raw" and mode == "wire": continue
            for m in [m for m in ob.modifiers if m.name == "rbw"]: ob.modifiers.remove(m)
            if mode == "wire":
                m = ob.modifiers.new("rbw", "WIREFRAME"); m.thickness = 0.0009 * (1 if name == "full" else 0.6); m.use_replace = False
            sc.render.filepath = os.path.join(out, "%s_%s_%s.png" % (name, label.lower(), mode))
            bpy.ops.render.render(write_still=True)
            for m in [m for m in ob.modifiers if m.name == "rbw"]: ob.modifiers.remove(m)
print("T_SH DONE")
