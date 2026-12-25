"""QuadWild engine on Morna: plain vs deformation-steered field. Needs the Linux binaries:
QW_LINUX=/path/to/linux blender -b --python tests/t_quadwild.py -- [morna.glb]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np, tempfile
from retopo_bake.core import pipeline, quadwild, qwengine
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if os.environ.get("QW_LINUX"):          # test sandbox: point the wrapper at the Linux build
    d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
assert qwengine.available(), "no QuadWild binaries"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0] if args else os.path.join(here, "Morna_multi_retopo.glb"))
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
for field in (False, True):
    s = pipeline.Settings(target_faces=6000, name="m%d" % field, auto_optimize=False, heal=False, intent=True,
                          detail_aware=True, engine="QUADWILD", engine_field=field, symmetry="")
    t = time.time()
    low, rep = pipeline.step_retopo(src, s)
    me = low.data
    ne = len({tuple(sorted((e.vertices[0], e.vertices[1]))) for e in me.edges})
    print("T_QW field=%s method %s faces %d quads %d verts %d %.0fs notes %s" % (
        field, rep["method"], rep["faces"], rep["quads"], rep["verts"], time.time() - t, rep["notes"]))
    assert rep["method"] == "quadwild", rep
    assert rep["quads"] >= 0.9 * rep["faces"]
    assert 0.5 * 6000 < rep["faces"] < 2.0 * 6000
    if "dev" in rep:
        print("T_QW dev", rep["dev"])
    if os.environ.get("QW_RENDER"):
        from mathutils import Vector
        for o in bpy.data.objects:
            if o is not low: o.hide_render = True; o.hide_viewport = True
        cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.scene.collection.objects.link(cam)
        bpy.context.scene.camera = cam
        P = np.array([tuple(low.matrix_world @ v.co) for v in low.data.vertices]); mid = P.mean(0); h = np.ptp(P[:, 2])
        for nm, ctr, dist in (("full", mid, h * 2.2), ("torso", mid + np.array([0, 0, h * 0.15]), h * 1.0)):
            cam.location = Vector(ctr) + Vector((0, -dist, 0)); cam.rotation_euler = (1.5708, 0, 0)
            cam.data.clip_end = 100
            sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"
            sc.display.shading.type = "SOLID"; sc.render.resolution_x = sc.render.resolution_y = 1200
            low.show_wire = True; low.show_all_edges = True
            sc.render.filepath = "/tmp/qw_%s_%s.png" % ("field" if field else "plain", nm)
            bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam)
    bpy.data.objects.remove(low)
print("T_QW OK")
