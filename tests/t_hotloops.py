import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import pipeline, intent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
s = pipeline.Settings(intent=True, intent_deform=True)
L = intent.hot_loops(src, s)
print("T_HL n", len(L), [(q["label"], round(q["hot"], 2), len(q["pts"])) for q in L])
if os.environ.get("HL_RENDER"):
    from mathutils import Vector
    for q in L:
        cu = bpy.data.curves.new("r", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.004
        sp = cu.splines.new("POLY"); sp.points.add(len(q["pts"]) - 1); sp.use_cyclic_u = True
        for i, p in enumerate(q["pts"]): sp.points[i].co = (*p, 1)
        ob = bpy.data.objects.new("ring", cu); bpy.context.scene.collection.objects.link(ob)
        m = bpy.data.materials.new("m"); m.diffuse_color = (1, .1, .1, 1); ob.data.materials.append(m)
    sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.color_type = "MATERIAL"
    sc.render.resolution_x = 900; sc.render.resolution_y = 1100
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = 2.1; cam.location = (0, -6, 0.0 + 0.9); cam.rotation_euler = (1.5708, 0, 0); cam.data.clip_end = 100
    sc.render.filepath = os.environ["HL_RENDER"]; bpy.ops.render.render(write_still=True)
