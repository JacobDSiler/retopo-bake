"""Render high-poly (original material) vs low-poly (baked material) from the same cameras and diff."""
import sys, os, math
import bpy, numpy as np
S = os.environ.get("RB_SCRATCH", os.path.join(os.environ.get("TEMP", "/tmp"), "rb_test_"))
blend = os.environ.get("BLEND", S + "t_pipeline.blend")
bpy.ops.wm.open_mainfile(filepath=blend)
low = [o for o in bpy.data.objects if o.name.endswith("_low")][0]
src = [o for o in bpy.data.objects if o.type == "MESH" and o != low][0]
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = int(os.environ.get("RSAMPLES", 24)); sc.cycles.device = "CPU"
sc.cycles.use_denoising = False
sc.render.resolution_x = sc.render.resolution_y = int(os.environ.get("RRES", 768))
sc.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.6, 0.62, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.8
sc.world = w
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 2.5
so = bpy.data.objects.new("sun", sun); bpy.context.collection.objects.link(so); so.rotation_euler = (math.radians(50), 0, math.radians(30))
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = 1.15
co = bpy.data.objects.new("cam", cam); bpy.context.collection.objects.link(co); sc.camera = co
only = os.environ.get("VIEWS")
views = {"front": ((0.0, -3, 0.5), (math.radians(90), 0, 0)), "back": ((0.0, 3, 0.5), (math.radians(90), 0, math.radians(180))),
         "head": ((0.0, -3, 0.82), (math.radians(90), 0, 0))}
cam.ortho_scale = 1.15
if only:
    views = {k: v for k, v in views.items() if k in only.split(",")}
out = {}
for vname, (loc, rot) in views.items():
    if vname == "head": cam.ortho_scale = float(os.environ.get("HEADSCALE", 0.3))
    else: cam.ortho_scale = 1.15
    co.location = loc; co.rotation_euler = rot
    for tag, show, hide in (("hi", src, low), ("lo", low, src)):
        show.hide_render = False; hide.hide_render = True
        sc.render.filepath = S + "cmp_%s_%s.png" % (vname, tag)
        bpy.ops.render.render(write_still=True)
        out[(vname, tag)] = sc.render.filepath
for vname in views:
    a = bpy.data.images.load(out[(vname, "hi")]); b = bpy.data.images.load(out[(vname, "lo")])
    A = np.array(a.pixels[:]).reshape(-1, 4)[:, :3]; B = np.array(b.pixels[:]).reshape(-1, 4)[:, :3]
    print("DIFF", vname, "mean abs", round(float(np.abs(A - B).mean()), 4), "p99", round(float(np.percentile(np.abs(A - B).max(1), 99)), 3))
