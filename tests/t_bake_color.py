"""Baked colour is the source's colour, 1:1: Game-Ready on a textured model, then the baked base colour is compared
with the source texture at matching points on the surface.
blender -b --python tests/t_bake_color.py -- <model.glb>     (env OUT, QW_LINUX)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from mathutils.kdtree import KDTree
import retopo_bake
from retopo_bake import jobs, props
from retopo_bake.core import compat
retopo_bake.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
rb = bpy.context.scene.rb
retopo_bake._watch()
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.context.view_layer.objects.active = max(ms, key=lambda o: len(o.data.vertices))
retopo_bake._seen = None; retopo_bake._watch()
out = os.environ.get("OUT", "/tmp/rb_col"); rb.res = "1024"; rb.outdir = out
src = rb.source
jobs.start(bpy.context.scene, "game_ready", props.settings_to_pipeline(rb, "coltest"), src=src, auto_export=False)
t = time.time()
while jobs.running() and time.time() - t < 1500:
    time.sleep(0.4); jobs._poll()
low = rb.lowpoly
assert low is not None, "no result: %s" % rb.status

def pixels(im):
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., :3]

def vert_uv(ob):
    uv = np.zeros((len(ob.data.vertices), 2))
    lay = ob.data.uv_layers.active.data
    for l in ob.data.loops:
        uv[l.vertex_index] = lay[l.index].uv
    return uv

def sample(A, uv):
    h, w = A.shape[:2]
    return A[np.clip((uv[:, 1] % 1) * h, 0, h - 1).astype(int), np.clip((uv[:, 0] % 1) * w, 0, w - 1).astype(int)]

bsdf = compat.principled(src.material_slots[0].material.node_tree.nodes)
S = pixels(bsdf.inputs["Base Color"].links[0].from_node.image)
bim = next(im for im in bpy.data.images if im.filepath and "coltest_basecolor" in im.filepath)
B = pixels(bim)
kd = KDTree(len(src.data.vertices))
for v in src.data.vertices:
    kd.insert(src.matrix_world @ v.co, v.index)
kd.balance()
near = [kd.find(low.matrix_world @ v.co) for v in low.data.vertices]
idx = np.array([n[1] for n in near]); d = np.array([n[2] for n in near])
ok = d <= np.percentile(d, 50)                      # only where a low vertex sits right on a source vertex
cs, cb = sample(S, vert_uv(src)[idx][ok]), sample(B, vert_uv(low)[ok])
ratio = cb.mean(0) / np.maximum(cs.mean(0), 1e-6)
diff = float(np.median(np.abs(cb - cs)))
print("T_BC %d points | source mean %s | baked mean %s | ratio %s | median difference %.3f (of 1.0)" % (
    int(ok.sum()), cs.mean(0).round(3), cb.mean(0).round(3), ratio.round(3), diff), flush=True)
good = bool(np.all(np.abs(ratio - 1) < 0.04) and diff < 0.04)
print("T_BC %s" % ("ALL OK" if good else "FAIL: the baked colour is not the source's colour"), flush=True)
