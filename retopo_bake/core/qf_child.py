"""Run Quadriflow on one mesh in a Blender of its own.     blender -b --factory-startup --python qf_child.py -- <dir>

Quadriflow sometimes stops the whole program on a mesh it dislikes ("wrong init"), and nothing in Python can catch
that. Run here, the only thing it can take down is this throwaway process; the caller sees a missing result and tries
something else. Reads <dir>/in.blend (one mesh) and <dir>/args.json, writes <dir>/out.blend."""
import json
import os
import sys

import bpy

d = sys.argv[sys.argv.index("--") + 1]
with open(os.path.join(d, "args.json"), encoding="utf-8") as f:
    a = json.load(f)
with bpy.data.libraries.load(os.path.join(d, "in.blend")) as (src, dst):
    dst.meshes = list(src.meshes)
me = dst.meshes[0]
me.use_mirror_x, me.use_mirror_y, me.use_mirror_z = a["mirror"]
ob = bpy.data.objects.new("qf", me)
bpy.context.scene.collection.objects.link(ob)
for o in bpy.context.view_layer.objects:
    o.select_set(False)
ob.select_set(True)
bpy.context.view_layer.objects.active = ob
kw = dict(mode="FACES", target_faces=int(a["target_faces"]), use_mesh_symmetry=bool(a["use_symmetry"]),
          use_preserve_sharp=bool(a["preserve_sharp"]), use_preserve_boundary=bool(a["preserve_boundary"]),
          preserve_attributes=False, preserve_paint_mask=False, smooth_normals=True, seed=int(a["seed"]))
# option names differ between Blender versions (preserve_paint_mask became preserve_attributes): pass only the ones
# this Blender knows, so an unknown name can never stop the engine from running at all
known = {p_.identifier for p_ in bpy.ops.object.quadriflow_remesh.get_rna_type().properties}
bpy.ops.object.quadriflow_remesh(**{k: v for k, v in kw.items() if k in known})
ob.data.name = "qf_result"
bpy.data.libraries.write(os.path.join(d, "out.blend"), {ob.data}, fake_user=True)
