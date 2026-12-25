"""Voxel remesh in a Blender of its own, on one thread. Run as:  blender -b --factory-startup -t 1 --python vx_child.py -- <dir>

Blender's voxel remesh spreads its work over every processor core, and the cores finish in a different order each
time, so the last digit of the vertex positions differs from run to run. Nothing a person could see - but the quad
engine that draws on the result is so sensitive that the same model came out at 1,400 quads in one run and 1,700
in the next, with holes in one and none in the other. On a single thread the remesh is identical every time."""
import json
import os
import sys

import bpy
from mathutils import Matrix

d = sys.argv[sys.argv.index("--") + 1]
with open(os.path.join(d, "args.json"), encoding="utf-8") as f:
    a = json.load(f)
with bpy.data.libraries.load(os.path.join(d, "in.blend")) as (src, dst):
    dst.meshes = list(src.meshes)[:1]
me = dst.meshes[0]
ob = bpy.data.objects.new("vx", me)
bpy.context.scene.collection.objects.link(ob)
ob.matrix_world = Matrix([a["matrix"][i:i + 4] for i in range(0, 16, 4)])
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
me.remesh_voxel_size = float(a["voxel"])
me.remesh_voxel_adaptivity = 0.0
bpy.ops.object.voxel_remesh()
ob.data.name = "vx_result"
bpy.data.libraries.write(os.path.join(d, "out.blend"), {ob.data}, fake_user=True)
