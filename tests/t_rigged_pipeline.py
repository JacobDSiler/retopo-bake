"""Make Game-Ready on a skinned source: the low-poly must come out skinned and the GLB must contain the skin.
blender -b --python tests/t_rigged_pipeline.py"""
import os, sys, tempfile, json, struct
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register()
out = tempfile.mkdtemp(prefix="rb_rig_")
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.5); src = bpy.context.active_object; src.name = "hero"
bpy.ops.object.shade_smooth()
bpy.ops.object.armature_add(location=(0, 0, 0)); arm = bpy.context.active_object
bpy.ops.object.mode_set(mode="EDIT")
e = arm.data.edit_bones; e[0].name = "lower"; e[0].head = (0, 0, -0.5); e[0].tail = (0, 0, 0)
b = e.new("upper"); b.head = (0, 0, 0); b.tail = (0, 0, 0.5); b.parent = e["lower"]
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT"); src.select_set(True); arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
rb = bpy.context.scene.rb
rb.source = src; rb.outdir = out; rb.res = "1024"; rb.target_faces = 300
rb.uv_pack_res = "512"; rb.split_islands = False; rb.pass_ao = False; rb.pass_roughness = False
rb.pass_metallic = False; rb.samples_geo = 1
print("RUN", bpy.ops.rb.game_ready())
low = bpy.data.objects["hero_low"]
glb = os.path.join(out, "hero.glb")
data = open(glb, "rb").read()
jl = struct.unpack("<I", data[12:16])[0]
js = json.loads(data[20:20 + jl])
ok = any(m.type == "ARMATURE" for m in low.modifiers) and len(low.vertex_groups) == 2
ok &= len(js.get("skins", [])) == 1 and len(js["skins"][0]["joints"]) == 2
print("SKINS", len(js.get("skins", [])), "groups", [v.name for v in low.vertex_groups], "parent", low.parent)
print("RIGGED PIPELINE OK" if ok else "RIGGED PIPELINE FAILED")
