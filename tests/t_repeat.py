"""Run Make Game-Ready twice from the same source and check the first result survives untouched.
blender -b --python tests/t_repeat.py"""
import os, sys, tempfile, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import retopo_bake
bpy.ops.wm.read_factory_settings(use_empty=True)
retopo_bake.register()
out = tempfile.mkdtemp(prefix="rb_rep_")
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
src = bpy.context.active_object; src.name = "hero"
bpy.ops.object.shade_smooth()
rb = bpy.context.scene.rb
rb.source = src; rb.outdir = out; rb.res = "1024"; rb.target_faces = 300
rb.uv_pack_res = "512"; rb.split_islands = False; rb.pass_ao = False; rb.pass_roughness = False
rb.pass_metallic = False; rb.auto_export = True; rb.samples_geo = 1
def run():
    r = bpy.ops.rb.game_ready()
    print("RUN", r)
def digest(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
run()
lows = [o.name for o in bpy.data.objects if o.name.endswith("_low")]
files1 = {f: digest(os.path.join(out, f)) for f in os.listdir(out)}
low1 = bpy.data.objects["hero_low"]; mat1 = low1.data.materials[0].name
tex1 = [n.image.filepath for n in low1.data.materials[0].node_tree.nodes if n.type == "TEX_IMAGE"]
run()
lows2 = sorted(o.name for o in bpy.data.objects if o.name.endswith("_low"))
files2 = {f: digest(os.path.join(out, f)) for f in os.listdir(out)}
print("LOWS", lows, "->", lows2)
ok = lows2 == ["hero_low", "hero_v2_low"]
ok &= all(files2.get(f) == h for f, h in files1.items())          # run-1 files byte-identical
ok &= low1.data.materials[0].name == mat1 and low1.data.materials[0].name != bpy.data.objects["hero_v2_low"].data.materials[0].name
tex1b = [n.image.filepath for n in low1.data.materials[0].node_tree.nodes if n.type == "TEX_IMAGE"]
ok &= tex1 == tex1b
print("NEW FILES", sorted(set(files2) - set(files1)))
print("REPEAT OK" if ok else "REPEAT FAILED")
