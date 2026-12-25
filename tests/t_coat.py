"""Place and fit morna-embroidered-coat-8k.glb on a rigged Morna, pose her, render. blender -b --python tests/t_coat.py -- outdir Morna_multi_retopo.glb"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from mathutils import Vector, Matrix
from retopo_bake.core import garment, rig
T=os.path.dirname(os.path.abspath(__file__))+os.sep; out=sys.argv[sys.argv.index("--")+1]; bodyf=sys.argv[sys.argv.index("--")+2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=T+bodyf)
for o in list(bpy.data.objects):
    if o.name.endswith("_low") or o.name.startswith("Icosphere") or o.name.endswith("_rig"): bpy.data.objects.remove(o)
body=max([o for o in bpy.data.objects if o.type=="MESH" and rig.find_armature(o) is not None], key=lambda o:len(o.data.vertices)); arm=rig.find_armature(body)
before=set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=T+"morna-embroidered-coat-8k.glb"); coat=[o for o in bpy.data.objects if o not in before and o.type=="MESH"][0]
import time; t=time.time()
print("COAT align", garment.auto_align(coat, body, arm, log=lambda *a: print("COAT log",*a)))
rep=garment.fit([coat], body, arm, skirt=os.environ.get("SKIRT","AUTO"), leg_pull=float(os.environ.get("PULL","0.6")), log=lambda *a: print("COAT log",*a)); print("COAT fit %.0fs"%(time.time()-t), rep)
info=garment.skeleton_info(arm)
def pose(spec):
    for pb in arm.pose.bones: pb.matrix_basis=Matrix.Identity(4); pb.rotation_mode="QUATERNION"
    bpy.context.view_layer.update()
    for b,ax,dg in spec:
        pb=arm.pose.bones[b]; Rr=(arm.matrix_world@pb.bone.matrix_local).to_3x3().normalized()
        pb.rotation_quaternion=(Rr.inverted()@Matrix.Rotation(math.radians(dg),3,Vector(ax))@Rr).to_quaternion()
    bpy.context.view_layer.update()
Lt,Rt=info["legs"][0]["thigh"],info["legs"][1]["thigh"]
ups=[b.name for b in arm.data.bones if garment._UPARM.search(garment._bn(b.name)) and "twist" not in b.name.lower()]
ups=sorted(ups,key=lambda n:(arm.matrix_world@arm.data.bones[n].head_local).x); print("COAT upperarms",ups)
fore=[b.name for b in arm.data.bones if re.search("forearm|lowerarm",b.name.lower()) and "twist" not in b.name.lower()] if (re:=__import__("re")) else []
POSES={"rest":[],"stride":[(Lt,(1,0,0),-40),(Rt,(1,0,0),30)],"armsdown":[(ups[0],(0,1,0),-65),(ups[-1],(0,1,0),65)],"reach":[(ups[0],(0,0,1),60),(ups[-1],(0,1,0),65),(Lt,(1,0,0),-25)]}
sc=bpy.context.scene; sc.render.engine="BLENDER_WORKBENCH"; sc.render.resolution_x=sc.render.resolution_y=1000
sc.display.shading.light="STUDIO"; sc.display.shading.color_type="TEXTURE"; sc.world=bpy.data.worlds.new("w"); sc.world.color=(.85,.85,.85)
cam=bpy.data.cameras.new("c"); co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co; cam.type="ORTHO"; cam.ortho_scale=1.15
for o in bpy.data.objects: o.hide_render = not (o is body or o is coat)
for pn,spec in POSES.items():
    pose(spec)
    dg=bpy.context.evaluated_depsgraph_get(); e=coat.evaluated_get(dg); m=e.to_mesh(); mv=max((coat.matrix_world@m.vertices[i].co-coat.matrix_world@coat.data.vertices[i].co).length for i in range(0,len(m.vertices),17)); e.to_mesh_clear()
    print("COAT pose",pn,"spec",[(b,dg_) for b,ax,dg_ in spec],"quat",[tuple(round(x,2) for x in arm.pose.bones[b].rotation_quaternion) for b,ax,dg_ in spec],"coat moved max %.3f"%mv, "coat mods",[(m_.type,m_.object.name if m_.object else None) for m_ in coat.modifiers])
    c,w=garment.poke_through([coat],body); print("COAT pose %-9s body pokes through at %d verts (worst %.0f mm)"%(pn,c,w*1000))
    for vn,d in (("front",(0.3,-1,0.1)),("side",(1,-0.1,0.05))):
        d=Vector(d).normalized(); co.location=Vector((0,0,0.5))+d*3; co.rotation_euler=(-d).to_track_quat("-Z","Y").to_euler()
        sc.render.filepath=os.path.join(out,"%s_%s.png"%(pn,vn)); bpy.ops.render.render(write_still=True)
