"""Proof of concept: density-by-warp. Magnify the hands, Quadriflow uniformly, un-warp, compare fingers."""
import bpy, sys, os, math, time, numpy as np
sys.path.insert(0,'/mnt/user-data/outputs/retopo-bake')
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from retopo_bake.core import retopo, config
M=float(os.environ.get('MAG','3.0')); TARGET=int(os.environ.get('TARGET','6000')); TAG=os.environ.get('TAG','warp')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="/mnt/user-data/uploads/retopo-bake/tests/Morna_multi_retopo.glb")
arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0]
src=[o for o in bpy.data.objects if o.type=="MESH" and o.name.startswith("tripo_node")][0]
me=src.data
V=np.array([src.matrix_world@v.co for v in me.vertices]); F=np.array([p.vertices[:] for p in me.polygons])
print("SRC",len(V),len(F),"bbox",V.min(0).round(2),V.max(0).round(2))
# hands: centre = hand bone head, radius from the finger tips
hands=[]
for sd in ('l','r'):
    h=np.array(arm.matrix_world@arm.data.bones['hand_'+sd].head_local)
    tips=[np.array(arm.matrix_world@arm.data.bones[f"{n}_03_{sd}"].tail_local) for n in ('index','middle','ring','pinky','thumb')]
    R=max(np.linalg.norm(t-h) for t in tips)
    c=h+0.45*(np.mean(tips,0)-h)         # centre of the hand mass
    hands.append((c,R*1.0))
    print("HAND",sd,c.round(3),"R",round(R*1.25,4))
def prof(r,R,m):   # radial magnification, Gaussian falloff (monotone r*prof(r) for m<=3.2)
    return 1+(m-1)*np.exp(-(r/R)**2)
def warp(P):
    P=P.copy()
    for c,R in hands:
        d=P-c; r=np.linalg.norm(d,axis=1); f=prof(r,R,M)
        P=np.where((r<3.5*R)[:,None],c+d*f[:,None],P)
    return P
def unwarp(P):
    P=P.copy()
    for c,R in hands:
        d=P-c; rp=np.linalg.norm(d,axis=1)
        lo=np.zeros_like(rp); hi=rp.copy()          # r in [0, r'] ; r' = r*prof(r) is monotone for this profile
        for _ in range(60):
            mid=(lo+hi)/2; v=mid*prof(mid,R,M)
            lo=np.where(v<rp,mid,lo); hi=np.where(v>=rp,mid,hi)
        r=(lo+hi)/2; sel=rp<3.5*R*1.0001+1e-9
        P=np.where((rp< 3.5*R*(1+1e-6))[:,None]&(rp>1e-12)[:,None],c+d*(r/np.maximum(rp,1e-12))[:,None],P)
    return P
# monotonic check
rr=np.linspace(0,3*hands[0][1],2000); assert np.all(np.diff(rr*prof(rr,hands[0][1],M))>0), "warp not monotone"
W=warp(V)
wm=bpy.data.meshes.new('warped'); wm.from_pydata([tuple(p) for p in W],[],[tuple(f) for f in F]); wm.update()
wo=bpy.data.objects.new('warped',wm); bpy.context.scene.collection.objects.link(wo)
t=time.time()
low,rep=retopo.make_lowpoly(wo,target_faces=TARGET,name='warp_low',allow_fallback=False)
print("RETOPO",rep["method"],rep["quads"],"quads in %.0fs"%(time.time()-t))
lv=np.array([v.co[:] for v in low.data.vertices]); lw=np.array([low.matrix_world@v.co for v in low.data.vertices])
U=unwarp(lw)
for v,p in zip(low.data.vertices,U): v.co=Vector(p)
low.data.update()
# measure finger fidelity vs original source
fingers=[f"{n}_0{i}_{s}" for n in ('index','middle','ring','pinky') for i in (1,2,3) for s in ('l','r')]+[f"thumb_0{i}_{s}" for i in (1,2,3) for s in ('l','r')]
ids=[g.index for g in src.vertex_groups if g.name in fingers]
fm=[v.index for v in me.vertices if sum(g.weight for g in v.groups if g.group in ids)>0.6]
dg=bpy.context.evaluated_depsgraph_get()
tree=BVHTree.FromPolygons([tuple(p) for p in U],[tuple(p.vertices) for p in low.data.polygons])
d=np.array([tree.find_nearest(Vector(V[i]))[3] for i in fm])
tot=np.array([tree.find_nearest(Vector(V[i]))[3] for i in range(0,len(V),7)])
area=sum(p.area for p in low.data.polygons)
print("RESULT mag %.1f target %d quads %d | finger->low mean %.2f p90 %.2f max %.2f mm | all-surface mean %.2f mm"%(M,TARGET,len(low.data.polygons),1000*d.mean(),1000*np.percentile(d,90),1000*d.max(),1000*tot.mean()))
# export the un-warped low for rendering
bpy.ops.object.select_all(action='DESELECT'); low.select_set(True); bpy.context.view_layer.objects.active=low
low.name=TAG; 
for o in bpy.data.objects:
    if o not in (low,): o.hide_render=True; o.hide_viewport=True
import pickle; pickle.dump((U,[tuple(p.vertices) for p in low.data.polygons],hands),open(f"poc_{TAG}.pkl","wb"))
bpy.ops.wm.save_as_mainfile(filepath=f"poc_{TAG}.blend")
