import sys, os, time, math
sys.path.insert(0,'/mnt/user-data/outputs/retopo-bake')
import bpy, bmesh, numpy as np
from mathutils import Vector
from retopo_bake.core import deform
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.environ.get('MODEL','/mnt/user-data/uploads/retopo-bake/test-models/morna-high.glb'))
ob=[o for o in bpy.data.objects if o.type=='MESH'][0]; me=ob.data
bpy.context.view_layer.objects.active=ob
me.calc_loop_triangles()
V=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',V); V=V.reshape(-1,3)
M=np.array(ob.matrix_world); V=V@M[:3,:3].T+M[:3,3]
F=np.empty(len(me.polygons)*3,np.int64); me.polygons.foreach_get('vertices',F); F=F.reshape(-1,3)
print('MESH',len(V),'verts',len(F),'tris')
t=time.time()
R=deform.analyse(V,F,log=print)
print('TIME analyse',round(time.time()-t,2),'s')
sk=R['skeleton']
print('SKEL',[(n,np.round(h,3).tolist()) for n,h in zip(sk.names,sk.head)][:8])
pp=sorted(R['per_pose'],key=lambda x:-x[1])
print('POSES by p99 log-strain:'); [print('   %-18s p99 %.3f max %.3f'%p) for p in pp[:12]]
need=R['need']; print('BRIDGE faces',int(R['bridge'].sum()));print('NEED pctl 50/90/99',np.percentile(need,[50,90,99]).round(3),'aniso p50/p99',np.percentile(R['aniso'],[50,99]).round(2),'dir_conf p50',np.round(np.median(R['dir_conf']),2))
adj,_=deform.face_adjacency(F)
cz=V[F].mean(1)
def region(nm,m): 
    m=m&~R['bridge']; print('REGION %-16s faces %5d need mean %.2f p90 %.2f  loose mean %.2f p90 %.2f'%(nm,m.sum(),R['need'][m].mean(),np.percentile(R['need'][m],90),R['loose'][m].mean(),np.percentile(R['loose'][m],90)))
ax_=np.abs(cz[:,0]); az=cz[:,2]
region('shoulder',(ax_>0.08)&(ax_<0.16)&(az>0.72)&(az<0.82))
region('upper arm',(ax_>0.17)&(ax_<0.25)&(az>0.7)&(az<0.84))
region('elbow',(ax_>0.25)&(ax_<0.31)&(az>0.7)&(az<0.84))
region('forearm',(ax_>0.31)&(ax_<0.38)&(az>0.7)&(az<0.84))
region('wrist/hand',(ax_>0.38)&(az>0.7)&(az<0.84))
region('chest',(ax_<0.08)&(az>0.7)&(az<0.8))
region('waist',(ax_<0.1)&(az>0.58)&(az<0.68))
region('hip band',(az>0.45)&(az<0.58))
region('skirt mid',(az>0.25)&(az<0.45))
region('skirt hem',(az>0.17)&(az<0.25))
region('boots',(az<0.17))
region('neck/head',(az>0.84))
needs=deform.smooth_face_values(F,need,adj,iters=3)
# heat colours per loop
def heat(t):
    t=np.clip(t,0,1)[:,None]
    stops=np.array([[0.1,0.2,0.6],[0.0,0.7,0.8],[0.2,0.8,0.2],[0.95,0.85,0.1],[0.9,0.15,0.1]])
    x=t*(len(stops)-1); i=np.clip(np.floor(x).astype(int)[:,0],0,len(stops)-2); f=x-i[:,None]
    return stops[i]*(1-f)+stops[i+1]*f
me.polygons.foreach_get('vertices',np.empty(len(me.polygons)*3,np.int32))
# triangle mesh: face i == loops 3i..3i+2
col=np.ones((len(me.loops),4),np.float32)
fc=heat(needs); 
for k in range(3): col[k::3,:3]=fc
ca=me.color_attributes.new('deform','FLOAT_COLOR','CORNER'); ca.data.foreach_set('color',col.ravel())
me.color_attributes.active_color=ca
bpy.ops.wm.save_as_mainfile(filepath='deform_t.blend')
import bmesh
def curve_from_segments(name,segs,color,depth):
    m=bpy.data.meshes.new(name); bm=bmesh.new()
    for a,b in segs:
        v1=bm.verts.new(a); v2=bm.verts.new(b); bm.edges.new((v1,v2))
    bm.to_mesh(m); bm.free()
    o=bpy.data.objects.new(name,m); bpy.context.scene.collection.objects.link(o)
    bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active=o; o.select_set(True)
    bpy.ops.object.convert(target='CURVE'); o=bpy.context.object; o.data.bevel_depth=depth; o.color=color; return o
# skeleton
Rc=deform.to_canonical((0,-1,0))
segs=[(Vector(h@Rc),Vector(t@Rc)) for h,t in zip(sk.head,sk.tail)]
skel_o=curve_from_segments('skel',segs,(1,0,0,1),0.004)
# direction lines on high-need faces
cent=V[F].mean(1); d=R['dir']; sel=np.nonzero((needs>0.35)&(R['dir_strength']>0.35))[0]
sel=sel[::max(1,len(sel)//900)]
L=0.012
dsegs=[(Vector(cent[i]-d[i]*L),Vector(cent[i]+d[i]*L)) for i in sel]
dirs_o=curve_from_segments('dirs',dsegs,(0,0,0,1),0.0015)
print('DIRLINES',len(sel))
bpy.ops.object.select_all(action='DESELECT')
sc=bpy.context.scene
sc.render.engine='BLENDER_WORKBENCH'; sc.display.shading.light='FLAT'; sc.display.shading.color_type='VERTEX'
for o in sc.objects:
    if o.name in ('skel','dirs'): pass
sc.render.resolution_x=520; sc.render.resolution_y=900
sc.world=bpy.data.worlds.new('w'); sc.world.color=(1,1,1)
cam=bpy.data.objects.new('cam',bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera=cam
cam.data.type='ORTHO'; cam.data.ortho_scale=1.05*max(ob.dimensions)
ctr=Vector((0,0,0.49))
def views(prefix):
  for name,ang in (('front',0),('back',180)):
    a=math.radians(ang); cam.location=ctr+Vector((math.sin(a)*-3, math.cos(a)*-3, 0)); cam.rotation_euler=(math.radians(90),0,a)
    sc.render.filepath=prefix+name+'.png'; bpy.ops.render.render(write_still=True)
views('dfm_')
skel_o.hide_render=False; dirs_o.hide_render=False; ob.color=(0.75,0.75,0.75,1); sc.display.shading.color_type='OBJECT'
views('dfd_')
print('DONE')
skel_o.hide_render=True; dirs_o.hide_render=True
print('PASS1 done')

