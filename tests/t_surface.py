"""Surface stage on a synthetic double-walled ruffled skirt (a closed blob with a made-up inside).
blender -b --python tests/t_surface.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, bmesh, numpy as np
from retopo_bake.core import surface, retopo, detail, pipeline

bpy.ops.wm.read_factory_settings(use_empty=True)

def skirt(n=120, m=50, thick=0.006):
    bm = bmesh.new()
    def pt(i, j, off):
        th = 2 * np.pi * i / n
        z = 1.0 - j / (m - 1)                    # waist at z=1, hem at z=0
        r = 0.18 + 0.42 * (1 - z) ** 1.3 + 0.03 * (1 - z) * np.sin(9 * th) + off
        return (r * np.cos(th), r * np.sin(th), z)
    outer = [[bm.verts.new(pt(i, j, 0.0)) for j in range(m)] for i in range(n)]
    inner = [[bm.verts.new(pt(i, j, -thick)) for j in range(m)] for i in range(n)]
    for i in range(n):
        k = (i + 1) % n
        for j in range(m - 1):
            bm.faces.new([outer[i][j], outer[k][j], outer[k][j + 1], outer[i][j + 1]])
            bm.faces.new([inner[i][j], inner[i][j + 1], inner[k][j + 1], inner[k][j]])
        for jj in (0, m - 1):                      # rims join the two skins
            if jj == 0:
                bm.faces.new([outer[i][0], inner[i][0], inner[k][0], outer[k][0]])
            else:
                bm.faces.new([outer[i][jj], outer[k][jj], inner[k][jj], inner[i][jj]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("skirt"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("skirt", me); bpy.context.scene.collection.objects.link(ob)
    return ob

src = skirt()
nf = len(src.data.polygons)
ob, rep = surface.build(src, outer=True)
print("T_SURF outer:", {k: rep[k] for k in ("faces_in", "inner", "faces_out", "pieces", "open_edges", "outward_sure")})
assert 0.4 * nf < rep["faces_out"] < 0.6 * nf, rep          # roughly one skin left
assert rep["pieces"] == 1 and rep["open_edges"] > 0
# skin kept is the outer one: mean radius larger than the inner skin
P = np.array([tuple(v.co) for v in ob.data.vertices]); r = np.hypot(P[:, 0], P[:, 1])
Ps = np.array([tuple(v.co) for v in src.data.vertices]); rs = np.hypot(Ps[:, 0], Ps[:, 1])
print("T_SURF kept radius mean %.4f vs source %.4f" % (r.mean(), rs.mean()))
assert r.mean() > rs.mean()
# outward orientation: normals point away from the axis
out = tot = 0
for p in ob.data.polygons:
    c = p.center; d = (p.normal[0] * c[0] + p.normal[1] * c[1]) / max(np.hypot(c[0], c[1]), 1e-9)
    if abs(d) > 0.3:
        tot += 1; out += d > 0
print("T_SURF outward faces fraction %.3f" % (out / tot))
assert out > 0.97 * tot

# paint-remove a band at the top, no outer filter
w = np.array([1.0 if v.co.z > 0.9 else 0.0 for v in src.data.vertices])
surface.write_group(src, surface.REMOVE, w)
ob2, rep2 = surface.build(src, outer=False)
print("T_SURF paint:", rep2)
assert rep2["painted"] > 0 and rep2["faces_out"] < nf
# keep-painting protects: protect the same band, nothing is removed
surface.write_group(src, surface.KEEP, w)
ob3, rep3 = surface.build(src, outer=False)
assert rep3["painted"] == 0
src.vertex_groups.remove(src.vertex_groups[surface.KEEP]); src.vertex_groups.remove(src.vertex_groups[surface.REMOVE])

# retopo the sheet (open) then thicken
low, lrep = retopo.make_lowpoly(ob, target_faces=1500, open_ok=True, fill_holes=False, name="skirt_low", allow_fallback=True)
print("T_SURF retopo:", lrep["method"], lrep["quads"], lrep["notes"], "open edges", detail.open_edges(low))
assert lrep["method"] == "quadriflow" and detail.open_edges(low) > 0
surface.snap_to_sheet(low, ob)
agree = surface.orient_like(low, ob)
print("T_SURF orient agreement", round(agree, 3))
n0 = len(low.data.polygons)
from mathutils.bvhtree import BVHTree
V0, F0 = detail.world_arrays(ob)
tr0 = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V0], [tuple(int(i) for i in f) for f in F0])
d0 = np.array([tr0.find_nearest(v.co)[3] for v in low.data.vertices])
print("T_SURF before thicken: max dist to sheet %.3f mm, verts %d" % (d0.max() * 1000, len(low.data.vertices)))
open_e = surface.thicken(low, 4.0, "IN")
assert open_e == 0 and len(low.data.polygons) > 2 * n0 - 1
# thickness: nearest distance from low verts to the outer sheet ranges 0..4mm
from mathutils.bvhtree import BVHTree
V, F = detail.world_arrays(ob)
tr = BVHTree.FromPolygons([tuple(float(c) for c in v) for v in V], [tuple(int(i) for i in f) for f in F])
d = np.array([tr.find_nearest(v.co)[3] for v in low.data.vertices])
bad = np.argsort(-d)[:5]
print("T_SURF worst", [(int(i), round(float(d[i]) * 1000, 1), tuple(round(c, 3) for c in low.data.vertices[int(i)].co)) for i in bad], "nverts", len(low.data.vertices))
print("T_SURF thickness: dist to outer sheet max %.2f mm, mean %.2f mm" % (d.max() * 1000, d.mean() * 1000))
assert 3.0 < d.max() * 1000 < 5.5
print("T_SURF OK")
