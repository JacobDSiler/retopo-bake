import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, numpy as np
from retopo_bake.core import quadwild, qwengine, symmetry, detail
d = tempfile.mkdtemp(); os.symlink(os.environ["QW_LINUX"], os.path.join(d, "linux")); quadwild.VENDOR = d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1])
src = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("tripo") and not o.name.endswith("low")][0]
base, info = symmetry.symmetrize(src, 0, "AUTO")
ok, inf = qwengine.quadrangulate_half(base, 13000)
print("T_HALF ok", ok, inf)
if ok:
    print("T_HALF faces", len(base.data.polygons), "verts", len(base.data.vertices))
if ok:
    import bmesh
    bm = bmesh.new(); bm.from_mesh(base.data)
    c = np.array([0.0002, -0.014, 0.5])
    print("T_HALF near-crotch faces:")
    for f in bm.faces:
        ctr = np.array(f.calc_center_median())
        if np.linalg.norm(ctr - c) < 0.012:
            print("  face area %.2e verts" % f.calc_area(), [tuple(round(x, 4) for x in v.co) for v in f.verts])
    print("T_HALF bad edges", sum(1 for e in bm.edges if len(e.link_faces) != 2), "tiny faces", sum(1 for f in bm.faces if f.calc_area() < 1e-8))
