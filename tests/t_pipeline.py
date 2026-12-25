import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
from retopo_bake.core import pipeline, config
S = os.environ.get("RB_SCRATCH", os.path.join(os.environ.get("TEMP", "/tmp"), "rb_test_"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test-models", "morna-high.glb")))
src = [o for o in bpy.data.objects if o.type == "MESH"][0]
s = pipeline.Settings(name="morna", outdir=os.environ.get("OUTDIR", S + "out"), res=int(os.environ.get("RES", 1024)),
                      target_faces=int(os.environ.get("TARGET", 6000)),
                      passes=os.environ.get("PASSES", "BASE,NORMAL,AO,ROUGHNESS,METALLIC").split(","),
                      samples_ao=int(os.environ.get("AOS", 8)), samples_geo=int(os.environ.get("GEOS", 2)),
                      export_format=os.environ.get("FMT", "GLB"))
low, rep = pipeline.run_all_blocking(src, s)
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, float): return round(o, 4)
    return o
print("REPORT", json.dumps(clean({k: v for k, v in rep.items() if k not in ("maps",)}), indent=1, default=str))
bpy.ops.wm.save_as_mainfile(filepath=os.environ.get("OUTBLEND", S + "t_pipeline.blend"))
