"""Real-window test of the MODAL (async) paths. Run:  xvfb-run -a blender --python tests/t_gui.py
Drives rb.game_ready (or rb.bake) with INVOKE_DEFAULT and waits for the modal timer to finish."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import retopo_bake
S = os.environ.get("RB_SCRATCH", os.path.join(os.environ.get("TEMP", "/tmp"), "rb_test_"))
MODE = os.environ.get("MODE", "game_ready")
OUT = os.environ.get("OUTDIR", S + "out_gui")
retopo_bake.register()
state = {"t0": None, "started": False, "last": ""}

def setup():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    bpy.ops.import_scene.gltf(filepath=os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test-models", "morna-high.glb")))
    src = [o for o in bpy.data.objects if o.type == "MESH"][0]
    rb = bpy.context.scene.rb
    rb.source = src; rb.asset_name = "morna"; rb.res = "1024"; rb.target_faces = 4000
    rb.samples_ao = 8; rb.samples_geo = 2; rb.outdir = OUT; rb.uv_pack_res = "256"
    bpy.context.view_layer.objects.active = src
    return rb

def tick():
    wm = bpy.context.window_manager
    win = wm.windows[0]
    rb = bpy.context.scene.rb
    if not state["started"]:
        state["started"] = True
        rb = setup()
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=win, area=area, region=region):
            if MODE == "bake":
                bpy.ops.rb.retopo(); bpy.ops.rb.uv()
                r = bpy.ops.rb.bake("INVOKE_DEFAULT")
            else:
                r = bpy.ops.rb.game_ready("INVOKE_DEFAULT")
        print("GUI invoked ->", r, flush=True)
        state["t0"] = time.time()
        return 0.5
    if rb.status != state["last"]:
        state["last"] = rb.status
        print("GUI status:", rb.status, "progress %.2f" % rb.progress, flush=True)
    if rb.busy and time.time() - state["t0"] < 1500:
        return 0.5
    print("GUI DONE busy=%s status=%s" % (rb.busy, rb.status))
    print("GUI rep_retopo:", rb.rep_retopo.replace("\n", " | "))
    print("GUI rep_dev:", rb.rep_dev)
    print("GUI rep_uv:", rb.rep_uv)
    print("GUI rep_bake:", rb.rep_bake.replace("\n", " | "))
    print("GUI last_export:", rb.last_export, os.path.exists(rb.last_export) if rb.last_export else None)
    print("GUI objects:", [(o.name[-12:], o.hide_render) for o in bpy.data.objects])
    bpy.ops.wm.quit_blender()
    return None

bpy.app.timers.register(tick, first_interval=3.0)
