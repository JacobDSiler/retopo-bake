bl_info = {
    "name": "Retopo & Bake",
    "author": "Siler Technology",
    "version": (0, 1, 0),
    "blender": (4, 0, 0),
    "location": "3D Viewport > Sidebar (N) > Retopo & Bake",
    "description": "High-poly to game-ready: clean, retopo, UV, bake all maps, build material, export",
    "category": "Object",
    "doc_url": "",
    "tracker_url": "",
    "warning": "Free public beta",
}

import importlib

if "bpy" in locals() and "props" in locals():      # script reload
    importlib.reload(core_config) if "core_config" in locals() else None
    for _m in (props, jobs, ops, panels):
        importlib.reload(_m)

import bpy

from . import props, jobs, ops, panels, stale, beta, report
from .core import config as core_config

_classes = ()
_seen = None
_tick = 0


def _watch():
    """Twice a second, quietly: a target (or result) that has been deleted is cleared, and when no target is set a
    model that has just been imported becomes the target, which runs the detection and loads the recommended
    settings. A target the user has chosen is never replaced, and nothing is touched while a job runs."""
    global _seen, _tick
    try:
        _tick += 1
        if _tick % 10 == 0 and stale.check():                  # every five seconds: were the addon's files replaced?
            for win in bpy.context.window_manager.windows:
                for area in win.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
    except Exception:
        pass
    try:
        ctx = bpy.context
        sc = ctx.scene
        rb = sc.rb
        first = _seen is None or _seen[0] != sc.name
        names = {o.name for o in sc.objects if o.type == "MESH"}
        fresh = set() if first else names - _seen[1]
        _seen = (sc.name, names)
        if rb.busy and not jobs.running():
            if ops.INLINE[0] > 0:
                return 0.5
            rb.busy = False                                    # a stale flag (file saved mid-job, or undo): free the panel
            if rb.status.endswith("carry on working"):
                rb.status = ""
        if rb.source is not None and sc.objects.get(rb.source.name) is not rb.source:
            rb.source = None                                   # deleted: no target, the panel goes back to "pick a model"
        if rb.lowpoly is not None and sc.objects.get(rb.lowpoly.name) is not rb.lowpoly:
            rb.lowpoly = None
        if rb.source is None and (rb.detected_kind or rb.profile_summary):
            props.refresh_profile(rb)                          # the pointer emptied itself: clear the recommendation too
        if rb.source is not None or not rb.follow_active:
            return 0.5

        def usable(o):
            return (o is not None and o.type == "MESH" and not o.get(core_config.SOURCE_KEY) and o is not rb.lowpoly
                    and not o.name.startswith(core_config.TMP_PREFIX) and not o.name.endswith(core_config.LOW_SUFFIX)
                    and len(o.data.polygons) >= 4)
        pick = None
        if fresh:                                              # just imported: the main (largest) mesh of the import
            cands = [o for o in (sc.objects.get(n) for n in fresh) if usable(o)]
            sel = [o for o in cands if o.select_get()] or cands
            pick = max(sel, key=lambda o: len(o.data.polygons), default=None)
        elif first:                                            # a file just opened with a model already selected
            ob = ctx.view_layer.objects.active
            pick = ob if usable(ob) and ob.select_get() else None
        if pick is not None:
            rb.source = pick
    except Exception:
        pass
    return 0.5


def register():
    core_config.configure(source_key="rb_source", log_prefix="[retopo_bake]")
    core_config.SINK = report.note
    props.register()
    ops.register()
    panels.register()
    stale.mark_loaded()
    if not bpy.app.timers.is_registered(_watch):
        bpy.app.timers.register(_watch, first_interval=0.5, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
    jobs.shutdown()
    panels.unregister()
    ops.unregister()
    props.unregister()
