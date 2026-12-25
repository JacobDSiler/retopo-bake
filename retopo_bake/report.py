"""An error report a tester can paste into a message: what went wrong, on what, with which versions.

Kept in memory only, never sent anywhere by the addon. Folder names that would give away the user's name are
shortened to ~ before anything reaches the clipboard, and no file is attached."""
import os
import platform
import re
import time
import traceback

LAST = None            # dict(when, task, message, trace, log) of the most recent failure this session
_RING = []             # the last lines the addon logged in this Blender
_RING_MAX = 60


def note(line):
    _RING.append(str(line))
    del _RING[:-_RING_MAX]


def record(task, message, trace="", log=None):
    """Remember a failure. ``trace`` defaults to the exception being handled, if there is one."""
    global LAST
    if not trace:
        t = traceback.format_exc()
        trace = "" if t.strip() in ("NoneType: None", "None") else t
    LAST = dict(when=time.strftime("%Y-%m-%d %H:%M"), task=str(task or ""), message=str(message or ""),
                trace=trace or "", log=list(log) if log else list(_RING[-40:]))


def clear():
    global LAST
    LAST = None


def scrub(text):
    """Shorten the user's home folder (and their user name inside any path) to ~."""
    text = str(text)
    home = os.path.expanduser("~")
    for h in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
        if h and len(h) > 3:
            text = re.sub(re.escape(h), "~", text, flags=re.I)
    return re.sub(r"(?i)([A-Z]:[\\/]+Users[\\/]+|/home/|/Users/)[^\\/\s\"']+", r"\1~", text)


def build(ctx=None):
    """The whole report as text."""
    import bpy
    from . import bl_info, beta
    L = ["Retopo & Bake report", "-" * 20]
    ver = ".".join(str(v) for v in bl_info.get("version", ()))
    L.append("Addon: %s%s" % (ver, " (beta)" if beta.BETA else ""))
    L.append("Blender: %s (%s)" % (bpy.app.version_string, getattr(bpy.app, "build_hash", b"").decode("ascii", "replace")
                                   if isinstance(getattr(bpy.app, "build_hash", ""), bytes) else getattr(bpy.app, "build_hash", "")))
    L.append("System: %s, %s, %s cores" % (platform.platform(), platform.machine(), os.cpu_count()))
    try:
        import gpu
        L.append("Graphics: %s" % gpu.platform.renderer_get())
    except Exception:
        pass
    try:
        rb = (ctx or bpy.context).scene.rb
        src = rb.source
        if src is not None and src.type == "MESH":
            me = src.data
            L.append("Model: %d faces, %d vertices, %d materials, %s" % (
                len(me.polygons), len(me.vertices), len(me.materials), "rigged" if src.find_armature() else "no rig"))
        L.append("Detected: %s | Detail: %s | Background: %s" % (
            getattr(rb, "detected_kind", "") or getattr(rb, "asset_kind", ""), getattr(rb, "detail_level", ""),
            getattr(rb, "run_background", "")))
        if rb.status:
            L.append("Panel says: %s" % rb.status)
    except Exception:
        pass
    if LAST:
        L += ["", "What went wrong (%s, during: %s)" % (LAST["when"], LAST["task"] or "-"), LAST["message"]]
        if LAST["trace"]:
            L += ["", LAST["trace"].rstrip()]
        if LAST["log"]:
            L += ["", "Last lines of the log:"] + [str(x) for x in LAST["log"][-40:]]
    else:
        L += ["", "No error has been recorded in this session."]
        if _RING:
            L += ["", "Last lines of the log:"] + _RING[-25:]
    return scrub("\n".join(L))
