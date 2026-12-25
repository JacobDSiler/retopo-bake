"""Game-Ready as background jobs. Each job runs in a windowless Blender of its own (worker.py); this module starts
them, watches them from an application timer, and brings each result into the user's scene when it is ready. The
user keeps working meanwhile, and any job can be stopped at any moment. Several parts of one character can be sent
at once: a few run side by side (as many as the computer can comfortably take) and the rest wait their turn. Only
names are remembered, never object references, so undo, deleting things or opening another file cannot break it."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import bpy

from .core import config
from . import report

JOBS = []            # every job that is running or waiting: dict(id, proc (None while waiting), dir, scene, source, ...)
DONE = []            # what became of the jobs of this round: dict(name, ok, text) - shown until the next round starts
JOB = None           # the job started last (kept for single-job callers and the tests)
MAX_PARALLEL = None  # None: decided from the processor count
_TICK = 0.4
_ROUND = dict(t=0.0, n=0)
_NEXT = [0]


def running():
    return bool(JOBS)


def limit():
    """How many workers run side by side: about a third of the processor's threads, never more than four."""
    if MAX_PARALLEL:
        return max(1, int(MAX_PARALLEL))
    return max(1, min(4, (os.cpu_count() or 2) // 3))


def can_add():
    """May another Game-Ready be queued right now? Yes while nothing runs, or while only Game-Ready jobs do."""
    return all(j.get("queue") for j in JOBS)


def has_source(name):
    return any(j["source"] == name for j in JOBS)


def _rb(job=None):
    job = job or JOB or (JOBS[0] if JOBS else None)
    sc = bpy.data.scenes.get(job["scene"]) if job else None
    return getattr(sc, "rb", None) if sc is not None else None


def _redraw():
    try:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "VIEW_3D":
                    a.tag_redraw()
    except Exception:
        pass


def _say(rb, text, progress=None, busy=None):
    if rb is None:
        return
    try:
        rb.status = text
        if progress is not None:
            rb.progress = progress
        if busy is not None:
            rb.busy = busy
    except Exception:
        pass


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _kill(proc):
    """Stop the worker and everything it started (the QuadWild programs run as its children)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=15)
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


TITLES = {"heal_detect": "Finding problem areas", "heal_preview": "Heal preview", "game_ready": "Game-Ready", "retopo": "Retopology", "uv": "UV unwrap", "bake": "Bake", "measure": "Measuring",
          "export": "Export"}


def _spawn(job):
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    job["log"] = open(os.path.join(job["dir"], "log.txt"), "w", encoding="utf-8", errors="replace")
    job["proc"] = subprocess.Popen([bpy.app.binary_path, "-b", "--python-exit-code", "1", "--python", worker, "--", job["dir"]],
                                   stdout=job["log"], stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    job["started"] = time.time()
    job["text"] = "Starting"


def _pump():
    """Start waiting jobs while there is room. A very heavy model counts for more than one place, so two
    multi-million-triangle scans are never healed side by side on a machine that has memory for one."""
    room = limit() - sum(j["weight"] for j in JOBS if j["proc"] is not None)
    for job in [j for j in JOBS if j["proc"] is None]:
        busy = any(j["proc"] is not None for j in JOBS)
        if busy and job["weight"] > room:
            break                                    # keep the order: nothing jumps the queue
        try:
            _spawn(job)
        except Exception as e:
            JOBS.remove(job)
            shutil.rmtree(job["dir"], ignore_errors=True)
            DONE.append(dict(name=job["label"], ok=False, text="Could not start: %s" % e))
            continue
        room -= job["weight"]


def start(scene, task, settings, src=None, low=None, queue=False, **extra):
    """Hand a task (game_ready, retopo, uv, bake, measure, export) to a background worker. The model is copied out
    as it is at this moment, so later edits do not change a job that is waiting its turn. ``queue``: this job may
    share the machine with other queued jobs (Game-Ready on several parts); without it, it must be the only one.
    Raises RuntimeError with a plain reason if it cannot start."""
    global JOB
    if JOBS and not (queue and can_add()):
        raise RuntimeError("A job is already running")
    if src is not None and has_source(src.name):
        raise RuntimeError("%s is already being worked on" % src.name)
    rb = scene.rb
    send = {o for o in (src, low) if o is not None}
    if not send:
        raise RuntimeError("nothing to work on")
    d = tempfile.mkdtemp(prefix="rb_job_")
    try:
        for ob in send:
            if ob.mode == "EDIT":                              # the worker must see the mesh as it is on screen
                ob.update_from_editmode()
            # textures that exist only in memory would not reach the worker: keep them inside the hand-over file
            for slot in ob.material_slots:
                mat = slot.material
                if mat is None or not mat.use_nodes:
                    continue
                for n in mat.node_tree.nodes:
                    im = getattr(n, "image", None)
                    if im is not None and im.packed_file is None and im.source in {"FILE", "GENERATED"} and \
                            (im.is_dirty or not im.filepath):
                        try:
                            im.pack()
                        except Exception:
                            pass
        bpy.data.libraries.write(os.path.join(d, "in.blend"), send, path_remap="ABSOLUTE", fake_user=True)
        sd = {k: v for k, v in vars(settings).items() if isinstance(v, (str, bool, int, float, list, tuple)) or v is None}
        with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as f:
            json.dump(dict(task=task, source=src.name if src is not None else "", low=low.name if low is not None else "",
                           settings=sd, **extra), f)
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError("Could not start the background worker: %s" % e)
    home = low if low is not None else src
    coll = home.users_collection[0].name if home.users_collection else ""
    try:
        tris = sum(len(p.vertices) - 2 for p in src.data.polygons) if src is not None and len(src.data.polygons) < 300000 \
            else (len(src.data.polygons) * 2 if src is not None else 0)
    except Exception:
        tris = 0
    if not JOBS:                                     # a new round: forget what the last one reported
        del DONE[:]
        _ROUND.update(t=time.time(), n=0)
    _ROUND["n"] += 1
    _NEXT[0] += 1
    job = dict(id="j%d" % _NEXT[0], proc=None, log=None, dir=d, scene=scene.name, task=task,
               source=src.name if src is not None else "", label=(src or low).name, collection=coll,
               started=time.time(), queued=time.time(), cancel=False, name=getattr(settings, "name", ""),
               queue=bool(queue), text="Waiting for its turn", progress=0.0, detail="",
               weight=limit() if tris > 1500000 else (2 if tris > 400000 else 1))
    JOBS.append(job)
    JOB = job
    _pump()
    if job not in JOBS:                              # it could not even be started
        why = DONE.pop()["text"] if DONE else "Could not start the background worker"
        JOB = JOBS[-1] if JOBS else None
        raise RuntimeError(why)
    if len(JOBS) == 1 and _ROUND["n"] == 1:
        _say(rb, "%s: starting in the background - carry on working" % TITLES.get(task, task), 0.01, True)
    else:
        _summary(rb)
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=_TICK, persistent=True)
    return job


def _summary(rb):
    """The one status line and bar for a round with several jobs (each job's own line is drawn by the panel)."""
    run = sum(1 for j in JOBS if j["proc"] is not None)
    wait = len(JOBS) - run
    total = max(_ROUND["n"], len(JOBS) + len(DONE), 1)
    bits = ["%d running" % run] + (["%d waiting" % wait] if wait else []) + (["%d done" % len(DONE)] if DONE else [])
    prog = (len(DONE) + sum(j["progress"] for j in JOBS)) / total
    _say(rb, "Game-Ready on %d models: %s - carry on working" % (total, ", ".join(bits)), max(0.01, min(prog, 0.99)), True)
    try:
        rb.status_detail = ""
    except Exception:
        pass


def cancel(job_id=None):
    """Ask one job (or, with no id, all of them) to stop. Takes effect at the next tick (well under a second)."""
    for j in JOBS:
        if job_id is None or j["id"] == job_id:
            j["cancel"] = True


def _close(job, keep_log=False):
    global JOB
    try:
        if job.get("log") is not None:
            job["log"].close()
    except Exception:
        pass
    if not keep_log:
        shutil.rmtree(job["dir"], ignore_errors=True)
    if job in JOBS:
        JOBS.remove(job)
    if JOB is job:
        JOB = JOBS[-1] if JOBS else None


def _tail(job, n=12):
    try:
        if job.get("log") is not None:
            job["log"].flush()
        with open(os.path.join(job["dir"], "log.txt"), encoding="utf-8", errors="replace") as f:
            return [l.rstrip() for l in f.readlines()[-n:]]
    except Exception:
        return []


_SUFFIX = __import__("re").compile(r"\.\d{3}$")


def _adopt(coll, before, names, newer_wins):
    """Datablocks that arrived under a '.001' name because the user's file already has one of that name:
    either the user's own stays (newer_wins False: the arrival is redirected to it and dropped) or the arrival
    replaces it and takes its name (newer_wins True: re-made materials and re-baked images)."""
    for blk in [b for b in coll if b not in before]:
        base = _SUFFIX.sub("", blk.name)
        mine = coll.get(base) if base != blk.name and base in names else None
        if mine is None or mine is blk or mine not in before:
            continue
        try:
            if newer_wins:
                mine.user_remap(blk)
                coll.remove(mine)
                blk.name = base
            else:
                blk.user_remap(mine)
                coll.remove(blk)
        except Exception:
            pass


def _bring_back(job, res):
    """Append the finished low-poly into the user's file. If it replaces an object that is already there (UV,
    bake, or a re-run under the same name) everything that pointed at the old one now points at the new one.
    Its armature and anything else it refers to are the user's own objects again, not copies."""
    sc = bpy.data.scenes.get(job["scene"]) or bpy.context.scene
    old = bpy.data.objects.get(res["low"])
    state = None
    if old is not None:
        state = dict(colls=list(old.users_collection), sel=False, active=False, hide=old.hide_viewport)
        try:
            state["sel"] = old.select_get()
            state["active"] = bpy.context.view_layer.objects.active is old
            if old.mode != "OBJECT" and state["active"]:
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        old.name = res["low"] + ".rb_old"
    before = {c: set(getattr(bpy.data, c)) for c in ("objects", "materials", "images")}
    want = [n for n in (res["low"], res.get("new_rig")) if n]
    with bpy.data.libraries.load(os.path.join(job["dir"], "out.blend"), link=False) as (lib, dst):
        dst.objects = [n for n in want if n in lib.objects]
    got = [o for o in dst.objects if o is not None]
    if not got:
        if old is not None:
            old.name = res["low"]
        raise RuntimeError("the result file was empty")
    low = got[0]
    colls = [c for c in (state["colls"] if state else []) if c is not None]
    if not colls:
        c = bpy.data.collections.get(job["collection"]) if job["collection"] else None
        colls = [c if c is not None and sc in c.users_scene else sc.collection]
    for o in got:
        for c in (colls if o is low else colls[:1]):
            if o.name not in c.objects:
                c.objects.link(o)
    # objects that rode along (the worker's copies of the armature, the source...) become the user's own again
    for o in [o for o in bpy.data.objects if o not in before["objects"] and o not in got]:
        base = _SUFFIX.sub("", o.name)
        mine = bpy.data.objects.get(base)
        if mine is not None and mine is not o and mine in before["objects"]:
            o.user_remap(mine)
        data = o.data
        try:
            bpy.data.objects.remove(o)
            if data is not None and data.users == 0:
                bpy.data.batch_remove([data])
        except Exception:
            pass
    _adopt(bpy.data.materials, before["materials"], set(res.get("materials", [])), True)
    _adopt(bpy.data.images, before["images"], set(res.get("images", [])), True)
    if old is not None:
        try:
            old.user_remap(low)
            low.hide_viewport = state["hide"]
            data = old.data
            bpy.data.objects.remove(old)
            if data is not None and data.users == 0:
                bpy.data.batch_remove([data])
            if bpy.context.scene is sc:
                low.select_set(state["sel"])
                if state["active"]:
                    bpy.context.view_layer.objects.active = low
        except Exception:
            pass
    src = bpy.data.objects.get(job["source"])
    if src is not None and not res.get("aux"):
        low[config.SOURCE_KEY] = src.name
    return sc, low, old is not None


def _finish(job, res):
    from . import ops
    sc = bpy.data.scenes.get(job["scene"]) or bpy.context.scene
    low, replaced = None, False
    if res.get("low"):
        sc, low, replaced = _bring_back(job, res)
    rb = getattr(sc, "rb", None)
    if rb is None:
        return "Finished"
    task = res.get("task", "game_ready")
    # one of several parts: the panel's result and reports belong to the model the panel is on, so a part that
    # finishes elsewhere arrives in the scene without taking the panel (or the selection) away from the user
    solo = _ROUND["n"] <= 1
    mine = solo or (rb.source is not None and rb.source.name == job["source"])
    if low is not None and not res.get("aux") and mine:
        rb.lowpoly = low
    if not mine:
        res = {k: v for k, v in res.items() if k not in ("retopo", "uv", "deviation", "bake_lines")}
    if task == "heal_detect":
        import numpy as np
        from .core import heal
        src = bpy.data.objects.get(job["source"])
        w = np.load(os.path.join(job["dir"], "weights.npy"))
        if src is None or len(src.data.vertices) != len(w):
            raise RuntimeError("the model changed while it was being checked - please run it again")
        heal.write_group(src, w)
    try:
        if res.get("retopo"):
            if task == "retopo":
                rb.rep_uv = rb.rep_bake = ""
            ops._store_retopo_report(rb, res["retopo"])
        if res.get("uv"):
            ops._store_uv_report(rb, res["uv"])
        if res.get("deviation"):
            rb.rep_dev = ops._fmt_dev(res["deviation"])
            rb.dev_world = res["deviation"]["fwd"]["max"]
    except Exception:
        pass
    if "bake_lines" in res:
        rb.rep_bake = "\n".join(res["bake_lines"])
    if res.get("export"):
        rb.last_export = res["export"]
    try:
        vl = bpy.context.view_layer
        # show a brand-new result, but never yank the user out of what they are doing
        if solo and low is not None and not replaced and bpy.context.scene is sc and bpy.context.mode == "OBJECT":
            for o in vl.objects:
                o.select_set(o is low)
            vl.objects.active = low
    except Exception:
        pass
    try:
        bpy.ops.ed.undo_push(message="Retopo & Bake: " + TITLES.get(task, task))
    except Exception:
        pass
    secs = time.time() - job["started"]
    msg = res.get("message", "Finished")
    if res.get("new_rig") and res.get("ok", True) and not job.get("had_rig"):
        msg += " with its rig" if bpy.data.objects.get(res["new_rig"]) is not None and bpy.data.objects[res["new_rig"]].get("rb_auto_rig") else ""
    if res.get("rig_note"):
        msg += " - " + res["rig_note"]
    if res.get("export_warnings"):
        msg += " - " + "; ".join(str(w) for w in res["export_warnings"])
    return "%s (%s)" % (msg, _took(secs))


def _took(secs):
    return ("%.0f s" % secs) if secs < 90 else ("%.1f min" % (secs / 60.0))


def _end(job, ok, text, keep_log=False):
    DONE.append(dict(name=job["label"], ok=bool(ok), text=text, stopped=text.startswith("Stopped")))
    _close(job, keep_log=keep_log)


def _poll_one(job):
    """Look at one job once. Leaves it in JOBS while it is still working or waiting."""
    proc = job["proc"]
    if job["cancel"]:
        _kill(proc)
        _end(job, False, "Stopped. Nothing was changed.")
        return
    if proc is None:
        return                                       # waiting for its turn
    code = proc.poll()
    if code is None:
        st = _read(os.path.join(job["dir"], "status.json"))
        if st:
            job["text"] = st.get("text", "Working")
            job["progress"] = max(0.01, min(st.get("progress", 0.0), 0.99))
            job["detail"] = st.get("detail", "")
        return
    title = TITLES.get(job["task"], job["task"])
    res = _read(os.path.join(job["dir"], "result.json"))
    if res is not None:
        try:
            msg = _finish(job, res)
            _end(job, res.get("ok", True), msg)
        except Exception as e:
            report.record(title, "Finished, but the result could not be brought in: %s" % e, log=_tail(job, 40))
            _end(job, False, "Finished, but the result could not be brought in: %s" % e, keep_log=True)
    else:
        err = _read(os.path.join(job["dir"], "error.json")) or {}
        msg = err.get("error") or "the background worker stopped unexpectedly (exit code %s)" % code
        for line in _tail(job):
            config.log("worker:", line)
        report.record(title + (" (%s)" % job["label"] if _ROUND["n"] > 1 else ""), "Could not finish: %s" % msg,
                      trace=err.get("trace") or "(the worker left no traceback; exit code %s)" % code, log=_tail(job, 40))
        config.log("worker log kept at", os.path.join(job["dir"], "log.txt"))
        _end(job, False, "Could not finish: %s" % msg, keep_log=True)


def _poll():
    if not JOBS:
        return None
    rb = _rb()
    for job in list(JOBS):
        try:
            _poll_one(job)
        except Exception as e:                                 # the watcher itself must never raise into Blender
            try:
                report.record(job.get("task", ""), "Could not finish: %s" % e)
                _kill(job.get("proc"))
            finally:
                _end(job, False, "Could not finish: %s" % e, keep_log=True)
    try:
        _pump()
    except Exception:
        pass
    try:
        if JOBS:
            if rb is not None and not rb.busy:                 # e.g. undo rolled the flag back
                rb.busy = True
            if _ROUND["n"] <= 1:                               # one job: its own words on the status line
                j = JOBS[0]
                if j["proc"] is not None and j["text"] != "Starting":
                    _say(rb, j["text"] + " - carry on working", j["progress"])
                    if rb is not None and hasattr(rb, "status_detail"):
                        rb.status_detail = j["detail"]
            else:
                _summary(rb)
            _redraw()
            return _TICK
        # the round is over
        if _ROUND["n"] <= 1 and DONE:
            d = DONE[0]
            _say(rb, d["text"], 1.0 if d["ok"] else 0.0, False)
        else:
            good = sum(1 for d in DONE if d["ok"])
            bad = [d for d in DONE if not d["ok"] and not d.get("stopped")]
            stopped = sum(1 for d in DONE if d.get("stopped"))
            if good == len(DONE):
                text = "Finished: %d models are game-ready (%s)" % (good, _took(time.time() - _ROUND["t"]))
            elif not good and not bad:
                text = "Stopped. Nothing was changed."
            else:
                text = "Finished %d of %d" % (good, len(DONE))
                if bad:
                    text = "Could not finish %d of %d (%s); %d are game-ready" % (
                        len(bad), len(DONE), ", ".join(d["name"] for d in bad)[:80], good)
                elif stopped:
                    text += " (%d stopped)" % stopped
            _say(rb, text, 1.0 if good else 0.0, False)
        if rb is not None and hasattr(rb, "status_detail"):
            rb.status_detail = ""
        _redraw()
    except Exception:
        pass
    return None


def shutdown():
    """Addon disabled or Blender closing: do not leave a worker running."""
    for job in list(JOBS):
        _kill(job["proc"])
        _close(job)
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
