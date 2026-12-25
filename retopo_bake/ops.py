import re
import time

import bpy
from bpy.props import BoolProperty

from .core import config, pipeline, retopo, deviation, uv_unwrap, bake as bake_mod, material, export as export_mod, rig, naming
from .props import settings_to_pipeline


# ------------------------------------------------------------------------------------------- helpers

def _redraw():
    wm = bpy.context.window_manager
    for w in wm.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


def _safe_name(s):
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")
    return s[:48] or "asset"


def _resolve(ctx, need_low=False, need_src=True, need_uv=False):
    """(src, low) from the panel pickers, falling back to the active object / the low's link."""
    rb = ctx.scene.rb
    low = rb.lowpoly
    src = rb.source
    act = ctx.active_object
    if act and act.type == "MESH":
        if act.get(config.SOURCE_KEY) and not low:
            low = act
        elif not src and act != low:
            src = act
    if low and not src:
        n = low.get(config.SOURCE_KEY)
        src = bpy.data.objects.get(n) if n else None
    if need_src and not src:
        raise RuntimeError("Pick a High-Poly source object")
    if need_low and not low:
        raise RuntimeError("No low-poly yet: run Retopo, or pick your own Low-Poly")
    if low and src and low == src:
        raise RuntimeError("Source and Low-Poly are the same object")
    if need_uv and low and not low.data.uv_layers.active:
        raise RuntimeError("Low-poly has no UVs: run Auto UV first")
    return src, low


def _asset_name(rb, src, low=None):
    """Name of an existing result: the low-poly remembers the name it was made under."""
    if low is not None and low.get("rb_asset"):
        return low["rb_asset"]
    return _safe_name(rb.asset_name or (src.name if src else "asset"))


def _new_run_name(rb, src):
    """Name for a NEW result. With Keep Previous Results every run is versioned so it cannot overwrite
    the object, material or map files of an earlier run."""
    base = _safe_name(rb.asset_name or (src.name if src else "asset"))
    if not rb.keep_previous:
        return base
    outdir = bpy.path.abspath(rb.outdir) if rb.outdir else bake_mod.default_outdir()
    return naming.unique_asset(base, outdir)


def _part_name(rb, ob):
    """Result name for one part of a multi-part run: its own object name (versioned like any other run)."""
    base = _safe_name(ob.name)
    if not rb.keep_previous:
        return base
    outdir = bpy.path.abspath(rb.outdir) if rb.outdir else bake_mod.default_outdir()
    return naming.unique_asset(base, outdir)


def game_ready_targets(ctx):
    """The models one press of Game-Ready would work on when several are selected: every selected mesh that is a
    model in its own right (not a result, not a helper). Fewer than two means the ordinary single-model path."""
    try:
        if ctx.mode != "OBJECT":
            return []
        rb = ctx.scene.rb
        out = []
        for o in ctx.selected_objects:
            if (o.type == "MESH" and not o.get(config.SOURCE_KEY) and not o.name.startswith(config.TMP_PREFIX)
                    and not o.name.endswith(config.LOW_SUFFIX) and len(o.data.polygons) >= 4 and o is not rb.lowpoly):
                out.append(o)
        return out if len(out) > 1 else []
    except Exception:
        return []


def _fmt_dev(d):
    return "max %.2f%% / p95 %.2f%% of size (low->high %.2f%%, high->low %.2f%%)" % (
        d["worst_pct"], d["p95_pct"], d["fwd"]["max_pct"], d["rev"]["max_pct"])


def _store_retopo_report(rb, rep):
    c = rep.get("clean", {})
    rb.rep_retopo = "%s: %d quads (%d tris)\nclean: welded %d verts, filled %d hole faces%s" % (
        rep["method"], rep["quads"], rep["tris"], c.get("welded_verts", 0), c.get("holes_filled_faces", 0),
        ("\n" + "; ".join(rep["notes"])) if rep.get("notes") else "")
    d = rep.get("deviation")
    if d:
        rb.rep_dev = _fmt_dev(d)
        rb.dev_world = d["fwd"]["max"]


def _store_uv_report(rb, r):
    rb.rep_uv = "utilisation %.0f%% (%s), %d islands, density spread %.2f" % (
        r["utilisation"] * 100, r.get("engine", "?"), r.get("regions", 0), r.get("density_cv", 0))


def _store_bake_report(rb, job, extra=""):
    lines = []
    for p in job.steps + [k for k in job.results if k not in job.steps]:
        r = job.results.get(p)
        if r:
            lines.append("%s %s%s" % ("OK " if r.get("ok") else "FAIL", p,
                                      (" - " + r.get("msg", "")) if r.get("msg") else ""))
    if job.errors:
        lines.append("errors: " + "; ".join(job.errors))
    if extra:
        lines.append(extra)
    rb.rep_bake = "\n".join(lines)


def _finish_bake(ctx, rb, low, job, s):
    """Material + optional export once a bake job is done. Returns (ok, message)."""
    ok = [k for k, r in job.results.items() if r.get("ok")]
    if not ok:
        _store_bake_report(rb, job)
        return False, "Bake produced no maps: " + ("; ".join(job.errors) or "unknown error")
    extra = ""
    try:
        src = bpy.data.objects.get(low.get(config.SOURCE_KEY) or "")
        if src and (s.transfer_rig or getattr(s, "auto_rig", "NONE") != "NONE"):
            r = pipeline.step_rig(src, low, s)
            if r and r.get("error"):
                extra += "no rig added (%s); " % r["error"]
            elif r and r.get("auto"):
                extra += "rig: %d bones, skinned by %s; " % (r["bones"], r["method"])
            elif r:
                extra += "rig: %d bone groups from %s; " % (r["groups"], r["armature"])
        pipeline.step_material(low, job, job.since, s)
        if rb.auto_export:
            path = pipeline.step_export(low, s, job.cfg)
            rb.last_export = path
            extra += "exported " + path
    except Exception as e:
        import traceback
        traceback.print_exc()
        _store_bake_report(rb, job)
        return False, "Material/export failed: %s" % e
    _store_bake_report(rb, job, extra)
    return True, "Bake finished" + (" with errors" if job.errors else "")


def _alive(ob):
    """Is this still a real object? (Undo, delete or opening a file leaves dead references behind.)"""
    try:
        return ob is not None and bpy.data.objects.get(ob.name) == ob
    except ReferenceError:
        return False


INLINE = [0]         # number of in-window (blocking) jobs running; lets the watcher tell a live job from a stale flag


def _background(op, ctx, task, s, src=None, low=None, **extra):
    """Start ``task`` in the background worker. True if it is running there; False means do it in this window
    (script / background mode, the user turned the worker off, or it could not start)."""
    rb = ctx.scene.rb
    if bpy.app.background or not rb.run_background:
        return False
    from . import jobs
    try:
        jobs.start(ctx.scene, task, s, src=src, low=low, **extra)
        return True
    except Exception as e:
        config.log("background worker unavailable (%s); working in this window instead" % e)
        op.report({"WARNING"}, "Background worker unavailable, working in this window: %s" % e)
        return False


def _busy(op, ctx):
    if ctx.scene.rb.busy:
        op.report({"WARNING"}, "A job is already running")
        return True
    return False


class _ModalMixin:
    _timer = None

    def _timer_start(self, ctx):
        wm = ctx.window_manager
        self._timer = wm.event_timer_add(0.15, window=ctx.window)
        wm.modal_handler_add(self)

    def _timer_stop(self, ctx):
        if self._timer is not None:
            ctx.window_manager.event_timer_remove(self._timer)
            self._timer = None


# -------------------------------------------------------------------------------------------- simple ops

class RB_OT_use_active(bpy.types.Operator):
    bl_idname = "rb.use_active"
    bl_label = "Use Active as High-Poly"
    bl_description = "Set the active mesh object as the high-poly source"

    @classmethod
    def poll(cls, ctx):
        return ctx.active_object is not None and ctx.active_object.type == "MESH"

    def execute(self, ctx):
        rb = ctx.scene.rb
        rb.source = ctx.active_object
        n = len(rb.source.data.polygons)
        self.report({"INFO"}, "High-poly: %s (%d faces)" % (rb.source.name, n))
        return {"FINISHED"}


class RB_OT_retopo(bpy.types.Operator):
    bl_idname = "rb.retopo"
    bl_label = "Create Low-Poly"
    bl_description = "Clean the high-poly, retopologise it to the target quad count and report the deviation"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src, _ = _resolve(ctx)
            s = settings_to_pipeline(rb, _new_run_name(rb, src))
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if _background(self, ctx, "retopo", s, src=src):
            rb.source = src
            return {"FINISHED"}
        return self.execute(ctx)

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, _ = _resolve(ctx)
            s = settings_to_pipeline(rb, _new_run_name(rb, src))
            low, rep = pipeline.step_retopo(src, s)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        rb.source, rb.lowpoly = src, low
        rb.rep_uv = ""
        _store_retopo_report(rb, rep)
        for o in ctx.view_layer.objects:
            o.select_set(o == low)
        ctx.view_layer.objects.active = low
        self.report({"INFO"}, "Low-poly: %d quads via %s" % (rep["quads"], rep["method"]))
        return {"FINISHED"}


class RB_OT_uv(bpy.types.Operator):
    bl_idname = "rb.uv"
    bl_label = "Auto UV"
    bl_description = "Seams, unwrap, equal texel density and tight pack on the low-poly"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src, low = _resolve(ctx, need_low=True, need_src=False)
            s = settings_to_pipeline(rb, _asset_name(rb, src or low, low))
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if _background(self, ctx, "uv", s, low=low):
            return {"FINISHED"}
        return self.execute(ctx)

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True, need_src=False)
            s = settings_to_pipeline(rb, _asset_name(rb, src or low, low))
            rep = pipeline.step_uv(low, s)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        rb.lowpoly = low
        _store_uv_report(rb, rep)
        self.report({"INFO"}, "UV utilisation %.0f%%" % (rep["utilisation"] * 100))
        return {"FINISHED"}


class RB_OT_measure(bpy.types.Operator):
    bl_idname = "rb.measure"
    bl_label = "Measure Deviation"
    bl_description = "Two-way surface distance between low-poly and high-poly"

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src, low = _resolve(ctx, need_low=True)
            s = settings_to_pipeline(rb, _asset_name(rb, src, low))
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if _background(self, ctx, "measure", s, src=src, low=low):
            return {"FINISHED"}
        return self.execute(ctx)

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True)
            d = deviation.measure(low, src)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        rb.rep_dev = _fmt_dev(d)
        rb.dev_world = d["fwd"]["max"]
        return {"FINISHED"}


class RB_OT_material(bpy.types.Operator):
    bl_idname = "rb.material"
    bl_label = "Build Material"
    bl_description = "Build the final material from the baked maps in the output folder"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True, need_src=False)
            s = settings_to_pipeline(rb, _asset_name(rb, src or low, low))
            outdir = s.outdir or bake_mod.default_outdir()
            material.build_material(low, outdir, s.name, since=0.0, jpeg_base=s.jpeg_base,
                                    jpeg_quality=s.jpeg_quality)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        return {"FINISHED"}


class RB_OT_export(bpy.types.Operator):
    bl_idname = "rb.export"
    bl_label = "Export"
    bl_description = "Export the low-poly with its material"

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src, low = _resolve(ctx, need_low=True, need_src=False)
            s = settings_to_pipeline(rb, _asset_name(rb, src or low, low))
            if not s.outdir:
                s.outdir = bake_mod.default_outdir()
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if _background(self, ctx, "export", s, low=low):
            return {"FINISHED"}
        return self.execute(ctx)

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True, need_src=False)
            s = settings_to_pipeline(rb, _asset_name(rb, src or low, low))
            cfg = bake_mod.BakeConfig(name=s.name, outdir=s.outdir or bake_mod.default_outdir())
            rb.last_export = pipeline.step_export(low, s, cfg)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        w = getattr(pipeline.step_export, "warnings", [])
        self.report({"WARNING" if w else "INFO"}, "Exported " + rb.last_export + (" - " + "; ".join(w) if w else ""))
        return {"FINISHED"}


# --------------------------------------------------------------------------------------------- bake

class RB_OT_bake(_ModalMixin, bpy.types.Operator):
    bl_idname = "rb.bake"
    bl_label = "Bake Maps"
    bl_description = ("Bake the selected maps from the high-poly onto the low-poly using its current UVs "
                      "(topology and UVs are left untouched, so this doubles as 'Re-bake' after sculpting)")

    def _setup(self, ctx, light=False):
        rb = ctx.scene.rb
        src, low = _resolve(ctx, need_low=True, need_uv=True)
        self.rb, self.src, self.low = rb, src, low
        low[config.SOURCE_KEY] = src.name
        rb.lowpoly = low
        rb.source = src
        self.s = settings_to_pipeline(rb, _asset_name(rb, src, low))
        if light:                                  # the background worker measures and bakes
            return
        if not rb.dev_world:
            try:
                d = deviation.measure(low, src)
                rb.dev_world = d["fwd"]["max"]
                rb.rep_dev = _fmt_dev(d)
            except Exception:
                pass
        self.job = pipeline.make_bake_job(low, [src], self.s, rb.dev_world)

    def execute(self, ctx):            # background / scripted: blocking
        try:
            self._setup(ctx)
            self.job.run_blocking()
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        ok, msg = _finish_bake(ctx, self.rb, self.low, self.job, self.s)
        self.report({"INFO" if ok else "ERROR"}, msg)
        return {"FINISHED" if ok else "CANCELLED"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if rb.busy:
            self.report({"WARNING"}, "A job is already running")
            return {"CANCELLED"}
        if bpy.app.background:
            return self.execute(ctx)
        try:
            self._setup(ctx, light=True)
            if _background(self, ctx, "bake", self.s, src=self.src, low=self.low, dev_world=rb.dev_world,
                           auto_export=rb.auto_export):
                return {"FINISHED"}
            self._setup(ctx)
            self.job.begin(async_mode=True)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        rb.busy = True
        rb.progress = 0.0
        rb.status = "Baking..."
        self._total = max(len(self.job.steps), 1)
        self._timer_start(ctx)
        return {"RUNNING_MODAL"}

    def modal(self, ctx, event):
        rb = self.rb
        if event.type == "ESC" and event.value == "PRESS":
            self.job.cancel()
            rb.status = "Cancelling after the current pass..."
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            if not (_alive(self.low) and _alive(self.src)):
                raise RuntimeError("the model was removed or changed (undo?) while baking")
            st = self.job.poll()
        except Exception as e:
            try:
                self.job.finish()
            except Exception:
                pass
            return self._end(ctx, False, "Bake stopped: %s" % e)
        done = len(self.job.results)
        cur = self.job.step["pass"] if self.job.step else ""
        rb.progress = min(done / self._total, 0.99)
        rb.status = "Baking %s (%d/%d)" % (cur, min(done + 1, self._total), self._total) if cur else rb.status
        _redraw()
        if st in ("DONE", "FAILED"):
            ok, msg = _finish_bake(ctx, rb, self.low, self.job, self.s)
            return self._end(ctx, ok, msg)
        return {"RUNNING_MODAL"}

    def _end(self, ctx, ok, msg):
        self._timer_stop(ctx)
        rb = self.rb
        rb.busy = False
        rb.progress = 1.0 if ok else 0.0
        rb.status = msg
        self.report({"INFO" if ok else "ERROR"}, msg)
        _redraw()
        return {"FINISHED"}

    def cancel(self, ctx):
        try:
            self.job.finish()
        finally:
            self._timer_stop(ctx)
            ctx.scene.rb.busy = False


# ---------------------------------------------------------------------------------- one button

class RB_OT_game_ready(_ModalMixin, bpy.types.Operator):
    bl_idname = "rb.game_ready"
    bl_label = "Make Game-Ready"
    bl_description = "Clean, retopo, UV, bake, build the material and export - in one go"

    def _setup(self, ctx):
        rb = ctx.scene.rb
        src, _ = _resolve(ctx)
        self.rb, self.src = rb, src
        self.s = settings_to_pipeline(rb, _new_run_name(rb, src))
        self.low = None
        self.job = None
        self.stages = ["retopo", "uv", "bake", "done"]
        self.started = False

    def execute(self, ctx):
        try:
            self._setup(ctx)
            low, rep = pipeline.run_all_blocking(self.src, self.s)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.rb.lowpoly = low
        _store_retopo_report(self.rb, rep["retopo"])
        _store_uv_report(self.rb, rep["uv"])
        return {"FINISHED"}

    def _many(self, ctx, targets):
        """Several parts at once (or one more while others run): each is detected and set up as what it is, copied
        out as it is now, and queued; a few run side by side and the rest wait their turn."""
        from . import jobs
        from .props import settings_for
        rb = ctx.scene.rb
        sent, skipped = [], []
        fresh = not jobs.running()
        for ob in targets:
            if jobs.has_source(ob.name):
                skipped.append("%s (already being worked on)" % ob.name)
                continue
            try:
                # a name typed on the panel belongs to the panel's own model; every other part is named after itself
                name = _new_run_name(rb, ob) if ob is rb.source else _part_name(rb, ob)
                jobs.start(ctx.scene, "game_ready", settings_for(rb, ob, name), src=ob, queue=True,
                           auto_export=rb.auto_export)
                sent.append(ob.name)
            except Exception as e:
                skipped.append("%s (%s)" % (ob.name, e))
        if sent and fresh:
            rb.rep_uv = rb.rep_bake = rb.rep_retopo = rb.rep_dev = ""
        if skipped:
            self.report({"WARNING"}, "Not started: " + "; ".join(skipped))
        if not sent:
            return {"CANCELLED"}
        self.report({"INFO"}, "Game-Ready started on %d model%s" % (len(sent), "" if len(sent) == 1 else "s"))
        return {"FINISHED"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        from . import jobs
        many = game_ready_targets(ctx)
        can_queue = not bpy.app.background and rb.run_background and INLINE[0] == 0
        if rb.busy:
            if can_queue and jobs.running() and jobs.can_add():
                try:
                    more = many if len(many) > 1 else [_resolve(ctx)[0]]
                except Exception as e:
                    _err(self, e)
                    return {"CANCELLED"}
                return self._many(ctx, more)
            self.report({"WARNING"}, "A job is already running")
            return {"CANCELLED"}
        if bpy.app.background:
            return self.execute(ctx)
        if can_queue and len(many) > 1:
            return self._many(ctx, many)
        try:
            self._setup(ctx)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        rb.progress = 0.0
        rb.rep_uv = rb.rep_bake = rb.rep_retopo = rb.rep_dev = ""
        if _background(self, ctx, "game_ready", self.s, src=self.src, queue=True, auto_export=rb.auto_export):
            return {"FINISHED"}                    # the butler's way: a hidden second Blender does the work
        rb.busy = True
        self.src_name = self.src.name
        self.low_name = ""
        INLINE[0] += 1
        self._counted = True
        self._timer_start(ctx)
        return {"RUNNING_MODAL"}

    def modal(self, ctx, event):
        rb = self.rb
        if event.type == "ESC" and event.value == "PRESS":
            if self.job:
                self.job.cancel()
                rb.status = "Cancelling after the current pass..."
            else:
                return self._end(ctx, False, "Cancelled")
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            return self._tick(ctx)
        except Exception as e:
            try:
                if self.job:
                    self.job.finish()
            except Exception:
                pass
            return self._end(ctx, False, "Stopped: %s" % e)

    def _tick(self, ctx):
        rb, s = self.rb, self.s
        stage = self.stages[0]
        # undo, delete or a file load kills object references: find the objects again by name, or stop politely
        if not _alive(self.src):
            self.src = bpy.data.objects.get(self.src_name)
        if self.low is not None and not _alive(self.low):
            self.low = bpy.data.objects.get(self.low_name)
            if self.job is not None or self.low is None:
                self.low = self.low if self.job is None else None
                raise RuntimeError("the result was removed or changed (undo?) while the job was running")
        if self.src is None:
            raise RuntimeError("the model was removed while the job was running")
        if stage in ("retopo", "uv") and not self.started:
            rb.status = "Retopology (cleaning + Quadriflow)..." if stage == "retopo" else "UV unwrap + pack..."
            rb.progress = 0.02 if stage == "retopo" else 0.25
            self.started = True
            _redraw()
            return {"RUNNING_MODAL"}               # let the UI repaint, work happens next tick
        if stage == "retopo":
            self.low, rep = pipeline.step_retopo(self.src, s)
            self.low_name = self.low.name
            rb.lowpoly = self.low
            _store_retopo_report(rb, rep)
        elif stage == "uv":
            rep = pipeline.step_uv(self.low, s)
            _store_uv_report(rb, rep)
        elif stage == "bake":
            if self.job is None:
                self.job = pipeline.make_bake_job(self.low, [self.src], s, rb.dev_world)
                self.job.begin(async_mode=True)
                self._total = max(len(self.job.steps), 1)
            st = self.job.poll()
            done = len(self.job.results)
            cur = self.job.step["pass"] if self.job.step else ""
            rb.progress = 0.3 + 0.65 * min(done / self._total, 1.0)
            if cur:
                rb.status = "Baking %s (%d/%d)" % (cur, min(done + 1, self._total), self._total)
            _redraw()
            if st not in ("DONE", "FAILED"):
                return {"RUNNING_MODAL"}
            ok, msg = _finish_bake(ctx, rb, self.low, self.job, s)
            return self._end(ctx, ok, msg)
        self.stages.pop(0)
        self.started = False
        return {"RUNNING_MODAL"}

    def _end(self, ctx, ok, msg):
        self._timer_stop(ctx)
        rb = self.rb
        rb.busy = False
        rb.progress = 1.0 if ok else 0.0
        rb.status = msg
        if getattr(self, "_counted", False):
            self._counted = False
            INLINE[0] = max(0, INLINE[0] - 1)
        try:
            self.report({"INFO" if ok else "WARNING"}, msg)
            if _alive(self.low):
                for o in ctx.view_layer.objects:
                    o.select_set(o == self.low)
                ctx.view_layer.objects.active = self.low
        except Exception:
            pass
        _redraw()
        return {"FINISHED"}

    def cancel(self, ctx):
        try:
            if self.job:
                self.job.finish()
        except Exception:
            pass
        finally:
            if getattr(self, "_counted", False):
                self._counted = False
                INLINE[0] = max(0, INLINE[0] - 1)
            self._timer_stop(ctx)
            ctx.scene.rb.busy = False


class RB_OT_open_folder(bpy.types.Operator):
    bl_idname = "rb.open_folder"
    bl_label = "Open Folder"
    bl_description = "Show the exported file and its textures in the file browser"

    def execute(self, ctx):
        import os
        d = os.path.dirname(bpy.path.abspath(ctx.scene.rb.last_export or ""))
        if not d or not os.path.isdir(d):
            self.report({"WARNING"}, "The export folder no longer exists")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=d)
        return {"FINISHED"}


def _err(op, e):
    """Tell the user, and keep the details for the Copy Report button."""
    from . import report
    report.record(getattr(op, "bl_label", ""), str(e))
    op.report({"ERROR"}, str(e))


class RB_OT_copy_report(bpy.types.Operator):
    bl_idname = "rb.copy_report"
    bl_label = "Copy Report"
    bl_description = ("Copy a report to the clipboard (what went wrong, your Blender and system versions, the last log "
                      "lines) ready to paste into a message. Nothing is sent, no file is attached, and your user "
                      "folder name is removed")

    def execute(self, ctx):
        from . import report
        try:
            ctx.window_manager.clipboard = report.build(ctx)
        except Exception as e:
            self.report({"ERROR"}, "Could not copy the report: %s" % e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Report copied. Paste it into your message (Ctrl V)")
        return {"FINISHED"}


class RB_OT_open_url(bpy.types.Operator):
    bl_idname = "rb.open_url"
    bl_label = "Open"
    bl_description = "Open this page in your web browser"
    url: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, ctx):
        if not self.url:
            return {"CANCELLED"}
        try:
            bpy.ops.wm.url_open(url=self.url)
        except Exception as e:
            self.report({"ERROR"}, "Could not open the page: %s" % e)
            return {"CANCELLED"}
        return {"FINISHED"}


class RB_OT_restart(bpy.types.Operator):
    bl_idname = "rb.restart_blender"
    bl_label = "Restart Blender"
    bl_description = ("Close Blender and open it again on the same file, so the updated addon is loaded. "
                      "You are asked first if anything is unsaved")

    unsaved: bpy.props.EnumProperty(
        name="Unsaved changes",
        items=[("SAVE", "Save, then restart", "Save the file as it is now and reopen it"),
               ("DISCARD", "Restart without saving", "Lose everything changed since the last save")],
        default="SAVE")

    @classmethod
    def poll(cls, ctx):
        from . import jobs
        if jobs.running() or INLINE[0] > 0:
            cls.poll_message_set("A job is running. Wait for it or press Stop first")
            return False
        return True

    def invoke(self, ctx, event):
        if bpy.data.is_dirty:
            if not bpy.data.filepath:
                self.unsaved = "DISCARD"          # nowhere to save to: the dialog says so, and the choice is theirs
            return ctx.window_manager.invoke_props_dialog(self, width=340)
        return ctx.window_manager.invoke_confirm(self, event)

    def draw(self, ctx):
        col = self.layout.column()
        if bpy.data.filepath:
            col.label(text="This file has unsaved changes.", icon="ERROR")
            col.prop(self, "unsaved", expand=True)
        else:
            col.label(text="This file has never been saved.", icon="ERROR")
            col.label(text="OK restarts and loses it. To keep it, press Cancel")
            col.label(text="(or Esc), save with Ctrl S, then restart.")

    @staticmethod
    def command():
        """What starts the new Blender: this Blender's own program, on the file that is open (if it has one)."""
        import os, sys
        exe = getattr(bpy.app, "binary_path", "") or ""
        if not os.path.isfile(exe):
            exe = sys.argv[0] if sys.argv and os.path.isfile(sys.argv[0]) else "blender"
        return [exe] + ([bpy.data.filepath] if bpy.data.filepath else [])

    def execute(self, ctx):
        import subprocess, sys
        if bpy.data.is_dirty and bpy.data.filepath and self.unsaved == "SAVE":
            import os, time
            t0 = time.time()
            try:
                done = bpy.ops.wm.save_mainfile()
            except Exception as e:                 # never quit on top of a failed save
                self.report({"ERROR"}, "Could not save the file, so Blender was not restarted: %s" % e)
                return {"CANCELLED"}
            try:
                fresh = os.path.getmtime(bpy.data.filepath) >= t0 - 2.0
            except OSError:
                fresh = False
            if "FINISHED" not in done or not fresh:
                self.report({"ERROR"}, "The file did not save, so Blender was not restarted")
                return {"CANCELLED"}
        try:
            if sys.platform == "win32":
                subprocess.Popen(self.command(), creationflags=0x00000008 | 0x00000200, close_fds=True)
            else:
                subprocess.Popen(self.command(), start_new_session=True, close_fds=True)
        except Exception as e:
            self.report({"ERROR"}, "Could not start Blender again, so this one stays open: %s" % e)
            return {"CANCELLED"}

        def _quit():
            try:
                from . import jobs
                jobs.shutdown()
            except Exception:
                pass
            bpy.ops.wm.quit_blender()

        bpy.app.timers.register(_quit, first_interval=0.5)
        return {"FINISHED"}


class RB_OT_cancel(bpy.types.Operator):
    bl_idname = "rb.cancel"
    bl_label = "Stop"
    bl_description = "Stop now. Your scene is left exactly as it was"
    job: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})     # one job's id; empty stops them all

    @classmethod
    def poll(cls, ctx):
        from . import jobs
        return jobs.running()

    def execute(self, ctx):
        from . import jobs
        jobs.cancel(self.job or None)
        if not self.job or len(jobs.JOBS) <= 1:
            ctx.scene.rb.status = "Stopping..."
        return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ rig

class RB_OT_transfer_rig(bpy.types.Operator):
    bl_idname = "rb.transfer_rig"
    bl_label = "Transfer Rig to Low-Poly"
    bl_description = ("Copy the skin weights of the rigged high-poly to the low-poly (nearest surface point), "
                      "keep the strongest bones per vertex and add the Armature modifier")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True)
            arm = rig.find_armature(src)
            if not arm:
                raise RuntimeError("%s is not skinned to an armature" % src.name)
            r = rig.transfer_weights(src, low, arm, rb.rig_max_influences)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Transferred %d bone groups from %s" % (r["groups"], r["armature"]))
        return {"FINISHED"}


class RB_OT_test_skin(bpy.types.Operator):
    bl_idname = "rb.test_skin"
    bl_label = "Test Deformation"
    bl_description = ("Pose the rig through stress poses (arms, elbows, hips, knees, fingers, head, spine), compare the "
                      "skinned low-poly with the skinned high-poly and report how far it drifts. Rest pose is restored")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import skin_check
        try:
            src, low = _resolve(ctx, need_low=True)
            arm = rig.find_armature(low)
            if not arm:
                raise RuntimeError("%s has no Armature modifier. Run Transfer Rig first" % low.name)
            r = skin_check.check(src, low, arm)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        worst = max(r["poses"], key=lambda p: p["max"]) if r["poses"] else None
        if worst:
            self.report({"INFO"}, "%d poses tested; worst drift %.1f mm (%s). Details in the system console" % (
                len(r["poses"]), 1000 * worst["max"], worst["name"]))
        else:
            self.report({"WARNING"}, "No known bones to pose on this rig")
        return {"FINISHED"}


class RB_OT_play_skin(bpy.types.Operator):
    bl_idname = "rb.play_skin"
    bl_label = "Play Deformation Test"
    bl_description = ("Animate the rig through its limits (arms, elbows, hips, knees, fingers, head, spine, then all at "
                      "once) and play it in the viewport. The high-poly is shown as a wire ghost so you can see how "
                      "closely the low-poly follows it. Press Stop to restore the rest pose")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import skin_check
        rb = ctx.scene.rb
        try:
            src, low = _resolve(ctx, need_low=True)
            arm = rig.find_armature(low)
            if not arm:
                raise RuntimeError("%s has no Armature modifier. Run Transfer Rig first" % low.name)
            a, b = skin_check.build_animation(src, low, arm, ghost_source=rb.skin_ghost)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if ctx.screen and not ctx.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
        self.report({"INFO"}, "Playing frames %d-%d. Press Stop Test to restore the rest pose" % (a, b))
        return {"FINISHED"}


class RB_OT_stop_skin(bpy.types.Operator):
    bl_idname = "rb.stop_skin"
    bl_label = "Stop Test"
    bl_description = "Stop playback, remove the test animation and restore the rest pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import skin_check
        try:
            src, low = _resolve(ctx, need_low=True)
            arm = rig.find_armature(low)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if ctx.screen and ctx.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        if arm and skin_check.clear_animation(arm, src, low):
            self.report({"INFO"}, "Test removed, rest pose restored")
        else:
            self.report({"INFO"}, "No test animation to remove")
        return {"FINISHED"}


def _heal_src(ctx):
    rb = ctx.scene.rb
    if rb.source is None:
        raise RuntimeError("Pick the high-poly first")
    return rb.source


class RB_OT_heal_detect(bpy.types.Operator):
    bl_idname = "rb.heal_detect"
    bl_label = "Find Problem Areas"
    bl_description = ("Look for narrow slits and thin double walls (the places retopo tears holes) and mark them in the "
                      "RB_Heal vertex group on the high-poly. Fingers, toes and the head of a rigged character are skipped. "
                      "Then paint the group to add or remove areas")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src = _heal_src(ctx)
            if _background(self, ctx, "heal_detect", settings_to_pipeline(rb, _safe_name(src.name)), src=src):
                return {"FINISHED"}
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        return self.execute(ctx)

    def execute(self, ctx):
        from .core import heal
        rb = ctx.scene.rb
        try:
            src = _heal_src(ctx)
            w, info = heal.detect(src, rb.heal_gap, True)
            heal.write_group(src, w)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "%d vertices marked (%d slit, %d thin-wall). Paint the RB_Heal group to refine" % (
            info["marked"], info["slit"], info["wall"]))
        return {"FINISHED"}


class RB_OT_heal_paint(bpy.types.Operator):
    bl_idname = "rb.heal_paint"
    bl_label = "Paint Heal Areas"
    bl_description = "Enter Weight Paint on the high-poly with the RB_Heal group active: paint red where holes/slits should be closed"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import heal
        try:
            src = _heal_src(ctx)
            if src.vertex_groups.get(heal.GROUP) is None:
                src.vertex_groups.new(name=heal.GROUP)
            src.vertex_groups.active = src.vertex_groups[heal.GROUP]
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for o in ctx.view_layer.objects:
                o.select_set(False)
            src.select_set(True)
            ctx.view_layer.objects.active = src
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Paint red where holes/slits should close. Switch back to Object Mode when done")
        return {"FINISHED"}


class RB_OT_heal_preview(bpy.types.Operator):
    bl_idname = "rb.heal_preview"
    bl_label = "Preview Heal"
    bl_description = ("Build the healed mesh that retopo will use and show it as '<name>_heal' so you can check it. "
                      "Delete it when you are done; it is not used directly")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, ctx, event):
        rb = ctx.scene.rb
        if _busy(self, ctx):
            return {"CANCELLED"}
        try:
            src = _heal_src(ctx)
            if _background(self, ctx, "heal_preview", settings_to_pipeline(rb, _safe_name(src.name)), src=src):
                return {"FINISHED"}
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        return self.execute(ctx)

    def execute(self, ctx):
        from .core import heal
        rb = ctx.scene.rb
        try:
            src = _heal_src(ctx)
            w = heal.read_group(src)
            if w is None or not w.any():
                w, _ = heal.detect(src, rb.heal_gap, True)
            old = bpy.data.objects.get(src.name + "_heal")
            if old:
                bpy.data.objects.remove(old)
            ob = heal.make_proxy(src, w, rb.heal_gap, name=src.name + "_heal")
            ob.name = src.name + "_heal"
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Healed preview: %s (not used directly; delete when done)" % ob.name)
        return {"FINISHED"}


class RB_OT_heal_clear(bpy.types.Operator):
    bl_idname = "rb.heal_clear"
    bl_label = "Clear"
    bl_description = "Remove the RB_Heal group from the high-poly and any heal preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import heal
        try:
            src = _heal_src(ctx)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        vg = src.vertex_groups.get(heal.GROUP)
        if vg:
            src.vertex_groups.remove(vg)
        old = bpy.data.objects.get(src.name + "_heal")
        if old:
            bpy.data.objects.remove(old)
        return {"FINISHED"}


class RB_OT_intent_analyse(bpy.types.Operator):
    bl_idname = "rb.intent_analyse"
    bl_label = "Analyse Deformation"
    bl_description = ("Put the rig through its stress poses on the high-poly and write where it stretches and bends into the "
                      "RB_Detail group (red = more quads). Then paint it to add or remove areas. With no rig and 'Estimate "
                      "Without Rig' ticked, a humanoid estimate is used")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import intent, rig
        rb = ctx.scene.rb
        try:
            src = _heal_src(ctx)
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            arm = rig.find_armature(src)
            if arm is not None:
                strain, _per = intent.rig_strain(src, arm)
                w = intent.normalise(strain)
            elif rb.intent_humanoid:
                w = intent.normalise(intent.humanoid_strain(src), floor=0.0)
            else:
                raise RuntimeError("The source has no rig. Tick 'Estimate Without Rig' for a humanoid, or paint RB_Detail by hand")
            intent.write_group(src, w)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "%d vertices marked in RB_Detail. Paint it to refine" % int((w > 0.35).sum()))
        return {"FINISHED"}


class RB_OT_intent_paint(bpy.types.Operator):
    bl_idname = "rb.intent_paint"
    bl_label = "Paint Detail"
    bl_description = "Weight-paint the high-poly: red = more quads here, blue = leave as is. Back to Object Mode when done"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import intent
        try:
            src = _heal_src(ctx)
            vg = src.vertex_groups.get(intent.GROUP) or src.vertex_groups.new(name=intent.GROUP)
            src.vertex_groups.active = vg
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for o in ctx.view_layer.objects:
                o.select_set(False)
            src.select_set(True)
            ctx.view_layer.objects.active = src
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        return {"FINISHED"}


class RB_OT_intent_clear(bpy.types.Operator):
    bl_idname = "rb.intent_clear"
    bl_label = "Clear"
    bl_description = "Remove the RB_Detail group so the map is measured from the rig again"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import intent
        try:
            src = _heal_src(ctx)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        vg = src.vertex_groups.get(intent.GROUP)
        if vg:
            src.vertex_groups.remove(vg)
        return {"FINISHED"}


def _group_enum():
    return [("RB_Remove", "Remove", ""), ("RB_Keep", "Keep", "")]


class RB_OT_surface_paint(bpy.types.Operator):
    bl_idname = "rb.surface_paint"
    bl_label = "Paint"
    bl_description = ("Weight-paint the high-poly: red = this area is removed (Paint Remove) or protected from removal "
                      "(Paint Keep) before retopo. Switch back to Object Mode when done")
    bl_options = {"REGISTER", "UNDO"}
    group: bpy.props.StringProperty(default="RB_Remove")

    def execute(self, ctx):
        try:
            src = _heal_src(ctx)
            vg = src.vertex_groups.get(self.group) or src.vertex_groups.new(name=self.group)
            src.vertex_groups.active = vg
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for o in ctx.view_layer.objects:
                o.select_set(False)
            src.select_set(True)
            ctx.view_layer.objects.active = src
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Paint red on %s. Back to Object Mode when done" % self.group[3:])
        return {"FINISHED"}


class RB_OT_surface_mark(bpy.types.Operator):
    bl_idname = "rb.surface_mark"
    bl_label = "Selection"
    bl_description = ("Edit Mode selection of the high-poly becomes the Remove (or Keep) area. Select faces in Edit Mode first; "
                      "'Fill' grows a selection across smooth surface")
    bl_options = {"REGISTER", "UNDO"}
    group: bpy.props.StringProperty(default="RB_Remove")

    def execute(self, ctx):
        import bmesh
        try:
            src = _heal_src(ctx)
            if ctx.mode != "EDIT_MESH" or ctx.edit_object != src:
                raise RuntimeError("Enter Edit Mode on the high-poly and select the faces first")
            vg = src.vertex_groups.get(self.group) or src.vertex_groups.new(name=self.group)
            bm = bmesh.from_edit_mesh(src.data)
            lay = bm.verts.layers.deform.verify()
            n = 0
            for v in bm.verts:
                if v.select:
                    v[lay][vg.index] = 1.0
                    n += 1
            bmesh.update_edit_mesh(src.data)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "%d vertices added to %s" % (n, self.group))
        return {"FINISHED"}


class RB_OT_surface_fill(bpy.types.Operator):
    bl_idname = "rb.surface_fill"
    bl_label = "Fill"
    bl_description = ("In Edit Mode: grow the selected faces across connected, smooth surface until a crease sharper than the "
                      "Fill Angle. Select one face on the area (a lining, a cap), press this, then Selection = Remove")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        import bmesh
        from .core import surface
        try:
            src = _heal_src(ctx)
            if ctx.mode != "EDIT_MESH" or ctx.edit_object != src:
                raise RuntimeError("Enter Edit Mode on the high-poly and select a face first")
            bm = bmesh.from_edit_mesh(src.data)
            bm.faces.ensure_lookup_table()
            if not any(f.select for f in bm.faces):
                raise RuntimeError("Select at least one face first")
            bm.normal_update()
            n = surface.fill_by_angle(bm, ctx.scene.rb.surface_angle)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(src.data)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "%d faces selected" % n)
        return {"FINISHED"}


class RB_OT_surface_invert(bpy.types.Operator):
    bl_idname = "rb.surface_invert"
    bl_label = "Invert"
    bl_description = "Swap the painted Remove area: everything that was not marked Remove becomes Remove, and vice versa"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        import numpy as np
        from .core import surface
        try:
            src = _heal_src(ctx)
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            w = surface.read_group(src, surface.REMOVE)
            if w is None:
                w = np.zeros(len(src.data.vertices))
            surface.write_group(src, surface.REMOVE, (w < 0.5).astype(float))
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        return {"FINISHED"}


class RB_OT_surface_preview(bpy.types.Operator):
    bl_idname = "rb.surface_preview"
    bl_label = "Preview"
    bl_description = ("Build the surface retopo will use (painted removals, outer skin only if ticked) and show it as "
                      "'<name>_surface'. Delete it when you are done; it is not used directly")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import surface
        rb = ctx.scene.rb
        try:
            src = _heal_src(ctx)
            if ctx.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            old = bpy.data.objects.get(src.name + "_surface")
            if old:
                bpy.data.objects.remove(old)
            ob, rep = surface.build(src, outer=rb.surface_outer, orient=rb.surface_thick, name=src.name + "_surface")
            ob.name = src.name + "_surface"
            if rb.surface_thick and rep["open_edges"] > 0:
                surface.thicken(ob, rb.surface_mm, rb.surface_side)
            src.hide_set(True)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        self.report({"INFO"}, "Preview: %s (%d faces kept). Delete it and unhide the source when done" % (ob.name, rep["faces_out"]))
        return {"FINISHED"}


class RB_OT_surface_clear(bpy.types.Operator):
    bl_idname = "rb.surface_clear"
    bl_label = "Clear"
    bl_description = "Remove the Remove/Keep paint groups from the high-poly and any surface preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import surface
        try:
            src = _heal_src(ctx)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for n in (surface.REMOVE, surface.KEEP):
            vg = src.vertex_groups.get(n)
            if vg:
                src.vertex_groups.remove(vg)
        old = bpy.data.objects.get(src.name + "_surface")
        if old:
            bpy.data.objects.remove(old)
        src.hide_set(False)
        return {"FINISHED"}


class RB_OT_pick_bone(bpy.types.Operator):
    bl_idname = "rb.pick_bone"
    bl_label = "Use Active Bone"
    bl_description = "Take the bone that is active on the armature (pose mode, edit mode or the Bone tab)"

    @classmethod
    def poll(cls, ctx):
        a = ctx.scene.rb.rig_armature or ctx.active_object
        return a is not None and a.type == "ARMATURE" and a.data.bones.active is not None

    def execute(self, ctx):
        rb = ctx.scene.rb
        a = rb.rig_armature or ctx.active_object
        rb.rig_armature = a
        rb.rig_bone = a.data.bones.active.name
        return {"FINISHED"}


class RB_OT_attach_bone(bpy.types.Operator):
    bl_idname = "rb.attach_bone"
    bl_label = "Attach Selected to Bone"
    bl_description = "Attach every selected object (except the armature) to the chosen bone, keeping its position"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, ctx):
        rb = ctx.scene.rb
        return bool(rb.rig_armature and rb.rig_bone and ctx.selected_objects)

    def execute(self, ctx):
        rb = ctx.scene.rb
        try:
            done, skipped = rig.attach_to_bone(list(ctx.selected_objects), rb.rig_armature, rb.rig_bone, rb.rig_mode)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        if skipped:
            self.report({"WARNING"}, "Skipped: " + "; ".join(skipped))
        if done:
            self.report({"INFO"}, "Attached %d object(s) to %s" % (len(done), rb.rig_bone))
        return {"FINISHED"}


class RB_OT_add_rig(bpy.types.Operator):
    bl_idname = "rb.add_rig"
    bl_label = "Add Rig to Result"
    bl_description = ("Fit a body skeleton of the chosen type to the game-ready result and skin it, without running "
                      "Game-Ready again. Replaces a rig added this way before")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, ctx):
        rb = ctx.scene.rb
        return rb.lowpoly is not None and rb.auto_rig != "NONE" and not rb.busy and ctx.mode == "OBJECT"

    def execute(self, ctx):
        from .core import autorig, rig
        rb = ctx.scene.rb
        low = rb.lowpoly
        old = rig.find_armature(low)
        if old is not None and not old.get("rb_auto_rig"):
            self.report({"WARNING"}, "This result already follows a rig (%s)" % old.name)
            return {"CANCELLED"}
        try:
            if old is not None:                            # a rig of ours from before: replace it
                mw = low.matrix_world.copy()
                low.parent = None
                low.matrix_world = mw
                data = old.data
                bpy.data.objects.remove(old)
                if data.users == 0:
                    bpy.data.armatures.remove(data)
            r = autorig.build(low, rb.auto_rig, (low.get("rb_asset") or low.name) + "_rig", rb.rig_max_influences)
        except autorig.RigError as e:
            self.report({"WARNING"}, "No rig added: %s" % e)
            rb.status = "No rig added: %s" % e
            return {"CANCELLED"}
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        note = ("; " + "; ".join(r["notes"])) if r["notes"] else ""
        rb.status = "Rig added: %d bones, skinned by %s%s" % (r["bones"], r["method"], note)
        self.report({"INFO"}, rb.status)
        return {"FINISHED"}


class RB_OT_redetect(bpy.types.Operator):
    bl_idname = "rb.redetect"
    bl_label = "Detect Again"
    bl_description = "Look at the model again and reload the recommended settings (this resets any Advanced changes)"

    @classmethod
    def poll(cls, ctx):
        return ctx.scene.rb.source is not None

    def execute(self, ctx):
        from .props import refresh_profile
        rb = ctx.scene.rb
        if rb.asset_kind != "AUTO":
            rb.asset_kind = "AUTO"
        refresh_profile(rb, redetect=True)
        from .core import profiles
        self.report({"INFO"}, "%s: %s" % (profiles.LABEL.get(rb.detected_kind, "?"), rb.detect_why))
        return {"FINISHED"}


def _garment_targets(ctx):
    rb = ctx.scene.rb
    arm = rb.rig_armature
    sel = [o for o in ctx.selected_objects if o.type == "MESH"]
    body = rb.garment_body
    if body is None and arm is not None:
        cands = [o for o in ctx.scene.objects if o.type == "MESH" and o not in sel and rig.find_armature(o) == arm]
        body = max(cands, key=lambda o: len(o.data.vertices)) if cands else None
    return arm, body, [o for o in sel if o is not body]


class RB_OT_garment_place(bpy.types.Operator):
    bl_idname = "rb.garment_place"
    bl_label = "Place Clothing on Body"
    bl_description = ("Scale and move the selected clothing onto the body: cuffs to the wrists, torso centred, sleeves at "
                      "arm height, and optionally the sleeves bent along the arms. For clothing that arrives at its own "
                      "size (generated models). Run before Fit Clothing to Rig")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, ctx):
        return bool(ctx.scene.rb.rig_armature and any(o.type == "MESH" for o in ctx.selected_objects))

    def execute(self, ctx):
        from .core import garment
        rb = ctx.scene.rb
        arm, body, pieces = _garment_targets(ctx)
        if body is None or not pieces:
            self.report({"ERROR"}, "Select the clothing (not the body); the body must be skinned to the armature")
            return {"CANCELLED"}
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        msgs = []
        for o in pieces:
            try:
                r = garment.auto_align(o, body, arm, rb.garment_bend)
            except Exception as e:
                self.report({"ERROR"}, "%s: %s" % (o.name, e))
                return {"CANCELLED"}
            msgs.append("%s x%.2f%s" % (o.name, r["scale"], "" if r["sleeves"] else " (no sleeves: centred only)"))
        self.report({"INFO"}, "Placed: " + "; ".join(msgs))
        return {"FINISHED"}


class RB_OT_garment_fit(bpy.types.Operator):
    bl_idname = "rb.garment_fit"
    bl_label = "Fit Clothing to Rig"
    bl_description = ("Weight the selected clothing meshes to the armature from the body: body weights copied and "
                      "smoothed, skirts handled so they do not split between the legs, and any Follow Bone parts applied")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, ctx):
        return bool(ctx.scene.rb.rig_armature and any(o.type == "MESH" for o in ctx.selected_objects))

    def execute(self, ctx):
        from .core import garment
        rb = ctx.scene.rb
        arm, body, pieces = _garment_targets(ctx)
        if body is None:
            self.report({"ERROR"}, "No skinned body found on %s: pick it in Body" % arm.name)
            return {"CANCELLED"}
        if not pieces:
            self.report({"ERROR"}, "Select the clothing meshes (not the body)")
            return {"CANCELLED"}
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            rep = garment.fit(pieces, body, arm, rb.garment_skirt, rb.garment_leg_pull, rb.garment_smooth, rb.rig_max_influences or 4)
        except Exception as e:
            _err(self, e)
            return {"CANCELLED"}
        sk = sum(r["skirt"] for r in rep)
        fo = sum(len(r["follow"]) for r in rep)
        self.report({"INFO"}, "Fitted %d piece(s) to %s from %s (%d skirt vertices, %d follow part(s))" % (
            len(rep), arm.name, body.name, sk, fo))
        return {"FINISHED"}


class RB_OT_garment_follow(bpy.types.Operator):
    bl_idname = "rb.garment_follow"
    bl_label = "Follow Bone"
    bl_description = ("Mark a part of the clothing to follow the chosen bone at the next fit. In Edit Mode: the selected "
                      "vertices. In Object Mode: every selected mesh, whole")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, ctx):
        rb = ctx.scene.rb
        return bool(rb.rig_armature and rb.rig_bone and any(o.type == "MESH" for o in ctx.selected_objects))

    def execute(self, ctx):
        from .core import garment
        rb = ctx.scene.rb
        edit = ctx.mode == "EDIT_MESH"
        obs = [o for o in (ctx.objects_in_mode if edit else ctx.selected_objects) if o.type == "MESH"]
        if edit:
            bpy.ops.object.mode_set(mode="OBJECT")              # selection is only readable from object mode
        n = 0
        for o in obs:
            verts = [v.index for v in o.data.vertices if v.select] if edit else None
            if edit and not verts:
                continue
            n += garment.set_follow(o, rb.rig_bone, rb.garment_follow_amount, verts)
        if edit:
            bpy.ops.object.mode_set(mode="EDIT")
        self.report({"INFO"}, "%d vertices will follow %s (%.0f%%) at the next fit" % (n, rb.rig_bone, rb.garment_follow_amount * 100))
        return {"FINISHED"}


class RB_OT_garment_follow_clear(bpy.types.Operator):
    bl_idname = "rb.garment_follow_clear"
    bl_label = "Clear Follow Parts"
    bl_description = "Remove every Follow Bone mark from the selected clothing"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        from .core import garment
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        n = sum(garment.clear_follow(o) for o in ctx.selected_objects if o.type == "MESH")
        self.report({"INFO"}, "Removed %d follow part(s)" % n)
        return {"FINISHED"}


_classes = (RB_OT_cancel, RB_OT_restart, RB_OT_add_rig, RB_OT_copy_report, RB_OT_open_url, RB_OT_open_folder, RB_OT_redetect, RB_OT_garment_place, RB_OT_garment_fit, RB_OT_garment_follow, RB_OT_garment_follow_clear, RB_OT_use_active, RB_OT_retopo, RB_OT_uv, RB_OT_measure, RB_OT_material, RB_OT_export,
            RB_OT_bake, RB_OT_game_ready, RB_OT_transfer_rig, RB_OT_heal_detect, RB_OT_heal_paint, RB_OT_heal_preview, RB_OT_heal_clear, RB_OT_intent_analyse, RB_OT_intent_paint, RB_OT_intent_clear, RB_OT_surface_paint, RB_OT_surface_mark, RB_OT_surface_fill, RB_OT_surface_invert, RB_OT_surface_preview, RB_OT_surface_clear, RB_OT_test_skin, RB_OT_play_skin, RB_OT_stop_skin, RB_OT_pick_bone, RB_OT_attach_bone)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
