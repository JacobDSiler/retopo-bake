"""Background worker: a second, windowless Blender that does the whole Game-Ready job so the Blender the user is
working in never blocks. Started by jobs.py as:  blender -b --python worker.py -- <job folder>
The job folder holds job.json (settings) and in.blend (the source and what it depends on); the worker writes
status.json as it goes, and out.blend + result.json at the end."""
import json
import os
import sys
import time
import traceback

JOB = sys.argv[sys.argv.index("--") + 1]
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = (("retopo", 0.02, 0.55), ("uv", 0.55, 0.65), ("bake", 0.65, 0.95), ("finish", 0.95, 1.0))


def status(stage, frac, text, **extra):
    d = dict(stage=stage, progress=round(float(frac), 3), text=text, time=time.time(), **extra)
    tmp = os.path.join(JOB, "status.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, os.path.join(JOB, "status.json"))
    except OSError:
        pass


def plain(o):
    """JSON-safe copy of a report (numpy numbers and arrays, tuples, objects)."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [plain(v) for v in o]
    if isinstance(o, (str, bool, int, float)) or o is None:
        return o
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist() if o.size <= 64 else None
    except Exception:
        pass
    return str(o)


def main():
    import bpy
    sys.path.insert(0, os.path.dirname(HERE))
    pkg = __import__(os.path.basename(HERE))
    import importlib
    core = importlib.import_module(pkg.__name__ + ".core")
    pipeline = importlib.import_module(core.__name__ + ".pipeline")
    config = importlib.import_module(core.__name__ + ".config")
    rig = importlib.import_module(core.__name__ + ".rig")

    with open(os.path.join(JOB, "job.json"), encoding="utf-8") as f:
        job = json.load(f)
    status("retopo", 0.01, "Opening the model")
    bpy.ops.wm.read_homefile(use_empty=True)
    with bpy.data.libraries.load(os.path.join(JOB, "in.blend"), link=False) as (src_lib, dst):
        dst.objects = list(src_lib.objects)
    sc = bpy.context.scene
    for o in dst.objects:
        if o is not None and o.name not in sc.collection.objects:
            sc.collection.objects.link(o)
    bpy.context.view_layer.update()
    task = job.get("task", "game_ready")
    src = bpy.data.objects.get(job.get("source") or "")
    low = bpy.data.objects.get(job.get("low") or "")
    if (src is None and job.get("source")) or (low is None and job.get("low")):
        raise RuntimeError("the model did not arrive in the background worker")
    s = pipeline.Settings(**job["settings"])
    deviation = importlib.import_module(core.__name__ + ".deviation")
    bake_mod = importlib.import_module(core.__name__ + ".bake")

    last = {"stage": "retopo", "lo": 0.02, "hi": 0.55, "n": 0, "text": ""}
    spans = {"game_ready": dict((n, (l, h)) for n, l, h in STAGES),
             "bake": {"bake": (0.03, 0.93), "finish": (0.93, 1.0)}}.get(task, {})

    def log(*a):
        config.log(*a)
        last["n"] += 1
        # creep forward inside the stage so the bar is never frozen; the latest line is the detail text
        frac = last["lo"] + (last["hi"] - last["lo"]) * (1.0 - 1.0 / (1.0 + last["n"] / 25.0))
        status(last["stage"], frac, last["text"], detail=" ".join(str(x) for x in a)[:160])

    def enter(name, text):
        lo, hi = spans.get(name, (0.02, 0.97))
        last.update(stage=name, lo=lo, hi=hi, n=0, text=text)
        status(name, lo, text)

    res = dict(ok=True, message="Finished")
    t0 = time.time()
    arm = rig.find_armature(src) if src is not None else None

    def do_bake(dev_world):
        enter("bake", "Baking textures")
        bjob = pipeline.make_bake_job(low, [src], s, dev_world, log)
        bjob.begin(async_mode=False)
        total = max(len(bjob.steps), 1)
        lo, hi = last["lo"], last["hi"]
        try:
            while bjob.state not in ("DONE", "FAILED"):
                cur = bjob.step["pass"] if bjob.step else ""
                done = len(bjob.results)
                if cur:
                    status("bake", lo + 0.01 + (hi - lo - 0.01) * min(done / total, 1.0),
                           "Baking %s (%d of %d)" % (cur.lower(), min(done + 1, total), total))
                bjob.poll()
        finally:
            if bjob.state not in ("DONE", "FAILED"):
                bjob.finish()
        lines = []
        for p in list(bjob.steps) + [k for k in bjob.results if k not in bjob.steps]:
            r = bjob.results.get(p)
            if r:
                lines.append("%s %s%s" % ("OK " if r.get("ok") else "FAIL", p, (" - " + r.get("msg", "")) if r.get("msg") else ""))
        if bjob.errors:
            lines.append("errors: " + "; ".join(bjob.errors))
        baked = any(r.get("ok") for r in bjob.results.values())
        extra = ""
        if baked:
            enter("finish", "Building the material")
            if (arm is not None and s.transfer_rig) or (arm is None and getattr(s, "auto_rig", "NONE") != "NONE"):
                if arm is None:
                    status("finish", 0.95, "Adding the rig")
                r = pipeline.step_rig(src, low, s, log)
                if r and r.get("error"):
                    res["rig_note"] = "No rig added: " + r["error"]
                elif r and r.get("auto"):
                    extra += "rig: %d bones, skinned by %s; " % (r["bones"], r["method"])
                    res["new_rig"] = r["armature"]
                    if r.get("notes"):
                        res["rig_note"] = "Rig: " + "; ".join(r["notes"])
                elif r:
                    extra += "rig: %d bone groups from %s; " % (r["groups"], r["armature"])
                    if r["armature"] != arm.name:
                        res["new_rig"] = r["armature"]
            pipeline.step_material(low, bjob, bjob.since, s)
            if job.get("auto_export"):
                status("finish", 0.97, "Exporting")
                res["export"] = pipeline.step_export(low, s, bjob.cfg)
                res["export_warnings"] = plain(getattr(pipeline.step_export, "warnings", []))
                extra += "exported " + res["export"]
        if extra:
            lines.append(extra)
        res.update(ok=baked, bake_lines=lines,
                   message=("Finished" + (" with bake errors" if bjob.errors else "")) if baked else
                   "Bake produced no maps: " + ("; ".join(bjob.errors) or "unknown error"))

    send_low = True
    if task in ("game_ready", "retopo"):
        enter("retopo", "Building the new topology")
        low, rep = pipeline.step_retopo(src, s, log)
        res["retopo"] = plain(rep)
        res["message"] = "Low-poly ready: %d quads" % rep["quads"]
        if task == "game_ready":
            enter("uv", "Unwrapping and packing UVs")
            res["uv"] = plain(pipeline.step_uv(low, s, log))
            do_bake(rep["deviation"]["fwd"]["max"])
    elif task == "uv":
        enter("uv", "Unwrapping and packing UVs")
        rep = pipeline.step_uv(low, s, log)
        res["uv"] = plain(rep)
        res["message"] = "UVs ready: %.0f%% of the texture used" % (rep["utilisation"] * 100)
    elif task == "bake":
        dev_world = float(job.get("dev_world") or 0.0)
        if not dev_world:
            status("bake", 0.02, "Measuring the fit")
            d = deviation.measure(low, src)
            dev_world = d["fwd"]["max"]
            res["deviation"] = plain(d)
        do_bake(dev_world)
    elif task == "measure":
        enter("measure", "Measuring the fit")
        res["deviation"] = plain(deviation.measure(low, src))
        res["message"] = "Measured"
        send_low = False
    elif task == "export":
        enter("export", "Exporting")
        cfg = bake_mod.BakeConfig(name=s.name, outdir=s.outdir or bake_mod.default_outdir())
        res["export"] = pipeline.step_export(low, s, cfg)
        res["export_warnings"] = plain(getattr(pipeline.step_export, "warnings", []))
        res["message"] = "Exported " + os.path.basename(res["export"])
        send_low = False
    elif task in ("heal_detect", "heal_preview"):
        import numpy as np
        heal = importlib.import_module(core.__name__ + ".heal")
        enter("heal", "Looking for slits and thin walls")
        w = heal.read_group(src) if task == "heal_preview" else None
        if w is None or not w.any():
            w, info = heal.detect(src, s.heal_gap, True)
            res["heal"] = plain(info)
        if task == "heal_detect":
            np.save(os.path.join(JOB, "weights.npy"), np.asarray(w, dtype=np.float32))
            res["message"] = "%d vertices marked (%d slit, %d thin-wall). Paint the RB_Heal group to refine" % (
                info["marked"], info["slit"], info["wall"])
            send_low = False
        else:
            last["text"] = "Building the healed preview"
            low = heal.make_proxy(src, w, s.heal_gap, name=src.name + "_heal")
            low.name = src.name + "_heal"
            res["aux"] = True
            res["message"] = "Healed preview ready: %s (for checking only; delete it when done)" % low.name
    else:
        raise RuntimeError("unknown task %r" % task)

    if send_low:
        status("finish", 0.985, "Handing the result back")
        keep = {low}
        if res.get("new_rig") and bpy.data.objects.get(res["new_rig"]):
            keep.add(bpy.data.objects[res["new_rig"]])
        res["low"] = low.name
        res["objects"] = [o.name for o in bpy.data.objects]
        res["materials"] = [m.name for m in bpy.data.materials]
        res["images"] = [im.name for im in bpy.data.images]
        bpy.data.libraries.write(os.path.join(JOB, "out.blend"), keep, path_remap="ABSOLUTE", fake_user=True)
    res["task"] = task
    res["seconds"] = round(time.time() - t0, 1)
    tmp = os.path.join(JOB, "result.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, os.path.join(JOB, "result.json"))
    status("done", 1.0, res["message"])


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException as e:                                 # report every failure; never leave the user waiting
        traceback.print_exc()
        try:
            with open(os.path.join(JOB, "error.json"), "w", encoding="utf-8") as f:
                json.dump(dict(error="%s" % (e,) or type(e).__name__, trace=traceback.format_exc()), f)
        except OSError:
            pass
        code = 1
    sys.stdout.flush()
    os._exit(code)                                             # skip Blender's shutdown: nothing here needs saving
