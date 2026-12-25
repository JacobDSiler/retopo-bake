"""Run the bundled QuadWild-BiMDF binaries (GPL-3.0, see vendor/quadwild). No bpy dependency.

quadwild:          input.obj -> *_rem.obj/.rosy/.sharp -> *_rem_p0.obj (patch layout)
quad_from_patches: *_rem_p0.obj -> *_quadrangulation.obj (all-quad mesh)
"""
import math
import os
import platform
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.normpath(os.path.join(_HERE, "..", "vendor", "quadwild"))


def _platform_dir():
    s = platform.system()
    return {"Windows": "windows", "Darwin": "macos", "Linux": "linux"}.get(s, "")


def find_binaries(vendor=None):
    """Return (dir, quadwild_path, quad_from_patches_path) or None if the platform build is not bundled."""
    d = os.path.join(vendor or VENDOR, _platform_dir())
    ext = ".exe" if sys.platform.startswith("win") else ""
    a, b = os.path.join(d, "quadwild" + ext), os.path.join(d, "quad_from_patches" + ext)
    return (d, a, b) if os.path.isfile(a) and os.path.isfile(b) else None


def _write(path, kv):
    with open(path, "w") as f:
        for k, v in kv:
            f.write("%s %s\n" % (k, v))


def read_obj(path):
    """Minimal OBJ reader (v / f only; polygons are kept). Returns (V list of 3-tuples, F list of index lists)."""
    V, F = [], []
    with open(path) as f:
        for l in f:
            t = l.split()
            if not t:
                continue
            if t[0] == "v":
                V.append((float(t[1]), float(t[2]), float(t[3])))
            elif t[0] == "f":
                F.append([int(x.split("/")[0]) - 1 for x in t[1:]])
    return V, F


# Weight of "quads as square as the surface allows" against "as regular as possible" in the last stage (the stock
# value is 0.005). None keeps the stock value.
MAIN_ALPHA = float(os.environ["RB_QW_ALPHA"]) if os.environ.get("RB_QW_ALPHA") else None


def _main_cfg(bindir, workdir, scale):
    base = os.path.join(bindir, "config", "main_config", "flow_noalign_lemon.txt")
    # scaleFact must stay where the stock config has it: moved to the end, the quantiser fails ("flow problem unbounded")
    lines = [("scaleFact %g" % scale) if l.startswith("scaleFact") else l for l in open(base).read().splitlines()]
    if MAIN_ALPHA is not None:
        lines = [("alpha %g" % MAIN_ALPHA) if l.startswith("alpha ") else l for l in lines]
    if not any(l.startswith("scaleFact") for l in lines):
        lines.insert(min(len(lines), 18), "scaleFact %g" % scale)
    path = os.path.join(workdir, "main_%g.txt" % scale)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


TIMEOUT = 900       # seconds one engine stage may take; the pipeline shortens it for the calmer stand-ins


def run(obj_path, workdir, sharp_thr=180.0, alpha=0.02, scale_prep=3.0, scale_main=1.0, target=None,
        field=None, sharp=None, refine=None, seed=7, timeout=None, vendor=None, log=print):
    """Quadrangulate ``obj_path``. Returns (path of the quad OBJ, info dict). Raises RuntimeError on failure.

    target: wanted face count. The quantiser is cheap next to the field/patch stage, so it is run once at
            ``scale_main``, the scale is corrected from the count (faces ~ 1/scale^2) and it runs again.
    field:  optional callable(V, F, rosy_lines) -> rosy_lines, called on QuadWild's own remesh with its
            solved direction field; the returned field replaces it and the patches are traced from that.
    """
    timeout = timeout or TIMEOUT
    found = find_binaries(vendor)
    if not found:
        raise RuntimeError("QuadWild binaries for this platform are not bundled (see vendor/quadwild/README.md)")
    bindir, qw, qfp = found
    os.makedirs(workdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(obj_path))[0]
    src = os.path.join(workdir, name + ".obj")
    if os.path.abspath(src) != os.path.abspath(obj_path):
        shutil.copyfile(obj_path, src)
    cfg = os.path.join(workdir, "config")       # the binaries read config/satsuma/*.json relative to the cwd
    if not os.path.isdir(cfg):
        shutil.copytree(os.path.join(bindir, "config"), cfg)
    prep = os.path.join(workdir, "prep.txt")
    _write(prep, [("do_remesh", 1), ("sharp_feature_thr", sharp_thr), ("alpha", alpha), ("scaleFact", scale_prep)])

    def call(args, label):
        t = time.time()
        log("quadwild: %s ..." % label)
        p = subprocess.run(args, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        log("quadwild: %s done in %.0fs (exit %s)" % (label, time.time() - t, p.returncode))
        if os.environ.get("QW_DEBUG"):
            for l in p.stdout.splitlines()[-12:]:
                log("qw> " + l)
        return p
    info = {"field": False}
    if field is None and sharp is None and refine is None:
        call([qw, src, "2", prep], "field + patches")
        patches = os.path.join(workdir, name + "_rem_p0.obj")
    else:
        call([qw, src, "1", prep], "remesh + field")
        rem = os.path.join(workdir, name + "_rem.obj")
        rosy = os.path.join(workdir, name + "_rem.rosy")
        sharp_path = os.path.join(workdir, name + "_rem.sharp")
        if not (os.path.isfile(rem) and os.path.isfile(rosy)):
            raise RuntimeError("QuadWild produced no field")
        V, F = read_obj(rem)
        lines = open(rosy).read().splitlines()
        new = field(V, F, lines) if field is not None else None
        if new is None:
            new = lines
        sharp_lines = sharp(V, F, open(sharp_path).read().splitlines() if os.path.isfile(sharp_path) else []) if sharp is not None else None
        if refine is not None:
            # may change the topology (cut edge rings in): returns new V, F (triangles), rosy lines, sharp lines
            V, F, new, sharp_lines = refine(V, F, new, sharp_lines)
            rem = os.path.join(workdir, name + "_rem_refined.obj")
            with open(rem, "w") as f:
                for v in V:
                    f.write("v %.9g %.9g %.9g\n" % tuple(v))
                for t in F:
                    f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
        if True:
            # the second pass takes the remeshed mesh as is (no new remesh) and our field
            sub = os.path.join(workdir, "pass2")
            os.makedirs(sub, exist_ok=True)
            if not os.path.isdir(os.path.join(sub, "config")):
                shutil.copytree(os.path.join(bindir, "config"), os.path.join(sub, "config"))
            shutil.copyfile(rem, os.path.join(sub, "r.obj"))
            if sharp_lines is not None:
                with open(os.path.join(sub, "r.sharp"), "w") as f:
                    f.write("\n".join(sharp_lines) + "\n")
            elif os.path.isfile(sharp_path):
                shutil.copyfile(sharp_path, os.path.join(sub, "r.sharp"))
            with open(os.path.join(sub, "r.rosy"), "w") as f:
                f.write("\n".join(new) + "\n")
            _write(os.path.join(sub, "prep.txt"), [("do_remesh", 0), ("sharp_feature_thr", sharp_thr),
                                                  ("alpha", alpha), ("scaleFact", scale_prep)])
            args = [qw, "r.obj", "2", "prep.txt", "r.rosy"] + (["r.sharp"] if os.path.isfile(os.path.join(sub, "r.sharp")) else [])
            t = time.time()
            pr = subprocess.run(args, cwd=sub, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            if os.environ.get("QW_DEBUG"):
                for l in pr.stdout.splitlines():
                    if "harp" in l or "eature" in l or "rror" in l or "atch" in l or "anifold" in l or "ailed" in l:
                        log("qw> " + l)
            log("quadwild: patches from the deformation field in %.0fs" % (time.time() - t))
            workdir, name = sub, "r"
            info["field"] = (field is not None or refine is not None) and new is not lines
        patches = os.path.join(workdir, "r_rem_p0.obj")
    if not os.path.isfile(patches):
        raise RuntimeError("QuadWild produced no patch layout")

    def quantise(scale):
        main = _main_cfg(bindir, workdir, scale)
        pn = os.path.basename(patches)[:-4]
        out = os.path.join(workdir, "%s_%d_quadrangulation.obj" % (pn, seed))
        if os.path.isfile(out):
            os.remove(out)
        call([qfp, patches, str(seed), main], "quantise (scale %g)" % scale)
        if not os.path.isfile(out):
            raise RuntimeError("QuadWild produced no quad mesh")
        return out, sum(1 for l in open(out) if l.startswith("f "))
    scale = scale_main
    out, n = quantise(scale)
    tried = [(scale, n)]
    best = (abs(n - target) if target else 0, out, n, scale)
    for _ in range(3 if target else 0):
        if abs(best[2] - target) <= 0.08 * target:
            break
        if len(tried) >= 2 and tried[-1][1] != tried[-2][1]:      # secant on log(count) vs log(scale)
            (s1, n1), (s2, n2) = tried[-2], tried[-1]
            slope = (math.log(n2) - math.log(n1)) / (math.log(s2) - math.log(s1))
            slope = min(slope, -0.3)
            nxt = s2 * math.exp((math.log(target) - math.log(n2)) / slope)
        else:
            nxt = scale * (n / float(target)) ** 0.5
        nxt = min(max(nxt, 0.3), 12.0)
        if any(abs(nxt - s0) <= 0.02 * s0 for s0, _n0 in tried):
            break                         # already at the end of the range: the same scale gives the same mesh
        if len(tried) >= 2 and tried[-1][1] == tried[-2][1]:
            break                         # the count does not answer to the scale (the patch layout sets it)
        try:
            out2, n2 = quantise(nxt)
        except RuntimeError:
            break
        tried.append((nxt, n2))
        if abs(n2 - target) < best[0]:
            best = (abs(n2 - target), out2, n2, nxt)
        n, scale = n2, nxt
    _d, out, n, scale = best
    info.update(faces=n, scale=scale)
    return out, info
