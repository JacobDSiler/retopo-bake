"""Collision-free asset names, so a second run never touches the first run's object, material or maps."""
import os

import bpy

from . import config
from .material import MAP_KINDS


def _taken(name, outdir):
    if bpy.data.objects.get(name + config.LOW_SUFFIX) or bpy.data.materials.get(name + "_mat"):
        return True
    if outdir and os.path.isdir(outdir):
        for k in MAP_KINDS:
            for ext in ("png", "jpg"):
                if os.path.isfile(os.path.join(outdir, "%s_%s.%s" % (name, k, ext))):
                    return True
        for ext in ("glb", "gltf", "fbx"):
            if os.path.isfile(os.path.join(outdir, "%s.%s" % (name, ext))):
                return True
    return False


def unique_asset(base, outdir=""):
    """base, base_v2, base_v3 ... the first name no object, material or output file already uses."""
    if not _taken(base, outdir):
        return base
    i = 2
    while _taken("%s_v%d" % (base, i), outdir):
        i += 1
    return "%s_v%d" % (base, i)
