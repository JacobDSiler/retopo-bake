"""Final material from the baked maps (stale-map protected) + glTF-friendly ORM wiring."""
import os

import bpy

from . import config, compat

MAP_KINDS = ("basecolor", "normal", "orm", "ao", "roughness", "metallic", "curvature", "thickness", "id")


def find_maps(outdir, name, since=0.0):
    """{kind: path} for map files that exist AND are newer than ``since`` (a failed bake can leave
    old files behind; building a material from them gives a plausible but wrong result)."""
    out, stale = {}, []
    for k in MAP_KINDS:
        for ext in ("png", "jpg"):
            p = os.path.join(outdir, "%s_%s.%s" % (name, k, ext))
            if os.path.isfile(p):
                if os.path.getmtime(p) >= since:
                    out[k] = p
                else:
                    stale.append(p)
    return out, stale


def _gltf_group():
    names = ["glTF Material Output"] if bpy.app.version >= (4, 2, 0) else ["glTF Settings"]
    name = names[0]
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    if hasattr(ng, "interface"):
        ng.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    else:
        ng.inputs.new("NodeSocketFloat", "Occlusion")
    return ng


def _load(path, cs, name=None):
    im = bpy.data.images.load(path, check_existing=True)     # re-use on repeated builds ...
    try:
        im.reload()                                           # ... but always pick up the fresh file
    except Exception:
        pass
    im.colorspace_settings.name = cs
    return im


def build_material(ob, outdir, name, since=0.0, log=config.log, jpeg_base=False, jpeg_quality=90,
                   mat_name=None):
    maps, stale = find_maps(outdir, name, since)
    for s in stale:
        log("material: ignoring stale map", s)
    if "basecolor" not in maps and "normal" not in maps and "orm" not in maps:
        raise RuntimeError("No fresh baked maps found in %s (stale files ignored: %d)" % (outdir, len(stale)))
    if jpeg_base and "basecolor" in maps and maps["basecolor"].endswith(".png"):
        jp = maps["basecolor"][:-4] + ".jpg"
        if not (os.path.isfile(jp) and os.path.getmtime(jp) >= since):
            from .bake import save_image
            im = bpy.data.images.load(maps["basecolor"], check_existing=False)
            try:
                im.reload()
                save_image(im, jp, "JPEG", jpeg_quality)
            finally:
                bpy.data.images.remove(im)
        maps["basecolor"] = jp
    mat = bpy.data.materials.get(mat_name or (name + "_mat")) or bpy.data.materials.new(mat_name or (name + "_mat"))
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (400, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def tex(kind, cs, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _load(maps[kind], cs)
        n.location = (-500, y)
        return n

    if "basecolor" in maps:
        t = tex("basecolor", "sRGB", 300)
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    if "orm" in maps:
        t = tex("orm", "Non-Color", 0)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-200, 0)
        nt.links.new(t.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = _gltf_group()
        g.location = (100, -250)
        nt.links.new(sep.outputs["Red"], g.inputs["Occlusion"])
    else:
        if "roughness" in maps:
            t = tex("roughness", "Non-Color", 0)
            nt.links.new(t.outputs["Color"], bsdf.inputs["Roughness"])
        if "metallic" in maps:
            t = tex("metallic", "Non-Color", -250)
            nt.links.new(t.outputs["Color"], bsdf.inputs["Metallic"])
    if "normal" in maps:
        t = tex("normal", "Non-Color", -500)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (100, -500)
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    mat.use_backface_culling = True       # game-ready default; the glTF exporter writes doubleSided=false
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    log("material: built", mat.name, "from", sorted(maps))
    return mat, maps
