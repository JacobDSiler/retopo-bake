"""Selected-to-active Cycles bake, source (high-poly) -> low-poly, with its own UVs.

Passes: BASE (colour from the source's own material), NORMAL (tangent; includes the source's
normal map), ROUGHNESS, METALLIC, AO, THICKNESS, ID, CURVATURE (derived from the normal map).

Lessons from production (see BRIEF.md) are built in:
 - temporary high-poly copies keep / get smooth shading (flat facets would bake into the normal map)
 - no PIL: numpy + bpy images only
 - stale-map protection: every map records the time the job started (``since``) and the material
   builder ignores older files
 - everything not needed for the pass is hidden from render (Cycles re-syncs the whole scene per pass)
 - runs as an async modal job in the UI (BakeJob.poll from a timer), blocking in background mode
 - base colour is baked first and unhit texels are repaired
 - per-step failures are reported, never silently swallowed
"""
import colorsys
import os
import time

import bmesh
import bpy
import numpy as np

from . import config, compat

PASS_ORDER = ["BASE", "NORMAL", "ROUGHNESS", "METALLIC", "AO", "THICKNESS", "ID", "CURVATURE"]
PASS_FILE = {"BASE": "basecolor", "NORMAL": "normal", "ROUGHNESS": "roughness", "METALLIC": "metallic",
             "AO": "ao", "THICKNESS": "thickness", "ID": "id", "CURVATURE": "curvature"}
PASS_CS = {"BASE": "sRGB", "NORMAL": "Non-Color", "ROUGHNESS": "Non-Color", "METALLIC": "Non-Color",
           "AO": "Non-Color", "THICKNESS": "Non-Color", "ID": "sRGB", "CURVATURE": "Non-Color"}


class BakeConfig:
    def __init__(self, **kw):
        self.name = "asset"
        self.outdir = ""
        self.res = 2048
        self.margin_px = 16
        self.fill_empty = True         # extend island colours over the empty UV space and save the maps opaque
        self.passes = ["BASE", "NORMAL", "AO", "ROUGHNESS", "METALLIC"]
        self.samples_geo = 4          # BASE / NORMAL / ROUGHNESS (AA only)
        self.samples_ao = 32          # AO / THICKNESS ray samples
        self.extrusion = 0.0          # 0 = auto (from deviation / bbox)
        self.max_ray = 0.0            # 0 = auto
        self.ao_dist = 0.0            # 0 = auto (3 % of bbox diagonal)
        self.thickness_dist = 0.0     # 0 = auto (8 % of bbox diagonal)
        self.id_mode = "AUTO"         # AUTO | MATERIAL | PART
        self.device = "AUTO"          # AUTO | CPU | GPU
        self.curvature_strength = 6.0
        self.deviation = 0.0          # world-space max low->high distance, if known (drives auto cage)
        self.repair_base = True
        self.jpeg_base = False
        self.jpeg_quality = 90
        self.uv_name = ""
        self.__dict__.update(kw)


def default_outdir(name="asset"):
    import tempfile
    if bpy.data.filepath:
        base = os.path.join(os.path.dirname(bpy.data.filepath), "rb_bake")
    else:
        base = os.path.join(tempfile.gettempdir(), "retopo_bake")
    return base


# ---------------------------------------------------------------------------------- helpers

def _bbox_diag(objs):
    import mathutils
    pts = []
    for o in objs:
        for c in o.bound_box:
            pts.append(o.matrix_world @ mathutils.Vector(c))
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    return ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2) ** 0.5


def _img_array(im):
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(h, w, 4)


def _set_img(im, arr):
    im.pixels.foreach_set(arr.astype(np.float32).ravel())
    im.update()


def save_image(im, path, fmt="PNG", quality=90):
    """Save without colour-management side effects (save_render would apply the view transform)."""
    im.filepath_raw = path
    im.file_format = fmt
    if fmt == "JPEG":
        try:
            im.save(quality=int(quality))
            return
        except TypeError:
            pass
    im.save()


def uv_coverage_mask(me, res, uv_name=None):
    """Boolean (res,res) mask of the texels covered by the low-poly's UV faces."""
    from . import uv_pack
    islands, uv = uv_pack.collect_islands(me, uv_name)
    mask = np.zeros((res, res), bool)
    for isl in islands:
        S = isl.segs.copy() * res
        x0, x1 = int(max(S[:, [0, 2]].min() - 1, 0)), int(min(S[:, [0, 2]].max() + 2, res))
        y0, y1 = int(max(S[:, [1, 3]].min() - 1, 0)), int(min(S[:, [1, 3]].max() + 2, res))
        if x1 <= x0 or y1 <= y0:
            continue
        S[:, [0, 2]] -= x0
        S[:, [1, 3]] -= y0
        m = uv_pack._fill_even_odd(S, y1 - y0, x1 - x0)
        mask[y0:y1, x0:x1] |= m
    return mask


def repair_unhit(arr, mask, max_iter=48):
    """Fill texels that are inside the UV layout but were never hit by a ray (alpha ~ 0),
    by propagating neighbouring valid colour outwards. Returns number of texels repaired."""
    valid = arr[..., 3] > 0.5
    todo = mask & ~valid
    n0 = int(todo.sum())
    if n0 == 0:
        return 0
    rgb = arr[..., :3].copy()
    have = valid.copy()
    for _ in range(max_iter):
        need = todo & ~have
        if not need.any():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(have.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            h = np.roll(np.roll(have, dy, 0), dx, 1)
            c = np.roll(np.roll(rgb, dy, 0), dx, 1)
            acc += c * h[..., None]
            cnt += h
        fill = need & (cnt > 0)
        rgb[fill] = acc[fill] / cnt[fill][:, None]
        have |= fill
    arr[..., :3] = rgb
    arr[..., 3] = np.where(have | valid, 1.0, arr[..., 3])
    return n0 - int((todo & ~have).sum())


def fill_background(arr):
    """Give every empty texel (alpha ~ 0: the space between UV islands) the colour of the nearest island and make
    the map fully opaque. Empty space left black and transparent is what darkens a texture in use: texture
    filtering and mip-maps blend it into the island edges, the more so the smaller the map. Pull-push fill:
    exact inside the islands, smooth outside. Returns the share of the map that was empty."""
    valid = arr[..., 3] > 0.5
    empty = float(1.0 - valid.mean())
    if empty <= 0.0 or not valid.any():
        arr[..., 3] = 1.0
        return empty
    h, w = valid.shape
    rgb = arr[..., :3].astype(np.float32) * valid[..., None]
    wt = valid.astype(np.float32)
    levels = [(rgb, wt)]
    while min(levels[-1][1].shape) > 1:                        # pull: weighted 2x2 averages down to one texel
        c, k = levels[-1]
        hh, ww = k.shape
        if hh % 2 or ww % 2:                                   # odd size: repeat the last row / column
            c = np.pad(c, ((0, hh % 2), (0, ww % 2), (0, 0)), mode="edge")
            k = np.pad(k, ((0, hh % 2), (0, ww % 2)), mode="edge")
            hh, ww = k.shape
        c2 = c.reshape(hh // 2, 2, ww // 2, 2, 3).sum((1, 3))
        k2 = k.reshape(hh // 2, 2, ww // 2, 2).sum((1, 3))
        nz = k2 > 0
        c2[nz] /= k2[nz][:, None]
        levels.append((c2, nz.astype(np.float32)))
    fill = levels[-1][0]
    for c, k in reversed(levels[:-1]):                         # push: empty texels take the coarser level's colour
        hh, ww = k.shape
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)[:hh, :ww]
        if c is rgb:
            fill = np.where(valid[..., None], arr[..., :3], up)
        else:
            have = k > 0
            fill = np.where(have[..., None], c, up)
    arr[..., :3] = fill
    arr[..., 3] = 1.0
    return empty


def derive_curvature(normal_arr, mask, strength=6.0):
    """Curvature from a tangent-space normal map: divergence of the normal's XY field.
    0.5 = flat, >0.5 convex, <0.5 concave. Never differences across island borders (mask)."""
    n = normal_arr[..., :3] * 2.0 - 1.0
    nx, ny = n[..., 0], n[..., 1]
    m = mask.astype(np.float32)

    def d(a, axis):
        f = np.roll(a, -1, axis) - np.roll(a, 1, axis)
        ok = np.roll(m, -1, axis) * np.roll(m, 1, axis) * m
        return f * ok * 0.5
    div = d(nx, 1) + d(ny, 0)
    res = normal_arr.shape[0]
    c = 0.5 + div * strength * (res / 1024.0)
    c = np.clip(c, 0.0, 1.0)
    out = np.empty_like(normal_arr)
    out[..., 0] = out[..., 1] = out[..., 2] = c
    out[..., 3] = 1.0
    return out


def pack_orm(ao, rough, metal, res):
    out = np.ones((res, res, 4), np.float32)
    out[..., 0] = ao[..., 0] if ao is not None else 1.0
    out[..., 1] = rough[..., 0] if rough is not None else 1.0
    out[..., 2] = metal[..., 0] if metal is not None else 0.0
    return out


# ------------------------------------------------------------------------- temp scene objects

def _emission_mat(name, color=None, from_socket_fn=None, ao=None):
    m = bpy.data.materials.new(config.TMP_PREFIX + name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if ao is not None:
        node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        node.inside = ao["inside"]
        node.samples = 1
        node.inputs["Distance"].default_value = ao["dist"]
        nt.links.new(node.outputs["AO"], em.inputs["Color"])
    elif color is not None:
        em.inputs["Color"].default_value = color
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _material_input_emission(mat, input_name, fallback):
    """Copy ``mat`` and route whatever drives Principled[input_name] into an Emission shader."""
    if not mat or not mat.use_nodes:
        return _emission_mat("fb", color=(fallback,) * 3 + (1,))
    m = mat.copy()
    m.name = config.TMP_PREFIX + mat.name
    nt = m.node_tree
    bsdf = compat.principled(nt.nodes)
    outs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
    if bsdf is None or not outs:
        return _emission_mat("fb", color=(fallback,) * 3 + (1,))
    out = next((o for o in outs if getattr(o, "is_active_output", False)), outs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    inp = bsdf.inputs[input_name]
    if inp.is_linked:
        nt.links.new(inp.links[0].from_socket, em.inputs["Color"])
    else:
        v = inp.default_value
        try:                                  # a colour socket holds four numbers, a value socket one
            em.inputs["Color"].default_value = (float(v[0]), float(v[1]), float(v[2]), 1.0)
        except TypeError:
            v = float(v)
            em.inputs["Color"].default_value = (v, v, v, 1.0)
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _vertex_color_material(me):
    attr = None
    if hasattr(me, "color_attributes") and len(me.color_attributes):
        attr = (me.color_attributes.active_color or me.color_attributes[0]).name
    m = bpy.data.materials.new(config.TMP_PREFIX + "vcol")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = compat.principled(nt.nodes)
    if attr:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = attr
        nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    return m


class _Scene:
    """Snapshot/restore of everything the bake touches."""

    def __init__(self, low, sources):
        sc = bpy.context.scene
        self.sc = sc
        self.low, self.sources = low, list(sources)
        self.render_engine = sc.render.engine
        self.cy = {k: getattr(sc.cycles, k) for k in ("samples", "device", "use_denoising", "use_adaptive_sampling")
                   if hasattr(sc.cycles, k)}
        self.hide = {o.name: o.hide_render for o in bpy.data.objects}
        self.low_mats = list(low.data.materials)
        self.low_slots = len(low.data.materials)
        vl = bpy.context.view_layer
        self.active = vl.objects.active
        self.selected = [o.name for o in vl.objects if o.select_get()]
        self.override = vl.material_override

    def restore(self):
        sc = self.sc
        sc.render.engine = self.render_engine
        for k, v in self.cy.items():
            try:
                setattr(sc.cycles, k, v)
            except Exception:
                pass
        for name, h in self.hide.items():
            o = bpy.data.objects.get(name)
            if o:
                o.hide_render = h
        self.low.data.materials.clear()
        for m in self.low_mats:
            self.low.data.materials.append(m)
        vl = bpy.context.view_layer
        vl.material_override = self.override
        for o in vl.objects:
            try:
                o.select_set(o.name in self.selected)
            except RuntimeError:
                pass
        if self.active and self.active.name in bpy.data.objects:
            vl.objects.active = self.active


def _pick_device(sc, pref):
    if pref == "CPU":
        sc.cycles.device = "CPU"
        return "CPU"
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        cp.refresh_devices() if hasattr(cp, "refresh_devices") else None
        devs = [d for d in cp.devices if d.type != "CPU" and d.use]
        if devs and cp.compute_device_type != "NONE":
            sc.cycles.device = "GPU"
            return "GPU"
    except Exception:
        pass
    sc.cycles.device = "CPU"
    return "CPU"


# ----------------------------------------------------------------------------------- the job

class BakeJob:
    """Drives a sequence of bake passes.

    Async (UI): call ``begin()`` then ``poll()`` from a modal timer until it returns 'DONE'/'FAILED'.
    Blocking (background / scripts): ``run_blocking()``.
    """

    def __init__(self, low, sources, cfg, log=config.log):
        self.low, self.sources, self.cfg, self.log = low, list(sources), cfg, log
        self.state = "NEW"
        self.step = None
        self.steps = []
        self.results = {}       # pass -> {"ok":bool,"path":str,"msg":str,"seconds":float}
        self.errors = []
        self.since = 0.0
        self.tmp_objs = []
        self.tmp_mats = []
        self.snap = None
        self.images = {}
        self._mask = None
        self._cancel = False
        self.async_mode = False

    # ---- lifecycle
    def begin(self, async_mode=False):
        cfg = self.cfg
        self.async_mode = async_mode and not bpy.app.background
        if not cfg.outdir:
            cfg.outdir = default_outdir(cfg.name)
        os.makedirs(cfg.outdir, exist_ok=True)
        if not self.low.data.uv_layers.active:
            raise RuntimeError("Low-poly has no UV map: unwrap it first")
        if cfg.uv_name and cfg.uv_name in self.low.data.uv_layers:
            self.low.data.uv_layers.active = self.low.data.uv_layers[cfg.uv_name]
        self.since = time.time() - 1.0
        self.snap = _Scene(self.low, self.sources)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        self.device = _pick_device(sc, cfg.device)
        try:
            sc.cycles.use_denoising = False
            sc.cycles.use_adaptive_sampling = False
        except Exception:
            pass
        diag = _bbox_diag(self.sources) or 1.0
        self.diag = diag
        # cage: rays start `extrusion` above the low-poly and may travel `max_ray`
        dev = max(cfg.deviation, 0.0)
        self.extrusion = cfg.extrusion or max(dev * 1.25, diag * 0.01)
        self.max_ray = cfg.max_ray or (self.extrusion * 2.0 + dev)
        self.ao_dist = cfg.ao_dist or diag * 0.03
        self.thick_dist = cfg.thickness_dist or diag * 0.08
        self.steps = [p for p in PASS_ORDER if p in cfg.passes and p != "CURVATURE"]
        # curvature needs the normal map
        if "CURVATURE" in cfg.passes and "NORMAL" not in self.steps:
            self.steps.insert(0 if "BASE" not in self.steps else 1, "NORMAL")
        if "BASE" in self.steps:                      # base colour first (brief)
            self.steps.remove("BASE")
            self.steps.insert(0, "BASE")
        self.queue = list(self.steps)
        self._mask = None
        self.state = "IDLE"
        self.log("bake: res %d passes %s device %s extrusion %.4f max_ray %.4f" % (
            cfg.res, self.steps, self.device, self.extrusion, self.max_ray))

    def cancel(self):
        self._cancel = True

    def _fail(self, msg):
        self.errors.append(msg)
        self.log("bake ERROR:", msg)

    def finish(self):
        """Always call: restores the scene and removes temporaries."""
        try:
            if self.snap:
                self.snap.restore()
        finally:
            for o in self.tmp_objs:
                if o.name in bpy.data.objects:
                    me = o.data
                    bpy.data.objects.remove(o)
                    if me and me.users == 0:
                        bpy.data.meshes.remove(me)
            for m in self.tmp_mats:
                if m.name in bpy.data.materials:
                    bpy.data.materials.remove(m)
            self.tmp_objs, self.tmp_mats = [], []
            for im in list(bpy.data.images):
                if im.name.startswith(config.TMP_PREFIX):
                    bpy.data.images.remove(im)
        self.state = "DONE" if not self.errors else "FAILED"

    # ---- scene prep per step
    def _hide_all_but(self, keep):
        keep = set(keep)
        for o in bpy.data.objects:
            o.hide_render = o not in keep

    def _tmp_sources(self, material_fn, weld=False, part_ids=False):
        """Temp copies of every source with replacement materials. material_fn(src_obj, slot_mat)->mat."""
        out = []
        for s in self.sources:
            me = s.data.copy()
            if weld or part_ids:
                bm = bmesh.new()
                bm.from_mesh(me)
                bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
                bm.to_mesh(me)
                bm.free()
            for p in me.polygons:
                p.use_smooth = True       # lesson: temp copies must be smooth-shaded
            ob = bpy.data.objects.new(config.TMP_PREFIX + s.name, me)
            bpy.context.collection.objects.link(ob)
            ob.matrix_world = s.matrix_world
            mats = [sl.material for sl in s.material_slots]
            me.materials.clear()
            if not mats:
                mats = [None]
            for m in mats:
                nm = material_fn(s, m)
                self.tmp_mats.append(nm)
                me.materials.append(nm)
            self.tmp_objs.append(ob)
            out.append(ob)
        return out

    def _ensure_source_materials(self):
        """Sources without a material (scans with vertex colours) get a temp one for BASE."""
        for s in self.sources:
            if not len(s.material_slots) or not any(sl.material for sl in s.material_slots):
                m = _vertex_color_material(s.data)
                self.tmp_mats.append(m)
                s.data.materials.clear()
                s.data.materials.append(m)

    def _target(self, name, res, cs):
        im = compat.new_image(config.TMP_PREFIX + name, res, res, alpha=True, colorspace=cs)
        if name == "normal":
            im.generated_color = (0.5, 0.5, 1.0, 1.0)
        mat = bpy.data.materials.new(config.TMP_PREFIX + "target_" + name)
        mat.use_nodes = True
        n = mat.node_tree.nodes.new("ShaderNodeTexImage")
        n.image = im
        mat.node_tree.nodes.active = n
        n.select = True
        self.tmp_mats.append(mat)
        self.low.data.materials.clear()
        self.low.data.materials.append(mat)
        return im

    def _prepare(self, p):
        cfg, sc = self.cfg, bpy.context.scene
        sc.cycles.samples = cfg.samples_ao if p in ("AO", "THICKNESS") else cfg.samples_geo
        args = dict(use_selected_to_active=True, margin=cfg.margin_px, margin_type="EXTEND",
                    cage_extrusion=self.extrusion, max_ray_distance=self.max_ray, use_clear=True,
                    use_cage=False, target="IMAGE_TEXTURES")
        srcs = self.sources
        if p == "BASE":
            self._ensure_source_materials()
            # The colour exactly as painted: whatever feeds Base Color, sent straight out as light. Blender's own
            # "diffuse colour" bake is NOT that - it darkens the colour by the metallic value (a skin texture with
            # metallic 0.4 came out 40% darker), and a game engine applies metallic itself, so it would count twice.
            if all(sl.material is not None and sl.material.use_nodes and compat.principled(sl.material.node_tree.nodes)
                   for s_ in self.sources for sl in s_.material_slots):
                srcs = self._tmp_sources(lambda s, m: _material_input_emission(m, "Base Color", 0.8))
                args.update(type="EMIT")
            else:                               # a hand-made shader with no Principled node: Blender's own reading
                args.update(type="DIFFUSE", pass_filter={"COLOR"})
        elif p == "NORMAL":
            args.update(type="NORMAL", normal_space="TANGENT")
        elif p == "ROUGHNESS":
            args.update(type="ROUGHNESS")
        else:
            if p == "METALLIC":
                srcs = self._tmp_sources(lambda s, m: _material_input_emission(m, "Metallic", 0.0))
            elif p == "AO":
                srcs = self._tmp_sources(lambda s, m: _emission_mat("ao", ao={"inside": False, "dist": self.ao_dist}),
                                         weld=True)
            elif p == "THICKNESS":
                srcs = self._tmp_sources(lambda s, m: _emission_mat("th", ao={"inside": True, "dist": self.thick_dist}),
                                         weld=True)
            elif p == "ID":
                srcs = self._id_sources()
            args.update(type="EMIT")
        im = self._target(PASS_FILE[p], cfg.res, PASS_CS[p])
        self._hide_all_but([self.low] + srcs)
        compat.select_for_bake(self.low, srcs)
        return im, args

    def _id_sources(self):
        mode = self.cfg.id_mode
        multi_mat = any(len([sl for sl in s.material_slots if sl.material]) > 1 for s in self.sources)
        if mode == "AUTO":
            mode = "MATERIAL" if multi_mat else "PART"
        palette = []
        K = 24
        for i in range(K):
            h = (i * 0.61803398875) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
            palette.append((r, g, b, 1.0))
        if mode == "MATERIAL":
            counter = [0]

            def fn(s, m):
                c = palette[counter[0] % K]
                counter[0] += 1
                return _emission_mat("id", color=c)
            return self._tmp_sources(fn)
        # per loose part (after welding): material_index cycles through the palette
        outs = []
        for s in self.sources:
            me = s.data.copy()
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
            bm.faces.ensure_lookup_table()
            seen = [False] * len(bm.faces)
            k = 0
            for f0 in bm.faces:
                if seen[f0.index]:
                    continue
                stack = [f0]
                seen[f0.index] = True
                while stack:
                    f = stack.pop()
                    f.material_index = k % K
                    for e in f.edges:
                        for g in e.link_faces:
                            if not seen[g.index]:
                                seen[g.index] = True
                                stack.append(g)
                k += 1
            bm.to_mesh(me)
            bm.free()
            for p_ in me.polygons:
                p_.use_smooth = True
            ob = bpy.data.objects.new(config.TMP_PREFIX + "id_" + s.name, me)
            bpy.context.collection.objects.link(ob)
            ob.matrix_world = s.matrix_world
            me.materials.clear()
            for c in palette:
                m = _emission_mat("id", color=c)
                self.tmp_mats.append(m)
                me.materials.append(m)
            self.tmp_objs.append(ob)
            outs.append(ob)
        return outs

    # ---- stepping
    def _start_step(self):
        p = self.queue.pop(0)
        t0 = time.time()
        self.step = {"pass": p, "t0": t0}
        try:
            im, args = self._prepare(p)
        except Exception as e:
            self._fail("%s prepare failed: %s" % (p, e))
            self.results[p] = {"ok": False, "msg": str(e)}
            self.step = None
            return
        self.step.update(im=im, args=args)
        try:
            if self.async_mode:
                r = bpy.ops.object.bake("INVOKE_DEFAULT", **{k: v for k, v in args.items()
                                                             if k in compat.op_props(bpy.ops.object.bake)})
                self.step["async"] = True
                if "RUNNING_MODAL" not in r and "FINISHED" not in r:
                    raise RuntimeError("bake did not start: %s" % (r,))
                if "FINISHED" in r:
                    self.step["async"] = False
            else:
                compat.call_op(bpy.ops.object.bake, "EXEC_DEFAULT", **args)
                self.step["async"] = False
        except Exception as e:
            self._fail("%s bake failed: %s" % (p, e))
            self.results[p] = {"ok": False, "msg": str(e)}
            self.step = None
            self._release_step_temps()

    def _release_step_temps(self):
        for o in self.tmp_objs:
            if o.name in bpy.data.objects:
                me = o.data
                bpy.data.objects.remove(o)
                if me and me.users == 0:
                    bpy.data.meshes.remove(me)
        self.tmp_objs = []

    def _finish_step(self):
        st = self.step
        p, im = st["pass"], st["im"]
        cfg = self.cfg
        path = os.path.join(cfg.outdir, "%s_%s.png" % (cfg.name, PASS_FILE[p]))
        try:
            arr = _img_array(im)
            if self._mask is None:
                self._mask = uv_coverage_mask(self.low.data, cfg.res, cfg.uv_name or None)
            hit = float((arr[..., 3] > 0.5)[self._mask].mean()) if self._mask.any() else 0.0
            msg = "coverage %.1f%%" % (hit * 100)
            if hit < 0.05:
                raise RuntimeError("pass produced no data (coverage %.1f%%): check the cage distance" % (hit * 100))
            if p == "BASE" and cfg.repair_base:
                n = repair_unhit(arr, self._mask)
                msg += ", repaired %d texels" % n
            if cfg.fill_empty:
                # no black, transparent space between the islands: that is what darkens small maps in use
                fill_background(arr)
                _set_img(im, arr)
            elif p == "BASE" and cfg.repair_base:
                _set_img(im, arr)
            save_image(im, path)
            if p == "BASE" and cfg.jpeg_base:
                save_image(im, path[:-4] + ".jpg", "JPEG", cfg.jpeg_quality)
            bpy.data.images.remove(im)       # the file on disk is the product; the material loads it fresh
            # keep only what later steps need (a 4k RGBA float map is 268 MB)
            if p == "NORMAL" and "CURVATURE" in cfg.passes:
                self.images[p] = (arr, path)
            elif p in ("AO", "ROUGHNESS", "METALLIC"):
                self.images[p] = (arr[..., :1].copy(), path)
            else:
                self.images[p] = (None, path)
            del arr
            self.results[p] = {"ok": True, "path": path, "msg": msg, "seconds": round(time.time() - st["t0"], 1)}
            self.log("bake %s ok: %s (%.1fs)" % (p, msg, time.time() - st["t0"]))
        except Exception as e:
            self._fail("%s finish failed: %s" % (p, e))
            self.results[p] = {"ok": False, "msg": str(e)}
        self._release_step_temps()
        self.step = None

    def _derived(self):
        cfg = self.cfg
        # curvature
        if "CURVATURE" in cfg.passes and "NORMAL" in self.images:
            try:
                arr = derive_curvature(self.images["NORMAL"][0], self._mask, cfg.curvature_strength)
                path = os.path.join(cfg.outdir, "%s_%s.png" % (cfg.name, PASS_FILE["CURVATURE"]))
                im = compat.new_image(config.TMP_PREFIX + "curv", cfg.res, cfg.res, colorspace="Non-Color")
                _set_img(im, arr)
                save_image(im, path)
                self.results["CURVATURE"] = {"ok": True, "path": path, "msg": "derived from normal"}
            except Exception as e:
                self._fail("CURVATURE failed: %s" % e)
        # ORM
        have = {k: self.images[k][0] for k in ("AO", "ROUGHNESS", "METALLIC") if k in self.images}
        if have:
            try:
                arr = pack_orm(have.get("AO"), have.get("ROUGHNESS"), have.get("METALLIC"), cfg.res)
                path = os.path.join(cfg.outdir, "%s_orm.png" % cfg.name)
                im = compat.new_image(config.TMP_PREFIX + "orm", cfg.res, cfg.res, colorspace="Non-Color")
                _set_img(im, arr)
                save_image(im, path)
                self.results["ORM"] = {"ok": True, "path": path, "msg": "packed R=AO G=Roughness B=Metallic"}
            except Exception as e:
                self._fail("ORM pack failed: %s" % e)

    def poll(self):
        """One tick of the async state machine. Returns 'RUNNING', 'DONE' or 'FAILED'."""
        if self.state in ("DONE", "FAILED"):
            return self.state
        if self.step is not None:
            if self.step.get("async") and bpy.app.is_job_running("OBJECT_BAKE"):
                return "RUNNING"
            self._finish_step()
        if self._cancel:
            self._fail("cancelled")
            self.queue = []
        if self.queue:
            self._start_step()
            return "RUNNING"
        if self.step is None and not self.queue:
            self._derived()
            self.finish()
        return self.state

    def run_blocking(self):
        self.begin(async_mode=False)
        try:
            while self.state not in ("DONE", "FAILED"):
                self.poll()
        finally:
            if self.state not in ("DONE", "FAILED"):
                self.finish()
        return self.results
