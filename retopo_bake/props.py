import bpy
from .core import export as export_mod
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)


def _poll_mesh(self, obj):
    return obj.type == "MESH"


def _has_look(ob):
    """True if the object has a material with a colour, texture or any shader setup."""
    for slot in ob.material_slots:
        m = slot.material
        if m is not None:
            return True
    return False


def _show_materials(self, ctx):
    """When a textured/coloured source is picked, switch 3D viewports that are in Solid/Wireframe to
    Material Preview so its look is visible. Left alone if the user is already in Material/Rendered."""
    try:
        if not self.auto_shading or self.source is None or not _has_look(self.source):
            return
        for win in ctx.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    for sp in area.spaces:
                        if sp.type == "VIEW_3D" and sp.shading.type in {"SOLID", "WIREFRAME"}:
                            sp.shading.type = "MATERIAL"
    except Exception:
        pass


# what each Quality level switches on (the user can still change any of them afterwards)
QUALITY_PRESETS = {
    "DRAFT":    dict(heal=False, hidden_cull=False, wrap_source=False, detail_aware=True, intent=True),
    "STANDARD": dict(heal=True, heal_scope="MARKED", heal_voxel=0.0, hidden_cull=False, wrap_source=False,
                     detail_aware=True, intent=True),
    "HIGH":     dict(heal=True, heal_scope="ALL", heal_voxel=0.15, hidden_cull=True, wrap_source=True,
                     detail_aware=True, intent=True),
}


def _apply_quality(self, ctx):
    if globals().get("_QUIET", [False])[0]:
        return
    for k, v in QUALITY_PRESETS.get(self.auto_quality, {}).items():
        try:
            setattr(self, k, v)
        except Exception:
            pass


def refresh_profile(rb, redetect=False):
    """Detect what the source is (unless the user chose a kind) and load the recommended settings for it."""
    import json
    from .core import profiles, qwengine
    ob = rb.source
    if ob is None or ob.type != "MESH":
        rb.detected_kind, rb.detect_why, rb.profile_summary = "", "", ""
        return
    cache = ob.get("rb_detect")
    stamp = "2:%d:%d" % (len(ob.data.vertices), len(ob.modifiers))
    d = None
    if cache and not redetect:
        try:
            d = json.loads(cache)
            if d.get("stamp") != stamp:
                d = None
        except Exception:
            d = None
    if d is None:
        try:
            from .core import pipeline
            wrong = pipeline.preflight(ob)
            d = dict(kind="PROP", why=wrong, facts=dict(damaged=True)) if wrong else profiles.detect(ob, bpy.context.scene)
        except Exception as e:
            d = dict(kind="PROP", why="could not analyse (%s)" % e, facts={})
        d["facts"] = {k: (float(v) if isinstance(v, float) else v) for k, v in d["facts"].items()}
        d["stamp"] = stamp
        try:
            ob["rb_detect"] = json.dumps(d)
        except Exception:
            pass
    rb.detected_kind, rb.detect_why = d["kind"], d["why"]
    kind = d["kind"] if rb.asset_kind == "AUTO" else rb.asset_kind
    try:
        qw = qwengine.available()
    except Exception:
        qw = False
    rb.profile_summary = "\n".join(profiles.apply(rb, kind, rb.detail_level, d["facts"], qw))


def _rig_items():
    from .core import autorig
    return autorig.KINDS


_QUIET = [False]     # True while settings_for() borrows the panel: its changes must not ripple through the callbacks


def _on_source(self, ctx):
    if _QUIET[0]:
        return
    _show_materials(self, ctx)
    if self.asset_kind != "AUTO":
        self.asset_kind = "AUTO"                               # a new model starts from its own detection
    else:
        refresh_profile(self)


def _on_profile(self, ctx):
    if _QUIET[0]:
        return
    refresh_profile(self)


class RB_Settings(bpy.types.PropertyGroup):
    # ---- pairing
    asset_kind: EnumProperty(name="Kind", default="AUTO", update=_on_profile, items=[
        ("AUTO", "Auto-detect", "Work out what the model is and use the best path for it"),
        ("CHAR_RIG", "Character (rigged)", "A character skinned to an armature: edge flow for animation, loops at the joints"),
        ("CHAR", "Character (no rig)", "A standing human-like figure without a rig: edge flow from an estimated skeleton"),
        ("CLOTHING", "Clothing", "A garment: a thin shell worn over a body"),
        ("ACCESSORY", "Accessory", "A small item worn or carried: belt, pouch, hat, jewellery, weapon"),
        ("PROP", "Prop", "Furniture, tools, scenery and everything else")])
    detail_level: EnumProperty(name="Detail", default="STANDARD", update=_on_profile, items=[
        ("LOW", "Light", "Fewer polygons: background characters, mobile, distant props"),
        ("STANDARD", "Standard", "The recommended budget for a main game asset"),
        ("HIGH", "High", "Close-ups and hero assets: about twice the polygons, larger textures")])
    detected_kind: StringProperty(default="")
    detect_why: StringProperty(default="")
    profile_summary: StringProperty(default="")
    ui_advanced: BoolProperty(name="Advanced", default=False,
                              description="Show every individual setting and the step-by-step buttons. The recommended "
                                          "settings above are loaded into them; change what you need")
    follow_active: BoolProperty(name="Pick Up New Models", default=True,
                                description="When you import or select a model and no source is set, use it and work out "
                                            "the best settings for it")
    source: PointerProperty(name="High-Poly", type=bpy.types.Object, poll=_poll_mesh, update=_on_source,
                            description="The source mesh to bake from. It is never modified")
    auto_shading: BoolProperty(name="Show Textures", default=True,
                               description="Switch the viewport to Material Preview when you pick a high-poly that has "
                                           "a material or texture, so you can see it")
    lowpoly: PointerProperty(name="Low-Poly", type=bpy.types.Object, poll=_poll_mesh,
                             description="The game-ready mesh (created by Retopo, or bring your own)")
    asset_name: StringProperty(name="Name", default="", description="Base name for maps and the export")
    keep_previous: BoolProperty(name="Keep Previous Results", default=True,
                                description="Every run gets its own versioned name (name, name_v2, ...) so earlier "
                                            "results, their materials and their map files are never touched. "
                                            "Turn off to overwrite the last result of the same name")
    transfer_rig: BoolProperty(name="Transfer Rig", default=True,
                               description="If the high-poly is skinned to an armature, copy its weights to the low-poly "
                                           "and add the Armature modifier (and the same parent)")
    rig_copy: BoolProperty(name="Copy Armature", default=False,
                           description="Give the result its own copy of the armature instead of sharing the source's, "
                                       "so each version can be posed and exported independently")
    skin_ghost: BoolProperty(name="Show Source as Wire", default=True,
                             description="During the deformation test, draw the high-poly as a wire ghost over the low-poly")
    rig_max_influences: IntProperty(name="Max Influences", default=0, min=0, max=12,
                                    description="Bones per vertex. 0 = as many as the source itself uses (up to 12), so "
                                                "the result bends exactly like the source; a new rig gets 4. Set 4 or "
                                                "8 if your engine or platform limits it")
    sym_keep: EnumProperty(name="Mirror From", items=[
        ("AUTO", "Auto", "Use the half with more surface area"), ("POS", "+X side", "Keep the +X half"),
        ("NEG", "-X side", "Keep the -X half")], default="AUTO",
        description="Which half of the source defines the mirrored topology")
    heal: BoolProperty(name="Heal Before Retopo", default=True,
                       description="Close narrow slits, thin double walls and pin-holes in the retopo input so Quadriflow "
                                   "doesn't tear holes or lose rails. The source and its textures are not changed (the "
                                   "bake still reads the original). Uses the areas painted in the RB_Heal group; if there "
                                   "are none it finds them automatically")
    heal_scope: EnumProperty(name="Heal", items=[
        ("MARKED", "Marked Areas", "Only the areas found/painted in RB_Heal; everything else keeps the exact source surface"),
        ("ALL", "Whole Mesh", "A fine voxel remesh of the whole model first (closes every slit and double wall, leaves one clean "
                              "surface for Quadriflow). Loses detail finer than the gap size; fingers/toes/head of a rigged "
                              "character are kept exact")], default="MARKED",
        description="Where to apply the healing")
    spread_limbs: BoolProperty(name="Part Close Limbs", default=True,
                               description="When two limbs of a rigged character are too close together to stay separate "
                                           "(inner thighs, an arm against a hip), turn them apart a few degrees for the "
                                           "retopo and put the result back. Only acts when it is needed. Needs a rig")
    heal_keep_apart: BoolProperty(name="Keep Separate Parts Apart", default=True,
                                  description="Never close a gap between parts that are only joined far away along the surface (the inner thighs, an arm against the torso)")
    heal_voxel: FloatProperty(name="Voxel Size %", default=0.0, min=0.0, max=2.0, precision=3,
                              description="Voxel size for the heal remesh as a percentage of the model size. 0 = automatic "
                                          "from Gap Size. Smaller keeps more detail but is slower and heavier "
                                          "(capped to about a million faces)")
    hidden_cull: BoolProperty(name="Remove Hidden Interior", default=False,
                              description="Delete geometry nothing can see from outside (cavities inside cushions, inner "
                                          "layers) from the retopo input, so it doesn't leave doubled layers. The source "
                                          "and its textures are not changed")
    intent: BoolProperty(name="Density From Intent", default=True,
                         description="Put the quads where the model needs them: the painted RB_Detail group if there is one, "
                                     "otherwise the areas that stretch and bend most when the rig goes through its extreme poses "
                                     "(elbows, knees, shoulders, hips, neck). Uses the same density warp that keeps fingers apart")
    intent_deform: BoolProperty(name="From Rig Deformation", default=True,
                                description="Measure the rig's stress poses on the source to find the areas that need density. "
                                            "Ignored when an RB_Detail group has been painted")
    intent_humanoid: BoolProperty(name="Estimate Without Rig", default=False,
                                  description="No rig on the source? Fit a humanoid skeleton to the mesh and estimate the same map. "
                                              "Only for standing human-like characters (scans, sculpts)")
    intent_strength: FloatProperty(name="Strength", default=2.0, min=1.2, max=3.0, precision=2,
                                   description="How much denser the most important areas get (linear; 2 = about 4x the faces per area)")
    engine: EnumProperty(name="Engine", items=[
        ("QUADRIFLOW", "Quadriflow", "Blender's built-in remesher: fast, robust, supports exact mirror symmetry"),
        ("QUADWILD", "QuadWild (edge flow)", "Patch-based quad mesher: cleaner edge flow and loops, slower. Mirror symmetry works by quadrangulating one half and mirroring it. Falls back to Quadriflow when it fails. "
                                             "Not used for open sheets"),
    ], default="QUADRIFLOW")
    engine_field: BoolProperty(name="Deformation Flow (experimental)", default=False,
                               description="QuadWild: steer the edge flow with the deformation analysis (fit humanoid, stress poses) "
                                           "so quads run along limbs and rings fall across joints. Standing humanoids only")
    keep_light: BoolProperty(
        name="Keep Light Models As They Are", default=True,
        description="A model that is already light (about 8,000 triangles or fewer, or no heavier than the result "
                    "would be) is not retopologised: its own faces are kept and UVs, baking and export carry on. "
                    "Untick to retopologise it anyway")
    pole_guard: BoolProperty(
        name="Tidy Centre Seam", default=True,
        description="On a mirrored result, share out the widths of the quad columns beside the centre line and "
                    "square up the quads on it, without adding or removing a face (so no new poles). Turn off to "
                    "see the quad engine's own layout")
    intent_loops: BoolProperty(name="Joint Loops", default=False,
                               description="Put a closed edge loop on every joint that works hard when the rig bends "
                                           "(shoulders, elbows, wrists, hips, knees, ankles, neck), add support loops beside "
                                           "knees and elbows, and divide long thin limb quads. Reliable with the QuadWild "
                                           "engine; with Quadriflow the loops often cannot form. Needs a rig")
    surface_outer: BoolProperty(name="Outer Surface Only", default=False,
                                description="Keep only the outer skin and drop the inner skin and anything inside it. For cloth "
                                            "and other thin things the generator gave a made-up inside. Leaves an open sheet "
                                            "(openings stay open). Anything painted Keep is never dropped")
    surface_thick: BoolProperty(name="Add Thickness", default=False,
                                description="Retopo the clean outer sheet, then give the result a thickness and close the rim, "
                                            "so a skirt is one fabric-thick shell. The bake still reads the original source")
    surface_mm: FloatProperty(name="Thickness (mm)", default=4.0, min=0.1, max=100.0, precision=1,
                              description="Fabric thickness in millimetres (scene units are taken as metres)")
    surface_side: EnumProperty(name="Grow", items=[
        ("IN", "Inward", "The outer silhouette is kept; thickness goes inside"),
        ("OUT", "Outward", "The sheet becomes the inner face; thickness goes outside"),
        ("CENTER", "Both Ways", "Half each way")], default="IN", description="Which way the thickness is added")
    surface_angle: FloatProperty(name="Fill Angle", default=30.0, min=1.0, max=90.0,
                                 description="Fill by angle grows the selection across smooth surface and stops at creases sharper than this")
    heal_gap: FloatProperty(name="Gap Size %", default=0.4, min=0.05, max=3.0,
                            description="Slits and walls thinner than this, as a percentage of the model size, are closed")
    wrap_source: BoolProperty(name="Wrap to Source", default=False,
                              description="After retopo, snap the new mesh onto the source surface (guarded shrinkwrap) "
                                          "so it matches the silhouette and the bake needs less cage distance")
    wrap_symmetric: BoolProperty(name="Keep Mirror Exact", default=False,
                                 description="Wrap to the symmetrised source so left and right stay identical. "
                                             "Off: wrap to the real (slightly asymmetric) source; the centre seam stays closed")
    wrap_factor: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    wrap_max_pct: FloatProperty(name="Max Move %", default=1.5, min=0.1, max=10.0,
                                description="Largest distance a vertex may move, as a percentage of the model size")
    detail_aware: BoolProperty(name="Detail-Aware Density", default=True,
                               description="Rigged sources: spend extra quads on hands/fingers, feet and the head so "
                                           "fingers stay separate and the face keeps its features")
    detail_hand: FloatProperty(name="Hands", default=3.0, min=1.0, max=3.1,
                               description="Density multiplier (linear) around the hands")
    detail_foot: FloatProperty(name="Feet", default=1.0, min=1.0, max=3.1,
                               description="Density multiplier around the feet (off by default: can make some meshes unremeshable)")
    auto_rig: EnumProperty(
        name="Rig", default="NONE", items=_rig_items(),
        description="Give a character that has no rig a body skeleton and skin the result to it. Needs a standing "
                    "figure with its arms away from the body (T-pose or A-pose). Body only for now: no fingers, "
                    "face or control rig")
    head_replace: BoolProperty(
        name="Head Will Be Replaced", default=False,
        description="For characters whose head is swapped for another one later (a MetaHuman head in Unreal, for "
                    "example). The head is kept as a simple stand-in with a clean edge loop at the neck, and the "
                    "quads it would have used go to the body, hands and clothes instead")
    detail_head: FloatProperty(name="Head", default=2.2, min=1.0, max=3.1,
                               description="Density multiplier (linear) around the head")
    rig_armature: PointerProperty(name="Armature", type=bpy.types.Object, poll=lambda self, o: o.type == "ARMATURE",
                                  description="Armature to attach objects to")
    rig_bone: StringProperty(name="Bone", default="", description="Bone to attach the selected objects to")
    garment_body: PointerProperty(name="Body", type=bpy.types.Object, poll=lambda self, o: o.type == "MESH",
                                  description="The skinned character the clothing is fitted to. Empty = the largest mesh "
                                              "on the armature that is not selected")
    garment_bend: BoolProperty(name="Bend Sleeves to Arms", default=True,
                               description="After placing the garment, bend its sleeves to run along the arm bones "
                                           "(changes the garment's vertices)")
    garment_skirt: EnumProperty(name="Skirt", default="AUTO", items=[
        ("AUTO", "Skirt: Auto", "Cloth that hangs round both legs is weighted as a skirt; trouser legs are left to follow their leg"),
        ("ON", "Skirt: Everything Below Hips", "Treat all cloth below the hips as a skirt"),
        ("OFF", "Skirt: Off", "Plain copy of the body's weights everywhere")])
    garment_leg_pull: FloatProperty(name="Leg Pull", default=0.6, min=0.0, max=1.0, subtype="FACTOR",
                                    description="How much the legs carry a skirt. 0 = it hangs from the pelvis and the legs "
                                                "move inside it; 1 = it follows the legs fully")
    garment_smooth: IntProperty(name="Smoothing", default=4, min=0, max=30,
                                description="Smoothing passes over the copied weights (more = softer transitions)")
    garment_follow_amount: FloatProperty(name="Amount", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                         description="How strongly the marked part follows the bone (1 = rigidly)")
    rig_mode: EnumProperty(name="Attach As", items=[
        ("PARENT", "Parent to Bone", "Rigid follow. Works for any object type (meshes, curves, hair curves, empties)"),
        ("SKIN", "Skin 100% to Bone", "Weights the whole mesh to the bone with an Armature modifier, so it exports "
                                      "skinned (meshes only)")], default="PARENT")

    # ---- retopo
    auto_optimize: BoolProperty(name="Auto Optimise", default=True,
                                description="Find the smallest quad count that keeps the shape: legs, fingers and thin parts "
                                            "stay, open holes are filled. The Target Quads value is where the search starts "
                                            "(it can go up to 4x higher if the model needs it, and down to find a smaller size "
                                            "that still holds up). Turn off for an exact count")
    auto_quality: EnumProperty(name="Quality", items=[
        ("DRAFT", "Light", "Allow more loss: best for far-away LODs and props"),
        ("STANDARD", "Balanced", "Keep every feature, allow small shape change"),
        ("HIGH", "High", "Near-lossless shape and the full clean-up: whole-mesh heal with a fine voxel, hidden interior "
                         "removed, wrapped to the source. Slowest")], default="STANDARD",
        update=_apply_quality,
        description="How strictly the result must follow the source. Picking a level also sets the clean-up options below "
                    "(Light: none; Balanced: heal marked areas; High: everything). You can still change them")
    target_faces: IntProperty(name="Target Quads", default=6000, min=100, max=500000, soft_max=50000,
                              description="Approximate quad count of the low-poly (triangles are about twice this)")
    sym_x: BoolProperty(name="X", default=False, description="Mirror-symmetric topology across the character's centre line. The source is cut on its centre, one half is kept and mirrored, so the centre seam is exactly closed. Maps are still baked from the real (asymmetric) source")
    sym_y: BoolProperty(name="Y", default=False)
    sym_z: BoolProperty(name="Z", default=False)
    preserve_sharp: BoolProperty(name="Preserve Sharp", default=False)
    preserve_boundary: BoolProperty(name="Preserve Boundary", default=True)
    weld_dist: FloatProperty(name="Weld Distance", default=1e-5, min=0.0, precision=6, unit="LENGTH",
                             description="Merge vertices closer than this (fixes meshes split along UV seams)")
    fill_holes: BoolProperty(name="Fill Holes", default=True)
    min_island_pct: FloatProperty(name="Remove Specks < %", default=0.05, min=0.0, max=10.0,
                                  description="Drop floating shells smaller than this % of total surface area")
    seed: IntProperty(name="Seed", default=0, min=0)

    # ---- uv
    seam_angle: FloatProperty(name="Seam Angle", default=40.0, min=10.0, max=85.0,
                              description="Maximum normal cone per UV island. Lower = more, flatter islands")
    min_uv_island_pct: FloatProperty(name="Min Island %", default=0.3, min=0.0, max=10.0,
                                     description="Merge islands smaller than this % of the surface into a neighbour")
    respect_user_seams: BoolProperty(name="Respect My Seams", default=True,
                                     description="Edges you already marked as seams stay seams")
    hide_seams: BoolProperty(name="Hide Seams", default=True,
                             description="Re-route seams along straighter paths that favour hidden areas "
                                         "(undersides, inner limbs, the back) and creases")
    split_islands: BoolProperty(name="Artist Splits", default=True,
                                description="Add extra cuts to islands that would unwrap with stretch or pack badly, "
                                            "choosing hidden, short cuts (adds about 30-60 s)")
    front_axis: EnumProperty(name="Front", items=[
        ("-Y", "-Y (Blender / glTF)", ""), ("Y", "+Y", ""), ("-X", "-X", ""), ("X", "+X", "")], default="-Y",
        description="Direction the model faces; seams are hidden away from it")
    mirror_seams: BoolProperty(name="Mirror Seams", default=False,
                               description="Make the seam layout symmetric (needs symmetry enabled above)")
    uv_engine: EnumProperty(name="Packer", items=[
        ("TIGHT", "Tight (interlocking)", "Packs the true island outlines; typically 15-25 points better utilisation than Blender's packer"),
        ("BLENDER", "Blender", "Blender's built-in packer (fast)")], default="TIGHT")
    uv_margin_px: FloatProperty(name="Island Gap (px)", default=4.0, min=1.0, max=32.0,
                                description="Gap between islands in texels of the bake resolution")
    uv_pack_res: EnumProperty(name="Pack Precision", items=[
        ("512", "Fast", "About 35 s on a 5k-quad character"), ("768", "Normal", "About 70 s; best value"),
        ("1024", "Fine (slow)", "About 3 min; rarely better than Normal")], default="768",
        description="Resolution of the occupancy grid the packer searches. Higher packs tighter but takes longer")

    # ---- bake
    res: EnumProperty(name="Resolution", items=[("1024", "1K", ""), ("2048", "2K", ""), ("4096", "4K", ""),
                                                ("8192", "8K", "")], default="2048")
    bake_margin_px: IntProperty(name="Bleed (px)", default=16, min=1, max=128)
    pass_base: BoolProperty(name="Base Colour", default=True)
    pass_normal: BoolProperty(name="Normal", default=True)
    pass_ao: BoolProperty(name="Ambient Occlusion", default=True)
    pass_roughness: BoolProperty(name="Roughness", default=True)
    pass_metallic: BoolProperty(name="Metallic", default=True)
    pass_thickness: BoolProperty(name="Thickness", default=False)
    pass_id: BoolProperty(name="ID", default=False)
    pass_curvature: BoolProperty(name="Curvature", default=False)
    samples_geo: IntProperty(name="Colour Samples", default=4, min=1, max=64)
    samples_ao: IntProperty(name="AO / Thickness Samples", default=32, min=4, max=512)
    device: EnumProperty(name="Device", items=[("AUTO", "Auto", "GPU if Cycles has one enabled, else CPU"),
                                               ("CPU", "CPU", "")], default="AUTO")
    outdir: StringProperty(name="Output", subtype="DIR_PATH", default="",
                           description="Where maps and the export are written (default: next to the .blend)")

    # ---- material / export
    jpeg_base: BoolProperty(name="JPEG Base Colour", default=False,
                            description="Write the base colour as JPEG (much smaller GLB)")
    jpeg_quality: IntProperty(name="Quality", default=90, min=40, max=100)
    export_format: EnumProperty(name="Format", items=[("GLB", "GLB", ""), ("FBX", "FBX", "")], default="GLB")
    export_target: EnumProperty(name="Export To", items=export_mod.target_items(), default="GENERIC",
                                description="Prepare the file for a specific application")
    auto_export: BoolProperty(name="Export After Bake", default=True)

    # ---- state / reports (read-only UI)
    status: StringProperty(default="")
    progress: FloatProperty(default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    busy: BoolProperty(default=False)
    status_detail: StringProperty(default="")
    run_background: BoolProperty(
        name="Work in the Background", default=True,
        description="Make Game-Ready runs in a second, hidden Blender so this one stays free to work in and the "
                    "job can be stopped at any moment. Turn off only if the background worker cannot start on this computer")
    rep_retopo: StringProperty(default="")
    rep_dev: StringProperty(default="")
    rep_uv: StringProperty(default="")
    rep_bake: StringProperty(default="")
    dev_world: FloatProperty(default=0.0)
    last_export: StringProperty(default="")


def settings_for(rb, ob, name):
    """Pipeline settings for ``ob`` exactly as if it had been picked on the panel on its own (its kind detected, the
    recommendation for that kind loaded), with the panel left as the user has it. This is what lets several parts
    of a character be sent to Game-Ready in one go, each treated as what it is."""
    if rb.source is ob:
        return settings_to_pipeline(rb, name)
    keep = {}
    for p in rb.bl_rna.properties:
        k = p.identifier
        if k == "rna_type" or p.is_readonly:
            continue
        try:
            v = getattr(rb, k)
            keep[k] = tuple(v) if getattr(p, "is_array", False) or (p.type == "ENUM" and p.is_enum_flag) else v
        except Exception:
            pass
    try:
        _QUIET[0] = True
        rb.source = ob
        rb.asset_kind = "AUTO"
        _QUIET[0] = False
        refresh_profile(rb)
        return settings_to_pipeline(rb, name)
    finally:
        _QUIET[0] = True
        try:
            for k, v in keep.items():
                try:
                    if getattr(rb, k) != v:
                        setattr(rb, k, set(v) if isinstance(v, tuple) and rb.bl_rna.properties[k].type == "ENUM" else v)
                except Exception:
                    pass
        finally:
            _QUIET[0] = False


def settings_to_pipeline(rb, name):
    from .core import pipeline
    passes = [p for p, flag in (("BASE", rb.pass_base), ("NORMAL", rb.pass_normal), ("AO", rb.pass_ao),
                                ("ROUGHNESS", rb.pass_roughness), ("METALLIC", rb.pass_metallic),
                                ("THICKNESS", rb.pass_thickness), ("ID", rb.pass_id),
                                ("CURVATURE", rb.pass_curvature)) if flag]
    sym = ("X" if rb.sym_x else "") + ("Y" if rb.sym_y else "") + ("Z" if rb.sym_z else "")
    outdir = bpy.path.abspath(rb.outdir) if rb.outdir else ""
    return pipeline.Settings(
        target_faces=rb.target_faces, symmetry=sym, preserve_sharp=rb.preserve_sharp,
        preserve_boundary=rb.preserve_boundary, weld_dist=rb.weld_dist, fill_holes=rb.fill_holes,
        min_island_pct=rb.min_island_pct, seed=rb.seed, seam_angle=rb.seam_angle,
        min_uv_island_pct=rb.min_uv_island_pct, respect_user_seams=rb.respect_user_seams,
        mirror_seams=rb.mirror_seams, hide_seams=rb.hide_seams, split_islands=rb.split_islands,
        front_axis=rb.front_axis, uv_engine=rb.uv_engine, uv_margin_px=rb.uv_margin_px,
        uv_pack_res=int(rb.uv_pack_res), name=name, outdir=outdir, res=int(rb.res),
        bake_margin_px=rb.bake_margin_px, passes=passes, samples_geo=rb.samples_geo,
        samples_ao=rb.samples_ao, device=rb.device, jpeg_base=rb.jpeg_base, jpeg_quality=rb.jpeg_quality,
        export_format=rb.export_format, export_target=rb.export_target, transfer_rig=rb.transfer_rig, rig_max_influences=rb.rig_max_influences, rig_copy=rb.rig_copy,
        heal=rb.heal, spread_limbs=rb.spread_limbs, hidden_cull=rb.hidden_cull, intent=rb.intent, intent_deform=rb.intent_deform, intent_humanoid=rb.intent_humanoid, intent_strength=rb.intent_strength, intent_loops=rb.intent_loops, pole_guard=rb.pole_guard, keep_light=rb.keep_light, engine=rb.engine, engine_field=rb.engine_field, surface_outer=rb.surface_outer, surface_thick=rb.surface_thick, surface_mm=rb.surface_mm, surface_side=rb.surface_side, heal_gap=rb.heal_gap, heal_scope=rb.heal_scope, heal_voxel=rb.heal_voxel, heal_keep_apart=rb.heal_keep_apart, auto_optimize=rb.auto_optimize, auto_quality=rb.auto_quality, sym_keep=rb.sym_keep, wrap_source=rb.wrap_source, wrap_symmetric=rb.wrap_symmetric,
        wrap_factor=rb.wrap_factor, wrap_max_pct=rb.wrap_max_pct, detail_aware=rb.detail_aware, detail_hand=rb.detail_hand, detail_foot=rb.detail_foot,
        detail_head=rb.detail_head, head_replace=rb.head_replace,
        auto_rig=rb.auto_rig if (rb.detected_kind if rb.asset_kind == "AUTO" else rb.asset_kind) == "CHAR" else "NONE")


def register():
    bpy.utils.register_class(RB_Settings)
    bpy.types.Scene.rb = PointerProperty(type=RB_Settings)


def unregister():
    del bpy.types.Scene.rb
    bpy.utils.unregister_class(RB_Settings)
