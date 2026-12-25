import bpy

from . import stale, beta
from .core import rig as rig_mod


def _lines(layout, text, icon="NONE"):
    for i, ln in enumerate(text.split("\n")):
        if ln:
            layout.label(text=ln, icon=icon if i == 0 else "NONE")


_KIND_ICON = {"CHAR_RIG": "ARMATURE_DATA", "CHAR": "OUTLINER_OB_ARMATURE", "CLOTHING": "MOD_CLOTH",
              "ACCESSORY": "OUTLINER_OB_EMPTY", "PROP": "MESH_CUBE"}


_DEV = __import__("re").compile(r"max ([\d.]+)% / p95 ([\d.]+)%")


def _unfit(why):
    return bool(why) and ("The file is damaged" in why or "has no faces" in why or "sits on one point" in why)


def _wrap(text, width):
    out, line = [], ""
    for w in str(text).split():
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return out + ([line] if line else [])


def _job_lines(box, jobs):
    """One line per model of a multi-model run: what it is doing, how far along, and its own Stop."""
    col = box.column(align=True)
    for d in jobs.DONE[-12:]:
        row = col.row(align=True)
        row.label(text="%s: %s" % (d["name"][:28], d["text"][:44]),
                  icon="CHECKMARK" if d["ok"] else ("CANCEL" if d.get("stopped") else "ERROR"))
    for j in jobs.JOBS[:16]:
        row = col.row(align=True)
        if j["proc"] is None:
            row.label(text="%s: waiting for its turn" % j["label"][:28], icon="SORTTIME")
        else:
            row.label(text="%s: %s  %d%%" % (j["label"][:28], j["text"][:30], int(j["progress"] * 100)), icon="TIME")
        row.operator("rb.cancel", text="", icon="X").job = j["id"]
    if len(jobs.JOBS) > 16:
        col.label(text="... and %d more waiting" % (len(jobs.JOBS) - 16))


class RB_PT_main(bpy.types.Panel):
    bl_label = "Retopo & Bake"
    bl_idname = "RB_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Retopo & Bake"

    def draw(self, ctx):
        from .core import profiles
        lay = self.layout
        rb = ctx.scene.rb
        if stale.is_stale():
            box = lay.box()
            box.alert = True
            box.label(text="This addon was updated on disk.", icon="FILE_REFRESH")
            box.label(text="Restart Blender to use the new version.")
            box.operator("rb.restart_blender", icon="FILE_REFRESH")
        row = lay.row(align=True)
        row.prop(rb, "source", text="Model")
        row.operator("rb.use_active", text="", icon="EYEDROPPER")
        if not rb.source:
            box = lay.box()
            box.label(text="Import or select a model", icon="INFO")
            box.label(text="and it is picked up here.")
            return
        kind = rb.detected_kind if rb.asset_kind == "AUTO" else rb.asset_kind
        if _unfit(rb.detect_why):
            # the model itself is broken: say so plainly, here, before anything is run on it
            box = lay.box()
            box.alert = True
            box.label(text="This model cannot be used as it is", icon="ERROR")
            col = box.column(align=True)
            col.scale_y = 0.8
            for ln in _wrap(rb.detect_why, 44):
                col.label(text=ln)
            box.operator("rb.redetect", text="Check Again", icon="FILE_REFRESH")
            lay.prop(rb, "ui_advanced", toggle=True, icon="PREFERENCES")
            return
        box = lay.box()
        row = box.row(align=True)
        row.label(text=profiles.LABEL.get(kind, "Model"), icon=_KIND_ICON.get(kind, "MESH_DATA"))
        row.prop(rb, "asset_kind", text="")
        row.operator("rb.redetect", text="", icon="FILE_REFRESH")
        if rb.asset_kind == "AUTO" and rb.detect_why:
            sub = box.column(align=True)
            sub.scale_y = 0.8
            sub.label(text=rb.detect_why[:64])
        col = box.column(align=True)
        for i, ln in enumerate(rb.profile_summary.split("\n")):
            if ln:
                col.label(text=ln, icon="CHECKMARK" if i else "MESH_GRID")
        row = box.row(align=True)
        row.prop(rb, "detail_level", expand=True)
        kind = rb.detected_kind if rb.asset_kind == "AUTO" else rb.asset_kind
        if kind in ("CHAR_RIG", "CHAR"):
            col.prop(rb, "head_replace")
        if kind == "CHAR":
            row = box.row(align=True)
            row.prop(rb, "auto_rig")
            if rb.auto_rig != "NONE" and rb.lowpoly is not None:
                box.operator("rb.add_rig", icon="ARMATURE_DATA")
        lay.prop(rb, "export_target", text="Export For")
        r = lay.row()
        r.scale_y = 2.0
        from . import jobs, ops
        many = ops.game_ready_targets(ctx)
        adding = rb.busy and jobs.running() and jobs.can_add() and rb.run_background
        r.enabled = not rb.busy or adding
        label = "Make Game-Ready"
        if len(many) > 1:
            label = ("Add %d Selected to the Queue" if adding else "Make %d Selected Game-Ready") % len(many)
        elif adding:
            label = "Add This Model to the Queue"
            r.enabled = rb.source is not None and not jobs.has_source(rb.source.name)
        r.operator("rb.game_ready", text=label, icon="PLAY")
        if rb.busy or rb.status:
            box = lay.box()
            bad = rb.status.startswith(("Could not", "Stopped:", "Failed", "Bake produced no", "Bake stopped"))
            box.label(text=rb.status or "", icon="TIME" if rb.busy else ("ERROR" if bad else "INFO"))
            if rb.busy:
                box.prop(rb, "progress", text="", slider=True)
                if jobs.running():
                    if rb.status_detail:
                        sub = box.row()
                        sub.enabled = False
                        sub.label(text=rb.status_detail[:70])
                    if len(jobs.JOBS) + len(jobs.DONE) > 1:
                        _job_lines(box, jobs)
                    box.operator("rb.cancel", text="Stop All" if len(jobs.JOBS) > 1 else "Stop", icon="CANCEL")
                else:
                    box.label(text="Esc cancels (after the current pass)")
            elif len(jobs.DONE) > 1:
                _job_lines(box, jobs)
            if not rb.busy and bad and not rb.status.startswith("Stopped:"):
                # something failed: make telling us about it a ten-second job
                row = box.row(align=True)
                row.operator("rb.copy_report", text="Copy Error Report", icon="COPYDOWN")
                if beta.FEEDBACK_URL:
                    row.operator("rb.open_url", text="Send Feedback", icon="URL").url = beta.FEEDBACK_URL
        if rb.lowpoly and not rb.busy and (rb.rep_retopo or rb.rep_dev):
            box = lay.box()
            box.label(text="Result: %s" % rb.lowpoly.name, icon="CHECKMARK")
            try:
                n = len(rb.lowpoly.data.polygons)
                tris = sum(len(p.vertices) - 2 for p in rb.lowpoly.data.polygons) if n < 200000 else n * 2
                box.label(text="%s faces (%s triangles)" % (format(n, ","), format(tris, ",")))
            except Exception:
                pass
            m = _DEV.search(rb.rep_dev or "")
            if m:
                box.label(text="Shape match: typically within %s%%, worst spot %s%%" % (m.group(2), m.group(1)))
            if rb.last_export and rb.rep_bake:
                row = box.row(align=True)
                row.label(text=rb.last_export.replace("\\", "/").split("/")[-1], icon="FILE")
                row.operator("rb.open_folder", text="", icon="FILE_FOLDER")
            if rig_mod.find_armature(rb.lowpoly):
                row = box.row(align=True)
                row.operator("rb.play_skin", text="Test Movement", icon="PLAY")
                row.operator("rb.stop_skin", text="Stop", icon="SNAP_FACE")
        st = beta.state()
        if st:
            box = lay.box()
            box.alert = st[2]
            box.label(text=st[0], icon="INFO" if st[2] else "FUND")
            if st[1]:
                box.label(text=st[1])
            row = box.row(align=True)
            if st[2] and beta.GET_URL:
                row.operator("rb.open_url", text="Get the Current Version", icon="URL").url = beta.GET_URL
            if beta.FEEDBACK_URL:
                row.operator("rb.open_url", text="Send Feedback", icon="URL").url = beta.FEEDBACK_URL
            row.operator("rb.copy_report", icon="COPYDOWN")
        lay.prop(rb, "ui_advanced", toggle=True, icon="PREFERENCES")


class _Sub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Retopo & Bake"
    bl_parent_id = "RB_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, ctx):
        return bool(ctx.scene.rb.ui_advanced)


class RB_PT_setup(_Sub, bpy.types.Panel):
    bl_label = "0  Names & Rig"
    bl_idname = "RB_PT_setup"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        col = lay.column(align=True)
        col.prop(rb, "lowpoly", text="Low-Poly")
        col.prop(rb, "asset_name", text="Name")
        col.prop(rb, "keep_previous")
        col.prop(rb, "auto_shading")
        col.prop(rb, "follow_active")
        col.prop(rb, "run_background")
        if rb.source:
            col.label(text="%s faces" % format(len(rb.source.data.polygons), ","), icon="MESH_DATA")
            arm = rig_mod.find_armature(rb.source)
            if arm:
                box = lay.box()
                box.label(text="Rigged: %s" % arm.name, icon="ARMATURE_DATA")
                box.prop(rb, "detail_aware")
                if rb.detail_aware:
                    row = box.row(align=True)
                    row.prop(rb, "detail_hand")
                    row.prop(rb, "detail_foot")
                    row.prop(rb, "detail_head")
                box.prop(rb, "transfer_rig")
                if rb.transfer_rig:
                    box.prop(rb, "rig_max_influences")
                    box.prop(rb, "rig_copy")
                if rb.lowpoly:
                    box.operator("rb.transfer_rig", icon="MOD_VERTEX_WEIGHT")
                    col2 = box.column(align=True)
                    col2.prop(rb, "skin_ghost")
                    row2 = col2.row(align=True)
                    row2.operator("rb.play_skin", icon="PLAY")
                    row2.operator("rb.stop_skin", icon="SNAP_FACE")
                    col2.operator("rb.test_skin", icon="POSE_HLT")


class RB_PT_retopo(_Sub, bpy.types.Panel):
    bl_label = "1  Retopo"
    bl_idname = "RB_PT_retopo"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        lay.prop(rb, "auto_optimize")
        if rb.auto_optimize:
            lay.prop(rb, "auto_quality")
        lay.prop(rb, "target_faces", text="Start Quads" if rb.auto_optimize else "Target Quads")
        lay.label(text=("starts near %s triangles; picks the smallest that keeps the shape" if rb.auto_optimize
                        else "about %s triangles") % format(rb.target_faces * 2, ","))
        row = lay.row(align=True)
        row.label(text="Symmetry")
        row.prop(rb, "sym_x", toggle=True)
        row.prop(rb, "sym_y", toggle=True)
        row.prop(rb, "sym_z", toggle=True)
        if rb.sym_x:
            lay.prop(rb, "sym_keep")
        lay.prop(rb, "engine")
        if rb.engine == "QUADWILD":
            lay.prop(rb, "engine_field")
        r = lay.row()
        r.enabled = not rb.busy
        r.operator("rb.retopo", icon="MOD_REMESH")
        if rb.rep_retopo:
            _lines(lay.box().column(align=True), rb.rep_retopo, "CHECKMARK")
        if rb.rep_dev:
            lay.operator("rb.measure", icon="DRIVER_DISTANCE")
            _lines(lay.box().column(align=True), "Deviation: " + rb.rep_dev, "SNAP_ON")


class _SubRetopo(_Sub):
    """The retopo settings, a handful to a group, each group folded away until it is wanted."""
    bl_parent_id = "RB_PT_retopo"


class RB_PT_r_flow(_SubRetopo, bpy.types.Panel):
    bl_label = "Edge Flow & Density"
    bl_idname = "RB_PT_r_flow"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        ib = lay
        ib.prop(rb, "pole_guard")
        ib.prop(rb, "keep_light")
        ib.prop(rb, "intent")
        if rb.intent:
            ib.prop(rb, "intent_strength")
            ib.prop(rb, "intent_deform")
            ib.prop(rb, "intent_humanoid")
            ib.prop(rb, "intent_loops")
            col = ib.column(align=True)
            col.operator("rb.intent_analyse", icon="VIEWZOOM")
            row = col.row(align=True)
            row.operator("rb.intent_paint", icon="BRUSH_DATA")
            row.operator("rb.intent_clear", icon="X")

class RB_PT_r_surface(_SubRetopo, bpy.types.Panel):
    bl_label = "Cloth & Thin Parts"
    bl_idname = "RB_PT_r_surface"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        sb = lay
        sb.prop(rb, "surface_outer")
        sb.prop(rb, "surface_thick")
        if rb.surface_thick:
            row = sb.row(align=True)
            row.prop(rb, "surface_mm")
            row.prop(rb, "surface_side", text="")
        col = sb.column(align=True)
        row = col.row(align=True)
        row.operator("rb.surface_paint", text="Paint Remove", icon="BRUSH_DATA").group = "RB_Remove"
        row.operator("rb.surface_paint", text="Paint Keep", icon="BRUSH_DATA").group = "RB_Keep"
        row = col.row(align=True)
        row.operator("rb.surface_mark", text="Selection = Remove", icon="X").group = "RB_Remove"
        row.operator("rb.surface_mark", text="Selection = Keep", icon="CHECKMARK").group = "RB_Keep"
        row = col.row(align=True)
        row.prop(rb, "surface_angle", text="Angle")
        row.operator("rb.surface_fill", text="Fill", icon="SELECT_EXTEND")
        row = col.row(align=True)
        row.operator("rb.surface_invert", icon="ARROW_LEFTRIGHT")
        row.operator("rb.surface_preview", icon="HIDE_OFF")
        row.operator("rb.surface_clear", icon="TRASH")

class RB_PT_r_gaps(_SubRetopo, bpy.types.Panel):
    bl_label = "Gaps, Limbs & Hidden Parts"
    bl_idname = "RB_PT_r_gaps"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        lay.prop(rb, "hidden_cull")
        lay.prop(rb, "spread_limbs")
        lay.prop(rb, "heal")
        if rb.heal:
            hb = lay.box()
            hb.prop(rb, "heal_scope")
            hb.prop(rb, "heal_gap")
            hb.prop(rb, "heal_voxel")
            hb.prop(rb, "heal_keep_apart")
            col = hb.column(align=True)
            col.operator("rb.heal_detect", icon="VIEWZOOM")
            col.operator("rb.heal_paint", icon="BRUSH_DATA")
            row = col.row(align=True)
            row.operator("rb.heal_preview", icon="HIDE_OFF")
            row.operator("rb.heal_clear", icon="X")

class RB_PT_r_fit(_SubRetopo, bpy.types.Panel):
    bl_label = "Fit to the Source"
    bl_idname = "RB_PT_r_fit"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        lay.prop(rb, "wrap_source")
        if rb.wrap_source:
            wb = lay.box()
            wb.prop(rb, "wrap_factor")
            wb.prop(rb, "wrap_max_pct")
            if rb.sym_x:
                wb.prop(rb, "wrap_symmetric")
        col = lay.column(align=True)
        col.prop(rb, "preserve_sharp")
        col.prop(rb, "preserve_boundary")

class RB_PT_r_clean(_SubRetopo, bpy.types.Panel):
    bl_label = "Pre-clean"
    bl_idname = "RB_PT_r_clean"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        box = lay
        box.prop(rb, "weld_dist")
        box.prop(rb, "fill_holes")
        box.prop(rb, "min_island_pct")

class RB_PT_uv(_Sub, bpy.types.Panel):
    bl_label = "2  UV"
    bl_idname = "RB_PT_uv"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        col = lay.column(align=True)
        col.prop(rb, "seam_angle")
        col.prop(rb, "min_uv_island_pct")
        col.prop(rb, "respect_user_seams")
        col.prop(rb, "hide_seams")
        if rb.hide_seams:
            col.prop(rb, "front_axis")
        col.prop(rb, "split_islands")
        col.prop(rb, "mirror_seams")
        col.prop(rb, "uv_engine")
        col.prop(rb, "uv_margin_px")
        if rb.uv_engine == "TIGHT":
            col.prop(rb, "uv_pack_res")
        r = lay.row()
        r.enabled = not rb.busy
        r.operator("rb.uv", icon="UV")
        if rb.rep_uv:
            _lines(lay.box().column(align=True), rb.rep_uv, "CHECKMARK")


class RB_PT_bake(_Sub, bpy.types.Panel):
    bl_label = "3  Bake"
    bl_idname = "RB_PT_bake"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        lay.prop(rb, "res")
        lay.prop(rb, "bake_margin_px")
        box = lay.box()
        g = box.grid_flow(columns=2, align=True)
        for p in ("pass_base", "pass_normal", "pass_ao", "pass_roughness", "pass_metallic", "pass_thickness",
                  "pass_id", "pass_curvature"):
            g.prop(rb, p)
        col = lay.column(align=True)
        col.prop(rb, "samples_geo")
        col.prop(rb, "samples_ao")
        col.prop(rb, "device")
        lay.prop(rb, "outdir")
        r = lay.row()
        r.scale_y = 1.3
        r.enabled = not rb.busy
        r.operator("rb.bake", text="Bake / Re-bake", icon="RENDER_STILL")
        if rb.rep_bake:
            _lines(lay.box().column(align=True), rb.rep_bake)


class RB_PT_export(_Sub, bpy.types.Panel):
    bl_label = "4  Material & Export"
    bl_idname = "RB_PT_export"

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        lay.prop(rb, "jpeg_base")
        if rb.jpeg_base:
            lay.prop(rb, "jpeg_quality")
        lay.prop(rb, "export_target")
        if rb.export_target == "GENERIC":
            lay.prop(rb, "export_format")
        else:
            from .core import export as _ex
            lay.label(text=_ex.TARGETS[rb.export_target][1][:60] + ("..." if len(_ex.TARGETS[rb.export_target][1]) > 60 else ""), icon="INFO")
        lay.prop(rb, "auto_export")
        row = lay.row(align=True)
        row.operator("rb.material", icon="MATERIAL")
        row.operator("rb.export", icon="EXPORT")
        if rb.last_export:
            lay.label(text=rb.last_export.replace("\\", "/").split("/")[-1], icon="FILE")


class RB_PT_rig(bpy.types.Panel):
    bl_label = "Attach & Clothing"
    bl_idname = "RB_PT_rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Retopo & Bake"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, ctx):                      # a specialist tool: out of the way until Advanced is switched on
        return bool(ctx.scene.rb.ui_advanced)

    def draw(self, ctx):
        lay, rb = self.layout, ctx.scene.rb
        col = lay.column(align=True)
        col.prop(rb, "rig_armature")
        if rb.rig_armature:
            row = col.row(align=True)
            row.prop_search(rb, "rig_bone", rb.rig_armature.data, "bones", text="Bone")
            row.operator("rb.pick_bone", text="", icon="EYEDROPPER")
        col.prop(rb, "rig_mode", text="")
        n = len([o for o in ctx.selected_objects if o != rb.rig_armature and o.type != "ARMATURE"])
        lay.label(text="%d selected object(s)" % n, icon="RESTRICT_SELECT_OFF")
        r = lay.row()
        r.scale_y = 1.3
        r.operator("rb.attach_bone", icon="BONE_DATA")
        box = lay.box()
        box.label(text="Fit Clothing to Rig", icon="MOD_CLOTH")
        box.prop(rb, "garment_body")
        row = box.row(align=True)
        row.operator("rb.garment_place", icon="CON_SIZELIKE")
        row.prop(rb, "garment_bend", text="", icon="MOD_SIMPLEDEFORM")
        box.prop(rb, "garment_skirt", text="")
        if rb.garment_skirt != "OFF":
            box.prop(rb, "garment_leg_pull")
        box.prop(rb, "garment_smooth")
        col = box.column(align=True)
        col.label(text="Parts that follow one bone (uses Bone above):")
        row = col.row(align=True)
        row.prop(rb, "garment_follow_amount")
        row.operator("rb.garment_follow", icon="BONE_DATA")
        col.operator("rb.garment_follow_clear", icon="X")
        r = box.row()
        r.scale_y = 1.3
        r.operator("rb.garment_fit", icon="MOD_ARMATURE")


_classes = (RB_PT_main, RB_PT_setup, RB_PT_retopo, RB_PT_r_flow, RB_PT_r_surface, RB_PT_r_gaps, RB_PT_r_fit, RB_PT_r_clean, RB_PT_uv, RB_PT_bake, RB_PT_export, RB_PT_rig)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
