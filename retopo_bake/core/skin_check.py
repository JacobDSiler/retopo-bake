"""Deformation check: pose the rig through stress poses and measure how far the skinned low-poly
drifts from the skinned high-poly. Rest pose is always restored."""
import re
import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from . import config


def _bones(arm, pat):
    r = re.compile(pat, re.I)
    return [b for b in arm.pose.bones if r.search(b.name)]


def _world_rot(arm, pb, axis, deg):
    """Pose-bone local quaternion that rotates the bone by ``deg`` about a world axis."""
    R = Quaternion(Vector(axis), np.radians(deg)).to_matrix().to_4x4()
    bw = (arm.matrix_world @ pb.bone.matrix_local).to_3x3()           # bone rest frame in world
    M = bw.inverted() @ R.to_3x3() @ bw
    return M.to_quaternion()


# Bones that follow a limb instead of driving it: turning one as if it were the limb doubles the bend half way down
# and crumples the mesh (calf_twist, thigh_twist, CalfTwist01, KneeShareBone...).
_HELPER = re.compile(r"twist|roll|share|corrective|helper|adjust|(^|[._\-])(ik|pole)($|[._\-])", re.I)
_SIDE = {"l": r"(^|[._\-])(l|left)($|[._\-])|left", "r": r"(^|[._\-])(r|right)($|[._\-])|right"}


def stress_poses(arm):
    """(name, [(pose_bone, axis, degrees), ...]) in world axes (character faces -Y, Z up).

    Limbs bend about fixed world axes, which suits any T- or A-pose. Fingers do not: which way is "towards the palm"
    depends on how the hand is turned, so it is worked out from the hand itself (see _finger_ops). Helper bones are
    left alone, and a head turn or spine bend is shared out over however many neck or spine bones the rig has."""
    mw = arm.matrix_world

    def pick(pat, s=None, helpers=False):
        r = re.compile(pat, re.I)
        out = [b for b in arm.pose.bones if r.search(b.name) and (helpers or not _HELPER.search(b.name))]
        return [b for b in out if s is None or re.search(_SIDE[s], b.name, re.I)]

    arms_down, elbows, knees, thighs, fingers = [], [], [], [], []
    for s, sign in (("l", 1), ("r", -1)):
        arms_down += [(b, (0, 1, 0), sign * 65) for b in pick(r"upperarm|upper_arm|shoulder_?arm|(^|[._\-])arm", s)]
        elbows += [(b, (0, 0, 1), sign * -100) for b in pick(r"lowerarm|forearm|lower_arm", s)]
        knees += [(b, (1, 0, 0), 95) for b in pick(r"calf|shin|lowerleg|lower_leg", s)]
        thighs += [(b, (1, 0, 0), -70) for b in pick(r"thigh|upperleg|upper_leg|upleg", s)]
        fingers += _finger_ops(mw, pick(r"index|middle|mid\d|ring|pinky|thumb", s), sign)
    # CC / AccuRIG call the real neck bones NeckTwist01/02, so helpers are allowed for the neck
    necks = [b for b in pick(r"(^|[._\-])head$|neck", helpers=True) if not re.search(r"share|roll", b.name, re.I)]
    spines = pick(r"spine|waist|chest")
    head = [(b, (0, 0, 1), 55.0 / len(necks)) for b in necks]
    spine = [(b, (1, 0, 0), -35.0 / len(spines)) for b in spines]
    out = []
    for name, ops in (("arms down", arms_down), ("elbows bent", elbows), ("hips flexed", thighs),
                      ("knees bent", knees), ("fingers curled", fingers), ("head turn", head),
                      ("spine bend", spine)):
        if ops:
            out.append((name, ops))
    return out


def _finger_ops(mw, bones, sign):
    """Curl each finger bone towards the palm, whichever way the hand is turned.

    The back of the hand is found from the hand itself: the direction the fingers point, crossed with the line from
    the index knuckle to the pinky knuckle (mirrored for the right hand). Each bone then turns about the axis that
    carries it away from the back of the hand. Bone tails are not trusted (imported rigs often have nonsense
    tails): a bone's direction is from its own head to its child's head."""
    bones = [b for b in bones if not re.search(r"toe|meta", b.name, re.I)]
    if not bones:
        return []
    head = lambda b: mw @ b.bone.head_local
    chosen = set(bones)

    def direction(b):
        kids = [c for c in b.children if c in chosen]
        if kids:
            d = head(kids[0]) - head(b)
        elif b.parent in chosen:
            d = head(b) - head(b.parent)
        else:
            d = Vector((sign, 0, 0))
        return d.normalized() if d.length > 1e-6 else Vector((sign, 0, 0))

    roots = [b for b in bones if b.parent not in chosen]
    find = lambda pat: next((b for b in roots if re.search(pat, b.name, re.I)), None)
    index, pinky = find("index"), find("pinky") or find("ring")
    long_roots = [b for b in roots if not re.search("thumb", b.name, re.I)]
    back = None
    if index and pinky and long_roots:
        D = sum((direction(b) for b in long_roots), Vector()).normalized()
        across = head(pinky) - head(index)
        back = D.cross(across) * sign
        back = back.normalized() if back.length > 1e-6 else None
    ops = []
    for b in bones:
        d = direction(b)
        axis = back.cross(d) if back is not None else Vector((0, sign, 0))
        if axis.length < 1e-6:
            continue
        ops.append((b, tuple(axis.normalized()), 30.0 if re.search("thumb", b.name, re.I) else 60.0))
    return ops


def _eval_world(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        mw = ev.matrix_world
        V = [tuple(mw @ v.co) for v in me.vertices]
        F = [tuple(p.vertices) for p in me.polygons]
    finally:
        ev.to_mesh_clear()
    return V, F


def check(src, low, arm, log=config.log):
    """Returns {"poses": [{name, mean, p95, max, worst_bone}], "rest_mean"}; distances in metres."""
    from . import rig as _rig
    other = _rig.find_armature(src)
    other = other if other is not None and other != arm else None
    saved_o = ({pb.name: (pb.rotation_mode, pb.rotation_quaternion.copy(), pb.location.copy()) for pb in other.pose.bones}
               if other else {})
    saved = {pb.name: (pb.rotation_mode, pb.rotation_quaternion.copy(), pb.location.copy()) for pb in arm.pose.bones}
    pos_prev = arm.data.pose_position
    arm.data.pose_position = "POSE"
    # dominant bone per low vertex, for the per-region report
    bone_of = {}
    names = {vg.index: vg.name for vg in low.vertex_groups}
    for v in low.data.vertices:
        if v.groups:
            g = max(v.groups, key=lambda x: x.weight)
            bone_of[v.index] = names.get(g.group, "?")

    def measure():
        bpy.context.view_layer.update()
        SV, SF = _eval_world(src)
        LV, LF = _eval_world(low)
        t = BVHTree.FromPolygons(SV, [tuple(int(i) for i in f) for f in SF])
        d = np.array([t.find_nearest(Vector(p))[3] for p in LV])
        return d, np.array(LV)

    res = {"poses": []}
    try:
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
        d0, L0 = measure()
        res["rest_mean"] = float(d0.mean())
        for name, ops in stress_poses(arm):
            for pb in arm.pose.bones:
                pb.rotation_quaternion = (1, 0, 0, 0)
            for pb, axis, deg in ops:
                pb.rotation_quaternion = _world_rot(arm, pb, axis, deg)
            if other is not None:                      # source on its own armature: same pose
                for pb in other.pose.bones:
                    pb.rotation_mode = "QUATERNION"
                    q = arm.pose.bones.get(pb.name)
                    pb.rotation_quaternion = q.rotation_quaternion if q else (1, 0, 0, 0)
            d, L1 = measure()
            moved = np.linalg.norm(L1 - L0, axis=1)
            excess = np.maximum(d - d0, 0.0)
            bones = {}
            for i, e in enumerate(excess):
                bones.setdefault(bone_of.get(i, "?"), []).append(e)
            worst = max(bones.items(), key=lambda kv: np.mean(kv[1]) if len(kv[1]) > 3 else 0)
            rec = {"name": name, "moved_max": float(moved.max()), "moved_n": int((moved > 0.01).sum()), "mean": float(excess.mean()), "p95": float(np.percentile(excess, 95)),
                   "max": float(excess.max()), "worst_bone": worst[0], "worst_bone_mean": float(np.mean(worst[1]))}
            res["poses"].append(rec)
            log("skin: %-15s moves %d verts up to %.0f mm | extra drift mean %.2f p95 %.2f max %.2f mm (worst bone %s %.2f mm)" % (
                name, rec["moved_n"], 1000 * rec["moved_max"], 1000 * rec["mean"], 1000 * rec["p95"], 1000 * rec["max"], worst[0], 1000 * rec["worst_bone_mean"]))
    finally:
        for pb in arm.pose.bones:
            m, q, loc = saved[pb.name]
            pb.rotation_mode = m
            pb.rotation_quaternion = q
            pb.location = loc
        arm.data.pose_position = pos_prev
        if other:
            for pb in other.pose.bones:
                if pb.name in saved_o:
                    m, q, loc = saved_o[pb.name]
                    pb.rotation_mode = m
                    pb.rotation_quaternion = q
                    pb.location = loc
        bpy.context.view_layer.update()
    return res


# ------------------------------------------------------------------ animated demo
ACTION = "RB_DeformTest"
HOLD, EASE = 8, 22          # frames: hold at the extreme, ease in/out


def _measure_pair(src, low):
    """Distance of every low vertex to the current (posed) source surface, plus the low vertices."""
    bpy.context.view_layer.update()
    SV, SF = _eval_world(src)
    LV, LF = _eval_world(low)
    t = BVHTree.FromPolygons(SV, [tuple(int(i) for i in f) for f in SF])
    return np.array([t.find_nearest(Vector(p))[3] for p in LV]), np.array(LV)


def _arms_for(src, low, arm):
    from . import rig as _rig
    other = _rig.find_armature(src)
    arms = [arm]
    if other is not None and other != arm:
        arms.append(other)
    return arms


def build_animation(src, low, arm, ghost_source=True, log=config.log):
    """Keyframe the rig through every stress pose (rest -> extreme -> hold -> rest), on every armature
    that deforms the source or the low-poly, and set the scene range to match. Returns (first, last)."""
    sc = bpy.context.scene
    arms = _arms_for(src, low, arm)
    poses = stress_poses(arm)
    if not poses:
        raise RuntimeError("No known bones to pose on this rig")
    clear_animation(arm, src, low, quiet=True)
    state = {"frame": [sc.frame_start, sc.frame_end, sc.frame_current], "src_display": src.display_type,
             "arms": {}}
    for a in arms:
        a.animation_data_create()
        state["arms"][a.name] = {
            "action": a.animation_data.action.name if a.animation_data.action else "",
            "pose": {pb.name: (pb.rotation_mode, tuple(pb.rotation_quaternion), tuple(pb.location)) for pb in a.pose.bones}}
        a.animation_data.action = None
        a.data.pose_position = "POSE"
        for pb in a.pose.bones:
            pb.rotation_mode = "QUATERNION"
    frame = 1
    names = [n for n, _ in poses]
    plan = []
    for name, ops in poses:
        plan.append((name, ops, frame))
        frame += 2 * EASE + HOLD
    # finale: everything at once
    allops = [o for _, ops in poses for o in ops if o[0].name not in ("head", "neck_01")]
    plan.append(("everything", allops, frame))
    last = frame + 2 * EASE + HOLD
    for a in arms:
        act = bpy.data.actions.new(ACTION)
        a.animation_data.action = act
        for pb in a.pose.bones:
            pb.rotation_quaternion = (1, 0, 0, 0)
        # key every bone that any pose touches at frame 1 (rest) so nothing drifts between poses
        touched = {o[0].name for _, ops in poses for o in ops}
        def key_all(f, active):
            for bn in touched:
                pb = a.pose.bones.get(bn)
                if pb is None:
                    continue
                pb.rotation_quaternion = active.get(bn, (1, 0, 0, 0))
                pb.keyframe_insert("rotation_quaternion", frame=f)
        key_all(1, {})
        for name, ops, f0 in plan:
            peak = {}
            for pb, axis, deg in ops:
                peak[pb.name] = tuple(_world_rot(arm, arm.pose.bones[pb.name], axis, deg))
            key_all(f0, {})
            key_all(f0 + EASE, peak)
            key_all(f0 + EASE + HOLD, peak)
            key_all(f0 + 2 * EASE + HOLD, {})
    for a in arms:
        for pb in a.pose.bones:
            pb.rotation_quaternion = (1, 0, 0, 0)
    sc.frame_start, sc.frame_end, sc.frame_current = 1, last, 1
    if ghost_source and src != low:
        src.display_type = "WIRE"
    arm["rb_skin_test"] = repr(state)
    arm["rb_skin_plan"] = repr([(n, f) for n, _, f in plan])
    bpy.context.view_layer.update()
    log("skin: demo animation %d frames, poses: %s" % (last, ", ".join(names + ["everything"])))
    return 1, last


def peak_frames(arm):
    import ast
    plan = ast.literal_eval(arm.get("rb_skin_plan", "[]"))
    return [(n, f + EASE + HOLD // 2) for n, f in plan]


def clear_animation(arm, src=None, low=None, quiet=False, log=config.log):
    """Remove the demo animation and put the rig, frame range and source display back."""
    import ast
    raw = arm.get("rb_skin_test") if arm else None
    if not raw:
        return False
    st = ast.literal_eval(raw)
    sc = bpy.context.scene
    from . import rig as _rig
    arms = [arm] + [bpy.data.objects[n] for n in st["arms"] if n != arm.name and n in bpy.data.objects]
    for a in arms:
        if a.animation_data:
            old = a.animation_data.action
            a.animation_data.action = None
            if old and old.name.startswith(ACTION):
                bpy.data.actions.remove(old)
            prev = st["arms"][a.name]["action"]
            if prev and prev in bpy.data.actions:
                a.animation_data.action = bpy.data.actions[prev]
        for pb in a.pose.bones:
            rec = st["arms"][a.name]["pose"].get(pb.name)
            if rec:
                pb.rotation_mode, pb.rotation_quaternion, pb.location = rec[0], rec[1], rec[2]
    sc.frame_start, sc.frame_end, sc.frame_current = st["frame"]
    if src is not None:
        src.display_type = st["src_display"]
    for k in ("rb_skin_test", "rb_skin_plan"):
        if k in arm:
            del arm[k]
    bpy.context.view_layer.update()
    if not quiet:
        log("skin: demo removed, rest pose restored")
    return True
