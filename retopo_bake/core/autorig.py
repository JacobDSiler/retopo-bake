"""A body rig for a character that has none: a humanoid skeleton fitted to the mesh, named for where it is going
(Unreal, Mixamo-style, or plain Blender), and the mesh skinned to it.

The joints are measured on the mesh wherever it can be measured - the hands, the line of each arm, the knees and
ankles when the legs are separate, how far forward each part of the body sits - and placed by standard human
proportions where it cannot (hips, and the legs under a long skirt). Skinning is Blender's own automatic weights,
with distance-based weights as a fallback when those cannot solve.

What it is: a clean body rig (spine, neck, head, clavicles, arms, hands, legs, feet, toes) for a standing figure
in a T- or A-pose. What it is not (yet): fingers, a face, twist bones or IK controls.
"""
import math

import bpy
import numpy as np
from mathutils import Vector

from . import config

# bone, parent, head landmark, tail landmark, side (0 centre, +1 the character's left, -1 right)
BONES = [
    ("pelvis", None, "pelvis", "spine1", 0),
    ("spine1", "pelvis", "spine1", "spine2", 0),
    ("spine2", "spine1", "spine2", "spine3", 0),
    ("spine3", "spine2", "spine3", "neck", 0),
    ("neck", "spine3", "neck", "head", 0),
    ("head", "neck", "head", "head_top", 0),
]
for _s, _sg in (("L", 1), ("R", -1)):
    BONES += [
        ("clavicle." + _s, "spine3", "clav." + _s, "shoulder." + _s, _sg),
        ("upperarm." + _s, "clavicle." + _s, "shoulder." + _s, "elbow." + _s, _sg),
        ("forearm." + _s, "upperarm." + _s, "elbow." + _s, "wrist." + _s, _sg),
        ("hand." + _s, "forearm." + _s, "wrist." + _s, "hand_end." + _s, _sg),
        ("thigh." + _s, "pelvis", "hip." + _s, "knee." + _s, _sg),
        ("shin." + _s, "thigh." + _s, "knee." + _s, "ankle." + _s, _sg),
        ("foot." + _s, "shin." + _s, "ankle." + _s, "ball." + _s, _sg),
        ("toe." + _s, "foot." + _s, "ball." + _s, "toe_end." + _s, _sg),
    ]

_UE = dict(pelvis="pelvis", spine1="spine_01", spine2="spine_02", spine3="spine_03", neck="neck_01", head="head",
           clavicle="clavicle", upperarm="upperarm", forearm="lowerarm", hand="hand", thigh="thigh", shin="calf",
           foot="foot", toe="ball")
_MIX = dict(pelvis="Hips", spine1="Spine", spine2="Spine1", spine3="Spine2", neck="Neck", head="Head",
            clavicle="Shoulder", upperarm="Arm", forearm="ForeArm", hand="Hand", thigh="UpLeg", shin="Leg",
            foot="Foot", toe="ToeBase")
_GEN = dict(pelvis="hips", spine1="spine", spine2="chest", spine3="upper_chest", neck="neck", head="head",
            clavicle="shoulder", upperarm="upper_arm", forearm="forearm", hand="hand", thigh="thigh", shin="shin",
            foot="foot", toe="toe")

KINDS = [
    ("NONE", "No Rig", "Leave the result without a skeleton"),
    ("UNREAL", "Unreal (Mannequin names)", "Body skeleton with the UE5 Mannequin's bone names (pelvis, spine_01, "
     "upperarm_l, calf_r...) under a root bone, so it retargets to Manny / Quinn animations"),
    ("MIXAMO", "Mixamo names", "Body skeleton with Mixamo's bone names (mixamorig:Hips, LeftArm, RightUpLeg...) "
     "for Mixamo animations and tools that expect them"),
    ("GENERIC", "Blender (.L / .R names)", "Body skeleton with plain Blender names (upper_arm.L, shin.R...) under a "
     "root bone, ready for Blender's mirror tools and for building controls on"),
]


def bone_name(kind, key):
    """The name bone ``key`` ('upperarm.L', 'pelvis'...) carries in a rig of this kind."""
    base, _, side = key.partition(".")
    if kind == "UNREAL":
        return _UE[base] + ("_" + side.lower() if side else "")
    if kind == "MIXAMO":
        return "mixamorig:" + ({"L": "Left", "R": "Right"}.get(side, "")) + _MIX[base]
    return _GEN[base] + ("." + side if side else "")


class RigError(RuntimeError):
    pass


def _centroid(P, fallback):
    return P.mean(0) if len(P) >= 6 else np.asarray(fallback, float)


def landmarks(V):
    """Joint positions for a standing figure. V: (n,3) world vertices, Z up, the character facing -Y (how glTF
    and FBX characters arrive in Blender). Returns ({name: xyz}, notes)."""
    V = np.asarray(V, float)
    notes = []
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    H = z1 - z0
    if H <= 1e-6:
        raise RigError("the model has no height")
    torso = V[(V[:, 2] > z0 + 0.50 * H) & (V[:, 2] < z0 + 0.70 * H)]
    cx = float(np.median(torso[:, 0])) if len(torso) > 20 else float(np.median(V[:, 0]))
    X = V[:, 0] - cx
    lm = {}

    def core_y(z, half=0.10):
        m = (np.abs(V[:, 2] - z) < 0.012 * H) & (np.abs(X) < half * H)
        P = V[m]
        return 0.5 * (float(P[:, 1].min()) + float(P[:, 1].max())) if len(P) >= 6 else float(np.median(V[:, 1]))

    z_sh = z0 + 0.815 * H
    for name, zf in (("pelvis", 0.530), ("spine1", 0.600), ("spine2", 0.680), ("spine3", 0.755)):
        z = z0 + zf * H
        lm[name] = (cx, core_y(z), z)
    z_neck = z0 + 0.850 * H
    z_head = z1 - 0.130 * H
    lm["neck"] = (cx, core_y(z_neck, 0.05), z_neck)
    lm["head"] = (cx, core_y(z_head, 0.06), z_head)
    lm["head_top"] = (cx, lm["head"][1], z1)

    legs_apart = None
    for s, sg in (("L", 1.0), ("R", -1.0)):
        side = sg * X > 0
        # ---- arm: from the shoulder to the fingertip, joints set on the limb's own centre line
        arm = side & (sg * X > 0.115 * H) & (V[:, 2] > z0 + 0.35 * H)
        if arm.sum() < 20:
            raise RigError("could not find the %s arm. The character needs to stand with its arms away from the "
                           "body (a T-pose or an A-pose)" % ("left" if sg > 0 else "right"))
        A = V[arm]
        tip = A[np.argmax(np.abs(A[:, 0] - cx) + 0.35 * (z_sh - A[:, 2]).clip(0))]       # farthest out (and down)
        reach = abs(tip[0] - cx)
        if reach < 0.20 * H:
            raise RigError("the arms are too close to the body to tell them from it. The character needs to stand "
                           "with its arms away from the body (a T-pose or an A-pose)")
        sh = np.array([cx + sg * 0.105 * H, core_y(z_sh, 0.16), z_sh])
        sh[1] = _centroid(A[np.abs(A[:, 0] - (cx + sg * 0.14 * H)) < 0.02 * H], sh)[1]

        def on_arm(f, r=0.05):
            p = sh + f * (tip - sh)
            near = A[np.linalg.norm(A - p, axis=1) < r * H]
            c = _centroid(near, p)
            ax = (tip - sh) / np.linalg.norm(tip - sh)
            return p + (c - p) - ax * np.dot(c - p, ax)        # centre the joint in the limb, keep it at f

        lm["clav." + s] = (cx + sg * 0.022 * H, sh[1], z_sh - 0.012 * H)
        lm["shoulder." + s] = tuple(sh)
        lm["elbow." + s] = tuple(on_arm(0.42))
        lm["wrist." + s] = tuple(on_arm(0.76, 0.04))
        w = np.array(lm["wrist." + s])
        lm["hand_end." + s] = tuple(w + (tip - sh) / np.linalg.norm(tip - sh) * np.linalg.norm(tip - w))

        # ---- leg: measured when the legs are separate, by proportion under a skirt or a long coat
        zk, za = z0 + 0.285 * H, z0 + 0.048 * H
        band = (np.abs(V[:, 2] - zk) < 0.02 * H)
        apart = not np.any(band & (np.abs(X) < 0.012 * H)) and (band & side).sum() >= 6
        legs_apart = apart if legs_apart is None else (legs_apart and apart)
        hip_x = 0.052 * H
        kn = np.array([cx + sg * hip_x, core_y(zk, 0.2), zk])
        an = np.array([cx + sg * hip_x, kn[1], za])
        if apart:
            kn[:2] = _centroid(V[band & side], kn)[:2]
            ab = (np.abs(V[:, 2] - (z0 + 0.075 * H)) < 0.015 * H) & side       # just above the foot
            an[:2] = _centroid(V[ab], an)[:2]
            up = (np.abs(V[:, 2] - (z0 + 0.43 * H)) < 0.015 * H) & side & (sg * X > 0.012 * H)
            if up.sum() >= 6:                                  # the hip sits above the thigh's own centre line
                hip_x = float(np.clip(abs(V[up][:, 0].mean() - cx), 0.04 * H, 0.075 * H))
        else:
            # under a skirt the knees cannot be seen, but the feet usually can: stand the leg over its own foot
            ab = (np.abs(V[:, 2] - (z0 + 0.075 * H)) < 0.015 * H)
            if not np.any(ab & (np.abs(X) < 0.012 * H)) and (ab & side).sum() >= 6:
                an[:2] = _centroid(V[ab & side], an)[:2]
                hip_x = float(np.clip(0.5 * (hip_x + abs(an[0] - cx)), 0.04 * H, 0.075 * H))
                kn[0] = cx + sg * 0.5 * (hip_x + abs(an[0] - cx))
                kn[1] = 0.5 * (lm["pelvis"][1] + an[1])
        hip = np.array([cx + sg * hip_x, lm["pelvis"][1], z0 + 0.515 * H])
        lm["hip." + s], lm["knee." + s], lm["ankle." + s] = tuple(hip), tuple(kn), tuple(an)
        # a knee must bend forward: keep it a touch in front of the hip-ankle line
        mid_y = hip[1] + (an[1] - hip[1]) * ((hip[2] - zk) / max(hip[2] - za, 1e-6))
        if kn[1] > mid_y - 0.004 * H:
            kn[1] = mid_y - 0.004 * H
            lm["knee." + s] = tuple(kn)
        foot = side & (V[:, 2] < z0 + 0.035 * H) & (np.abs(X - sg * abs(an[0] - cx)) < 0.07 * H)
        toe_y = float(V[foot][:, 1].min()) if foot.sum() >= 6 else an[1] - 0.14 * H
        toe_y = min(toe_y, an[1] - 0.05 * H)
        lm["ball." + s] = (an[0], an[1] + 0.66 * (toe_y - an[1]), z0 + 0.012 * H)
        lm["toe_end." + s] = (an[0], toe_y, z0 + 0.012 * H)
    if not legs_apart:
        notes.append("the legs are hidden (a skirt or coat): leg joints placed by standard proportions")
    # left and right the same when the body is: one side's measuring noise must not skew the skeleton
    for a in ("clav", "shoulder", "elbow", "wrist", "hand_end", "hip", "knee", "ankle", "ball", "toe_end"):
        L, R = np.array(lm[a + ".L"]), np.array(lm[a + ".R"])
        Rm = np.array([2 * cx - R[0], R[1], R[2]])
        if np.linalg.norm(L - Rm) < 0.03 * H:
            m = 0.5 * (L + Rm)
            lm[a + ".L"], lm[a + ".R"] = tuple(m), (2 * cx - m[0], m[1], m[2])
    return lm, notes


def _distance_weights(V, heads, tails, k=4, side=None, cx=0.0):
    """Fallback skinning: every vertex follows the bones it is nearest to, blending smoothly between them. A left
    limb's bones never pull on the right half of the body (and the reverse), so the legs do not stick together."""
    n, nb = len(V), len(heads)
    D = np.empty((n, nb))
    for b in range(nb):
        a, c = heads[b], tails[b]
        ab = c - a
        t = np.clip(((V - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        D[:, b] = np.linalg.norm(V - (a + t[:, None] * ab), axis=1)
        if side is not None and side[b]:
            D[:, b] = np.where(side[b] * (V[:, 0] - cx) < 0, D[:, b] * 6.0 + 1e-3, D[:, b])
    idx = np.argsort(D, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, axis=1)
    w = 1.0 / (d + 1e-6) ** 4
    w /= w.sum(1, keepdims=True)
    return idx, w


def build(low, kind="UNREAL", name=None, max_influences=4, log=config.log):
    """Fit a skeleton to ``low`` (a standing figure, Z up, facing -Y), create the armature and skin the mesh to
    it. Returns a report dict: armature (object name), bones, method ('automatic weights' or 'distance'), notes.
    Raises RigError with a plain reason when the figure cannot be rigged."""
    if kind not in ("UNREAL", "MIXAMO", "GENERIC"):
        raise RigError("unknown rig type %r" % kind)
    max_influences = max_influences if max_influences and max_influences > 0 else 4
    me = low.data
    mw = np.array(low.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    V = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    lm, notes = landmarks(V)

    sc = bpy.context.scene
    ad = bpy.data.armatures.new((name or low.name + "_rig"))
    arm = bpy.data.objects.new(ad.name, ad)
    for c in (low.users_collection or [sc.collection]):
        c.objects.link(arm)
    vl = bpy.context.view_layer
    try:
        with bpy.context.temp_override(active_object=arm, object=arm, selected_objects=[arm], selected_editable_objects=[arm]):
            vl.objects.active = arm
            bpy.ops.object.mode_set(mode="EDIT")
            eb = ad.edit_bones
            made = {}
            if kind != "MIXAMO":
                root = eb.new("root")
                floor = float(V[:, 2].min())
                root.head, root.tail = (lm["pelvis"][0], lm["pelvis"][1], floor), (lm["pelvis"][0], lm["pelvis"][1] + 0.1 * (V[:, 2].max() - floor), floor)
                root.use_deform = False
                made[None] = root
            for key, par, h, t, _sg in BONES:
                b = eb.new(bone_name(kind, key))
                b.head, b.tail = Vector(lm[h]), Vector(lm[t])
                if (b.tail - b.head).length < 1e-5:
                    b.tail = b.head + Vector((0, 0, 0.01))
                b.parent = made.get(par)
                # the chains are joined where one bone ends exactly on the next one's start
                b.use_connect = bool(par) and (Vector(lm[h]) - made[par].tail).length < 1e-6
                made[key] = b
            for b in eb:
                b.select = b.select_head = b.select_tail = True
            try:
                bpy.ops.armature.calculate_roll(type="GLOBAL_NEG_Y")      # every bone's front faces the character's front
            except Exception:
                pass
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception as e:
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        bpy.data.objects.remove(arm)
        raise RigError("could not build the skeleton: %s" % e)

    deform = [bone_name(kind, b[0]) for b in BONES]
    for m in [m for m in low.modifiers if m.type == "ARMATURE"]:
        low.modifiers.remove(m)
    for g in [g for g in low.vertex_groups if g.name in deform]:
        low.vertex_groups.remove(g)
    method = "automatic weights"
    try:
        with bpy.context.temp_override(active_object=arm, object=arm, selected_objects=[low, arm], selected_editable_objects=[low, arm]):
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as e:
        log("rig: automatic weights could not run (%s)" % e)
    have = {g.index for g in low.vertex_groups if g.name in deform}
    unweighted = sum(1 for v in me.vertices if not any(g.group in have and g.weight > 0 for g in v.groups))
    if have and 0 < unweighted <= 0.3 * len(me.vertices):
        # loose parts the solver could not reach (buttons, a belt buckle, an eye): each takes the weights of the
        # skin right next to it, so it rides along instead of being left behind
        from mathutils.kdtree import KDTree
        ok = np.array([any(g.group in have and g.weight > 0 for g in v.groups) for v in me.vertices])
        done = np.nonzero(ok)[0]
        kd = KDTree(len(done))
        for i in done:
            kd.insert(me.vertices[int(i)].co, int(i))
        kd.balance()
        # a loose part moves as one piece: all of it takes the weights of the skin nearest its middle
        par = list(range(len(me.vertices)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for e in me.edges:
            a_, b_ = e.vertices
            if not ok[a_] and not ok[b_]:
                par[find(a_)] = find(b_)
        parts = {}
        for i in np.nonzero(~ok)[0]:
            parts.setdefault(find(int(i)), []).append(int(i))
        for vs in parts.values():
            mid = Vector(np.mean([me.vertices[i].co for i in vs], axis=0))
            j = kd.find(mid)[1]
            for g in me.vertices[j].groups:
                if g.group in have and g.weight > 0:
                    low.vertex_groups[g.group].add(vs, g.weight, "REPLACE")
        log("rig: %d vertices on loose parts follow the skin next to them" % unweighted)
        unweighted = 0
    if not have or unweighted:
        # Blender's solver gives up on some meshes (it reports "failed to find solution"): fall back to distance
        method = "distance"
        log("rig: automatic weights left %d of %d vertices without a bone; using distance-based weights" % (unweighted, len(me.vertices)))
        for g in [g for g in low.vertex_groups if g.name in deform]:
            low.vertex_groups.remove(g)
        heads = np.array([lm[b[2]] for b in BONES], float)
        tails = np.array([lm[b[3]] for b in BONES], float)
        cx = float(lm["pelvis"][0])
        idx, w = _distance_weights(V, heads, tails, k=max_influences, side=[b[4] for b in BONES], cx=cx)
        groups = [low.vertex_groups.new(name=n) for n in deform]
        for vi in range(len(V)):
            for j in range(idx.shape[1]):
                if w[vi, j] > 0.01:
                    groups[idx[vi, j]].add([vi], float(w[vi, j]), "REPLACE")
        if low.parent is not arm:
            wm = low.matrix_world.copy()
            low.parent = arm
            low.matrix_parent_inverse = arm.matrix_world.inverted()
            low.matrix_world = wm
        if not any(m.type == "ARMATURE" for m in low.modifiers):
            low.modifiers.new("Armature", "ARMATURE").object = arm
    # game engines take a limited number of bones per vertex: keep the strongest and make them add up to one
    gi = {g.index for g in low.vertex_groups if g.name in deform}
    drop = {}
    for v in me.vertices:
        gs = sorted(((g.weight, g.group) for g in v.groups if g.group in gi), reverse=True)
        for _w, gidx in gs[max_influences:]:
            drop.setdefault(gidx, []).append(v.index)
    for gidx, vs in drop.items():
        low.vertex_groups[gidx].remove(vs)
    for v in me.vertices:                              # (a second pass: removing groups moves the weights in memory)
        gs = [g for g in v.groups if g.group in gi]
        tot = sum(g.weight for g in gs)
        if tot > 1e-9 and abs(tot - 1.0) > 1e-4:
            for g in gs:
                g.weight = g.weight / tot
    arm.show_in_front = True
    arm["rb_auto_rig"] = kind
    low["rb_auto_rig"] = kind
    label = dict(KINDS_LABEL)[kind]
    log("rig: %s skeleton fitted, %d bones, skinned by %s%s" % (label, len(ad.bones), method, ("; " + "; ".join(notes)) if notes else ""))
    return dict(armature=arm.name, bones=len(ad.bones), groups=len(deform), method=method, notes=notes, kind=kind, auto=True)


KINDS_LABEL = [(k, n) for k, n, _ in KINDS]


def stress(low, arm, kind):
    """Bend the main joints and measure how far the skin tears away from itself: the longest edge after posing,
    as a multiple of its rest length. A clean rig stays under about 3; a broken one (a hand skinned to a hip)
    shoots far past it. Leaves the rig in its rest pose."""
    def lens(ob):
        dg = bpy.context.evaluated_depsgraph_get()
        m = ob.evaluated_get(dg).to_mesh()
        P = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
        E = np.empty(len(m.edges) * 2, int); m.edges.foreach_get("vertices", E); E = E.reshape(-1, 2)
        out = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        ob.evaluated_get(dg).to_mesh_clear()
        return out
    rest = lens(low)
    worst = 1.0
    poses = [("upperarm.L", "Y", 60), ("forearm.L", "Z", 90), ("thigh.L", "X", -70), ("shin.L", "X", 90),
             ("upperarm.R", "Y", -60), ("forearm.R", "Z", -90), ("thigh.R", "X", -70), ("shin.R", "X", 90),
             ("spine2", "X", 35), ("head", "Z", 50)]
    for key, axis, deg in poses:
        pb = arm.pose.bones.get(bone_name(kind, key))
        if pb is None:
            continue
        pb.rotation_mode = "XYZ"
        setattr(pb.rotation_euler, axis.lower(), math.radians(deg))
        bpy.context.view_layer.update()
        worst = max(worst, float(np.percentile(lens(low) / np.maximum(rest, 1e-9), 99.9)))
        pb.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
    return worst
