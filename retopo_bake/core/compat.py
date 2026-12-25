"""Blender 4.0 -> 5.x shims. Operator arguments that differ between versions are discovered
through RNA at call time instead of being assumed from the version number."""
import bpy


def version():
    return bpy.app.version


def op_props(op):
    """Names of the properties an operator accepts in THIS Blender build."""
    return set(op.get_rna_type().properties.keys())


def call_op(op, *args, **kw):
    """Call an operator, silently dropping keyword args this Blender build does not know."""
    ok = op_props(op)
    kw = {k: v for k, v in kw.items() if k in ok}
    return op(*args, **kw)


def has_prop(op, name):
    return name in op_props(op)


def object_override(obj, selected=None):
    """temp_override context that makes ``obj`` the active+selected object."""
    sel = list(selected) if selected is not None else [obj]
    return bpy.context.temp_override(
        active_object=obj, object=obj, selected_objects=sel, selected_editable_objects=sel)


def set_active_only(obj):
    for o in bpy.context.view_layer.objects:
        try:
            o.select_set(o == obj)
        except RuntimeError:
            pass
    bpy.context.view_layer.objects.active = obj


def select_for_bake(low, sources):
    for o in bpy.context.view_layer.objects:
        try:
            o.select_set(False)
        except RuntimeError:
            pass
    for s in sources:
        s.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low


def new_image(name, w, h, alpha=True, float_buffer=False, colorspace="sRGB"):
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    im = bpy.data.images.new(name, w, h, alpha=alpha, float_buffer=float_buffer)
    im.colorspace_settings.name = colorspace
    return im


def principled(nodes):
    for n in nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None
