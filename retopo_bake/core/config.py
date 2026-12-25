"""Shared-core configuration. Nothing in core/ may hard-code an addon-specific name.

The host addon calls ``configure()`` once at register time. Stitcher would call it with
``source_key="stitcher_source"`` so both addons can vendor the same core/ folder.
"""

SOURCE_KEY = "rb_source"      # custom property on the low-poly: name of its high-poly source
LOW_SUFFIX = "_low"
TMP_PREFIX = "_rbtmp_"        # temporary objects/materials/images; always cleaned up
LOG_PREFIX = "[core]"


def configure(source_key=None, low_suffix=None, tmp_prefix=None, log_prefix=None):
    global SOURCE_KEY, LOW_SUFFIX, TMP_PREFIX, LOG_PREFIX
    if source_key:
        SOURCE_KEY = source_key
    if low_suffix:
        LOW_SUFFIX = low_suffix
    if tmp_prefix:
        TMP_PREFIX = tmp_prefix
    if log_prefix:
        LOG_PREFIX = log_prefix


SINK = None                   # optional: the host addon's function that also receives every logged line


def log(*a):
    print(LOG_PREFIX, *a, flush=True)
    if SINK is not None:
        try:
            SINK(" ".join(str(x) for x in a))
        except Exception:
            pass

DEBUG_SPLIT = bool(__import__('os').environ.get('RB_DEBUG_SPLIT'))
