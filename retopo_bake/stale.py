"""Has the addon been updated on disk since Blender loaded it?

Blender reads an addon's files once, when it starts. If they are replaced while it is open (an update, a sync), the
panel goes on running the old code while the background worker, which is a fresh Blender, already runs the new: the
two can disagree. This module notices and the panel says so, plainly, with the cure: restart Blender."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_loaded = None
_stale = False


def _newest():
    best = 0.0
    for root, dirs, files in os.walk(_HERE):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "bin", "quadwild")]
        for f in files:
            if f.endswith(".py"):
                try:
                    best = max(best, os.path.getmtime(os.path.join(root, f)))
                except OSError:
                    pass
    return best


def mark_loaded():
    global _loaded, _stale
    _loaded, _stale = _newest(), False


def check():
    """True the first time a newer file is seen (the caller redraws the panel)."""
    global _stale
    if _stale or _loaded is None:
        return False
    try:
        if _newest() > _loaded + 1.0:
            _stale = True
            return True
    except Exception:
        pass
    return False


def is_stale():
    return _stale
