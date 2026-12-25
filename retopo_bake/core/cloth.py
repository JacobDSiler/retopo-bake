"""Loose-clothing model for the deformation need map (pure numpy, no bpy).

Skinning strain says little about cloth that hangs away from the body (skirts, capes, coat tails,
wide sleeves, hair): it is driven by physics, not by the skeleton. For those faces the need map
comes from how a cloth artist spends edges instead:
  * attachment  - where the cloth leaves the body (the waist / shoulder / belt line) it needs loops
  * hem         - free borders roll and fold, so a band along them gets extra density
  * span        - the free-hanging middle can be coarse, with edges following the fall line
"""
import numpy as np


def _smoothstep(x, a, b):
    t = np.clip((x - a) / max(b - a, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def clearance(V, skel, radius):
    """Distance from each vertex to the nearest bone capsule surface, in units of the body height."""
    from .deform import _seg_dist
    d = np.full(len(V), np.inf)
    for b in range(len(skel.names)):
        r = radius.get(skel.names[b].split(".")[0], .06) * skel.scale
        d = np.minimum(d, _seg_dist(V, skel.head[b], skel.tail[b]) - r)
    return np.maximum(d, 0.0) / skel.scale


def ring_distance(F, adj, seeds, max_rings):
    """Face-ring distance from a boolean seed mask (clamped at max_rings)."""
    m = len(F)
    dist = np.full(m, max_rings + 1, np.int32)
    cur = seeds.copy()
    dist[cur] = 0
    for k in range(1, max_rings + 1):
        nb = np.zeros(m, bool)
        nb[adj[:, 0]] |= cur[adj[:, 1]]
        nb[adj[:, 1]] |= cur[adj[:, 0]]
        nb &= dist > k
        if not nb.any():
            break
        dist[nb] = k
        cur = nb
    return dist


def boundary_faces(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    key = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    open_e = cnt[inv] == 1
    return np.nonzero(open_e.reshape(3, -1).any(0))[0]


def analyse_cloth(Vc, F, skel, adj, radius, smooth, lo=0.012, hi=0.045, Fw=None):
    """Returns dict(weight (m,), need (m,), fall (m,3), clear (m,)) in the canonical frame.
    weight is 0 for body-hugging faces and 1 for free-hanging cloth."""
    cv = clearance(Vc, skel, radius)
    clear = cv[F].mean(1)
    weight = smooth(_smoothstep(clear, lo, hi), 3)
    # attachment: the band where the cloth leaves the body (weight crosses from 0 to 1)
    att = smooth(4.0 * weight * (1.0 - weight), 2)
    att = np.clip(att / max(att.max(), 1e-9), 0.0, 1.0) ** 1.5
    # hem: free borders of loose cloth
    mel = np.mean(np.linalg.norm(Vc[F[:, 0]] - Vc[F[:, 1]], axis=1))
    rings = int(np.clip(round(0.035 * skel.scale / max(mel, 1e-9)), 2, 40))
    bf = np.zeros(len(F), bool)
    bf[boundary_faces(F if Fw is None else Fw)] = True
    d = ring_distance(F, adj, bf, rings)
    hem = np.clip(1.0 - d / float(rings), 0.0, 1.0)
    # closed garments have no open border: the lowest edge of the free-hanging cloth is the hem
    zc = Vc[F][:, :, 2].mean(1)
    sel = weight > 0.5
    if sel.sum() > 20:
        zlow = np.percentile(zc[sel], 2)
        hem = np.maximum(hem, np.clip(1.0 - (zc - zlow) / (0.06 * skel.scale), 0.0, 1.0) * sel)
    need = np.clip(0.15 + 0.75 * att + 0.5 * hem, 0.0, 1.0)
    # fold direction: the fall line (gravity projected onto the surface); radial if the face is flat
    e1, e2 = Vc[F[:, 1]] - Vc[F[:, 0]], Vc[F[:, 2]] - Vc[F[:, 0]]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    grav = np.array([0.0, 0.0, -1.0])
    f = grav - (n @ grav)[:, None] * n
    flat = np.linalg.norm(f, axis=1) < 0.25
    c = Vc[F].mean(1)
    rad = np.stack([c[:, 0], c[:, 1], np.zeros(len(F))], 1)
    r = rad - np.sum(rad * n, 1, keepdims=True) * n
    f = np.where(flat[:, None], r, f)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return dict(weight=weight, need=need, fall=f, clear=clear, attach=att, hem=hem)
