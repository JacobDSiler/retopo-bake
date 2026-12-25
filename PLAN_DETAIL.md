# Detail-preserving retopo: findings and plan (29 Oct 2026)

## What the multi-retopo test showed (tests/Morna_multi_retopo.glb, rigged source 47.9k tris)
| result | quads | mean quad edge | finger verts -> low surface (mean / p90 / max) | torso mean |
|---|---|---|---|---|
| current 6k  | 6.0k  | 11.7 mm | 10.3 / 22.5 / 33.3 mm | 5.4 mm |
| current 10k | 10.0k | 9.3 mm  | 8.2 / 20.6 / 31.3 mm  | 2.0 mm |
| current 13k | 12.9k | 8.3 mm  | 4.1 / 11.6 / 26.5 mm  | 2.3 mm |
| density-warp PoC 6k | 6.0k | (hands ~4 mm) | 1.05 / 2.2 / 6.9 mm | 1.9 mm (all surface) |
Fingers are ~11.5 mm wide (model height 0.98 m); finger gaps ~3 mm. Quadriflow is uniform: one global edge
length, so when edge length ~ finger width the fingers merge into a paddle (6k) or mitten (13k). Raising the
target only shrinks the edge slowly (area ~ 1/n), which is why more polys never fixed it.
The reported deviation hides this because it is one number as a % of the whole model.

## Proof of concept (tests/poc_density_warp.py)
Magnify the hands with a smooth radial warp -> run the normal Quadriflow pass -> invert the warp exactly.
Quadriflow stays uniform in warped space, so it is automatically denser where the warp enlarged the surface.
6k quads, 14 s, all five fingers on both hands, smooth density gradient into the wrist, no new dependency.

## Plan
1. Complexity map (per vertex): local feature size (inward-ray thickness + curvature radius), bone priors when
   rigged (finger / face / toe bones), deformation need (core/deform.py + cloth.py), optional user paint group.
2. Density warp from that map (generalise the radial PoC to blobs found from the map, monotone by construction,
   exact inverse), then Quadriflow, inverse warp, re-project to the source. Pipeline step "Detail-aware".
3. Closed loop: after retopo, measure deviation / local feature size per region, list regions that failed, raise
   their magnification and retry (max 2-3 rounds). Report "5/5 fingers kept", "face detail OK", etc.
   This replaces the single global deviation number and is the marketable guarantee.
4. Head/face: same warp (not yet tested); then template wrap of hands/face via WrapKit for production topology.
5. Edge flow: QuadWild with guide field from the deformation map (loops at joints/hems); the skirt is chaotic in
   the PoC (cloth folds) and needs this.
6. Native code only if profiling shows a bottleneck (current PoC retopo 14 s).
Open: warp limits (monotone up to ~3.2x linear for the Gaussian profile), non-rigged inputs rely on geometry
only, per-run settings UI (detail strength slider, per-region toggles).
