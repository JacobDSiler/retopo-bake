# Retopo & Bake — build plan (v1)

Derived from BRIEF.md. Working title kept: **Retopo & Bake** (package `retopo_bake`). Neutral, no trademarks.

## Findings about the test asset (morna-high.glb)
- ~49k tris (24k verts after welding), NOT "super high" — the detail lives in the textures:
  8192² base colour (JPEG), 4096² normal, 4096² metallic-roughness.
- glTF import splits vertices at every UV seam / hard normal: 30,309 verts, 369 loose "shells",
  11k boundary edges. After weld-by-distance it is almost watertight (6 bad edges, 2 boundary).
  => cleaning MUST weld + repair before retopo, and Quadriflow silently returns FINISHED
  without changing the mesh when the input is non-manifold — we detect that and fall back.
- Metal/rough come from a Separate Color node feeding Principled — the bake must follow links.

## Supported Blender
- Tested headless on 4.0.2 (real Blender, your minimum), 4.5 LTS (bpy) and 5.x (bpy).
- `bl_info` for 4.0/4.1, `blender_manifest.toml` for 4.2+. No PIL; numpy only (bundled).
- Version-dependent operator args are discovered via RNA, never assumed.

## Layout
```
retopo-bake/
  retopo_bake/            <- the addon; the dev junction points here
    __init__.py props.py ops.py panels.py
    core/                 <- vendor-ready, NO addon names (source key is configurable)
      config.py compat.py mesh_clean.py retopo.py deviation.py
      uv_unwrap.py bake.py material.py export.py
  tools/link-dev.bat      <- creates the live junction(s) into Blender's addons folders
  tools/run_tests.sh
  tests/                  <- headless tests (blender -b -P)
```

## Pipeline (one button = "Make Game-Ready")
1. **Clean** (core/mesh_clean): evaluate source (modifiers applied) -> weld -> drop degenerate/loose
   -> make manifold (delete >2-face edges, fill holes, fix normals) -> drop tiny floating islands.
   Source object is never modified.
2. **Retopo** (core/retopo): Quadriflow to a target quad count (symmetry, sharp, boundary).
   Verified result; fallback chain: voxel remesh -> Quadriflow -> decimate + tris-to-quads.
3. **Deviation report** (core/deviation): two-way nearest-surface distance, max / p95 / mean as
   % of bbox diagonal.
4. **UV** (core/uv_unwrap): normal-cone segmentation -> seams (merge tiny islands, optional
   X-mirror), unwrap, equalise texel density, pack with rotation, report utilisation.
5. **Bake** (core/bake): selected-to-active Cycles. Passes: Base colour, Normal (incl. source
   normal map), AO, Roughness, Metallic, Thickness, ID, Curvature (derived from normal).
   Async modal job in the UI (cancel between passes), blocking in background mode.
   Stale-map protection by mtime, flat-shading lesson, hide_render on everything else,
   base-colour unhit repair.
6. **Material** (core/material): Principled from the maps; ORM packed (R=AO G=rough B=metal);
   glTF occlusion group so the exporter writes it.
7. **Export** (core/export): GLB / FBX, JPEG base colour option.

Also: **Pair** (bring your own low-poly), **Re-bake only** (keep topology + UVs), **Measure**.

## Deliberately out of v1 (per brief milestones 6-7)
Painted/curvature density control, guide curves, atlas across parts. Multi-part: v1 offers
"split by loose parts/material -> separate low-polys" as a later toggle only if time allows.

## Open items needing the owner
- Product name / pricing / marketplace.
- Extraction of Stitcher's bake into the shared core (Stitcher folder isn't connected here; the
  new core was written natively following the brief's lessons, so a later diff/port is easy).
