# Retopo & Bake (working title)

High-poly (sculpt, AI-generated mesh, scan) to a game-ready asset in one run:
**clean -> retopo -> UV -> bake -> material -> export.** Blender 4.0 and newer. No third-party
dependencies (numpy only, which Blender bundles).

## Dev loop (live link)

1. Double-click `tools\link-dev.bat`. It makes a directory junction (works like a symlink, no admin
   rights needed) from every installed Blender >= 4.0 (`...\Blender\<ver>\scripts\addons\retopo_bake`)
   to `retopo_bake\` in this repo.
2. Enable **Retopo & Bake** once in Preferences > Add-ons.
3. Edit code here, restart Blender, the changes are live. `tools\unlink-dev.bat` removes the links.

Panel: 3D Viewport > N sidebar > **Retopo & Bake**.

## Using it

* Pick the high-poly (eyedropper = active object) and press **Make Game-Ready**, or run the steps
  one by one (1 Retopo, 2 UV, 3 Bake, 4 Material & Export).
* **Bring your own low-poly**: set the Low-Poly field, run UV (or use your own UVs) and Bake.
* **Re-bake after sculpting**: change the high-poly, press Bake again. Topology and UVs are kept.
* The source object is never modified. The low-poly is linked to it by the custom property `rb_source`.
* Maps go to the Output folder (default: `rb_bake` next to the .blend, or the temp folder if unsaved):
  `<name>_basecolor / normal / ao / roughness / metallic / orm / thickness / id / curvature`.
  `orm` = R occlusion, G roughness, B metallic (glTF layout). The GLB carries it as the
  metallic-roughness AND occlusion texture.

## Layout

```
retopo_bake/            addon (the dev junction points here)
  core/                 vendor-ready core, no addon-specific names (see core/config.py)
    mesh_clean.py       weld / repair / manifold for AI + scan meshes
    retopo.py           Quadriflow wrapper with verified fallbacks
    deviation.py        two-way surface deviation report
    uv_unwrap.py        seam segmentation, cone relief cuts, unwrap
    uv_pack.py          tight outline packer (numpy)
    uv_split.py         seam hiding + artist-style island splitting
    bake.py             async/blocking Cycles bake job, all passes
    material.py export.py pipeline.py
tests/                  headless tests (see below)
tools/                  link-dev.bat, unlink-dev.bat, test-windows.bat
```

## Tests

`blender -b --python tests/t_addon_bg.py` runs every operator on `test-models/morna-high.glb`
(override with env `MODEL`, `RES`, `TARGET`, `OUTDIR`). `tests/t_gui.py` drives the modal (async)
operators in a real window (`xvfb-run -a blender --python tests/t_gui.py` on Linux).
Verified on Blender 4.0.2, 4.5 and 5.x.

## Known limits (v1)

* Retopo is Quadriflow-based (no density painting / guides yet). Fingers and thin parts need a
  higher target; the deviation report shows what was lost.
* UV utilisation on the organic test character (morna) is about 71-75 % depending on the Blender
  version's Quadriflow result (Blender's own packer gets ~50-52 %); the 80 % target is not reached.
  Hard-surface / simple props pack much tighter. What moves the number: the packer tests true island
  outlines, small islands may grow up to 1.4x into holes (or shrink to 0.8x as a last resort, so texel
  density is not perfectly uniform, spread ~0.25 vs ~0.22 before packing), and the seam work below.
  What limits it: ragged island outlines and long thin strips. Pack Precision Fast/Normal/Fine =
  512/768/1024 grid (about 35 s / 100 s / 3+ min on morna).
* Seams (core/uv_split.py): the normal-cone segmentation decides which regions exist; then
  - **Hide Seams** re-routes every seam chain between the same two junctions along a straighter path
    that prefers hidden places. Cost per edge = length x (floor + exposure x view weight) x crease
    discount; exposure = fraction of hemisphere rays from the edge that escape the mesh (armpits,
    crotch, under skirts are cheap), view weight favours away-from-front and away-from-above, a fold
    is cheaper than a smooth surface, and a turning penalty removes the mesh staircase. About 2 s.
  - **Artist Splits** tries cuts on the worst islands: cheapest hidden paths between the islands'
    concave pockets and boundary points, each judged by really unwrapping the pieces (convexity,
    rectangularity, stretch) against the seam's cost. Applies the best that clearly pays, repeats.
    About 30-40 s. No booleans or new vertices: the mesh topology never changes, so the bake is
    unaffected. Turn it off with the two checkboxes; seam relocation keeps the island layout.
  - Limits: seam *junctions* do not move, so a seam that is badly placed because of where the regions
    meet (e.g. a chest centre line) can only bend, not jump to the side. The front axis is a setting.
* The modal bake cannot be cancelled mid-pass (Esc stops after the current pass).

## Deformation analysis (experimental, `core/deform.py`)
Fits a humanoid skeleton to the high-poly, skins it, runs ~40 joint-limit poses and measures per-triangle stretch, anisotropy, principal direction and bending. Output is a 0..1 "need" map and a 1-3x density multiplier. Pure numpy, ~3.5 s for 48k triangles, so no native code is needed yet. Joints (elbow, shoulder, chest, hip band) read high, boots and head low. Limits: loose cloth such as skirts reads high because skinning strain says little about cloth; direction vectors are noisy away from limbs. `tests/probe_deform.py` renders heat maps.
