# Manifold illustration

A programmatically generated, publication-quality 3D manifold for the website hero, proposals,
talks and papers. The surface, grid, shading and transparency are all computed in
`generate_manifold.py`; no generative AI is involved.

The surface is a conceptual picture of a possible latent representation space. It is not a
claim that all data modalities lie on one empirically established manifold.

## Regenerate

```bash
pip install numpy pillow          # the only dependencies
python3 tools/hero_manifold/generate_manifold.py            # writes tools/hero_manifold/output/
python3 tools/hero_manifold/generate_manifold.py --out DIR  # or somewhere else
```

It takes about 20 seconds and writes:

| File | What it is |
|---|---|
| `manifold_minimal.png` | Variant A, minimal mathematical (transparent background) |
| `manifold_gradient.png` | Variant B, scientific gradient (transparent background) |
| `manifold_wireframe.png` | Variant C, elegant wireframe (transparent background) |
| `manifold_*_preview.png` | the same three on white, to judge how they look on the website |
| `manifold_comparison.png` | the three side by side, labelled |
| `manifold_minimal_grid.svg`, `manifold_wireframe_grid.svg` | the grid lines as vectors (same geometry and camera as the PNGs) |
| `manifold_params.json` | every parameter used for the run, for reproducibility |

All PNGs are 2400 × 1350 (16:9). The three variants share one geometry, camera and crop: they
are shaded from a single rendered set of buffers.

## How it works

1. **Surface.** `M = {(x, y, f(x, y))}` with `f` a sum of three broad Gaussian components
   (two rises and one shallow dip) plus a low-amplitude undulation with incommensurate
   frequencies, so nothing repeats (`height()`).
2. **Window.** `alpha(x, y) = exp(-(x/a)^4 - (y/b)^4)`, multiplied by a smooth taper that
   reaches exactly 0 at the edge of the computational domain (`window()`). Surface *and* grid
   use it, so the surface fades out on its own, with no mask or rectangle.
3. **Rendering.** A small NumPy z-buffer rasteriser (`rasterize()`) gives every pixel its
   surface coordinates (x, y), normal and coverage at 2x supersampling. The camera elevation is
   kept above the steepest visible slope (checked at run time), so the surface never overlaps
   itself in the image and one translucent layer is the exact result.
4. **Grid.** Lines are drawn per pixel where x or y is a multiple of the grid spacing, with an
   analytic, constant on-screen width (`grid_coverage()`): they follow the curvature, are
   anti-aliased, and fade with the surface.
5. **Compositing.** Grid over surface in premultiplied alpha, then downsampled, which avoids
   dark or light halos at the edges.

## Adjusting

All parameters are in `PARAMS` and `VARIANTS` near the top of the script.

| To change | Edit |
|---|---|
| shape of the surface | `PARAMS["gaussians"]` (amplitude, centre, widths) and `PARAMS["undulation"]` |
| how far the surface stays visible | `PARAMS["window"]` (`a`, `b`; larger means a wider visible area; `power` sets how sharp the fade is) |
| view | `PARAMS["camera"]` (`azimuth_deg`, `elevation_deg`, `distance` for perspective, `center_y` for vertical placement) |
| grid density and weight | `PARAMS["grid"]` (`spacing` in surface units, `width_px` at output size); per-variant `grid_alpha` |
| surface strength | per-variant `surface_alpha` and `shade` |
| colours | `PALETTE` (Burgundy & Mist Blue); per-variant `grid_colors` |
| output size | `PARAMS["image"]` (`width`, `height`, `supersample`) |

If you make the surface steeper or lower the camera, the script stops with a message
when the slope would exceed the elevation (the surface would start to hide part of itself).

## Hero background sheet (current)

The hero now uses a larger, curvier version of the surface drawn as a dense grid only (no surface
colour): `generate_sheet.py` reuses the renderer above with its own parameters (`SHEET`, `STYLE`)
and a 4:3 image that fills the hero figure box.

```bash
python3 tools/hero_manifold/generate_sheet.py    # writes output/manifold_sheet.png (about 15 s)
```

Then convert it for the site (`assets/img/illustrations/hero-sheet.webp`, WebP quality 85).
Grid density is `grid.spacing` (smaller = denser), curvature is the `gaussians` amplitudes, and
line strength is `STYLE["grid_alpha"]`. Because this sheet is steep enough to hide parts of itself,
it sets `allow_fold`, and the z-buffer keeps only the nearest layer. The earlier Variant A image
(`hero-manifold.webp`) is kept in the repository, so `_config.yml` can point back to it.

## Hero icons

The data illustrations around the manifold (brain surface, hippocampus mesh, biosensing signals, terrain height map,
dental design, scan and surface deviation) are Weizhi Lin's own images, kept unchanged in `icons_src/`
(`terrain.webp`, `terrain_map.webp` and `brain.webp` are earlier stills, kept but no longer used;
the brain and terrain map now come from `brain_fmri.gif` and `terrain_temperature.gif`).
`prepare_icons.py` turns them into the files the website uses:

```bash
python3 tools/hero_manifold/prepare_icons.py     # writes assets/img/hero/*.webp (about 1 min)
```

It removes the white backgrounds (only white connected to the image border, so highlights inside
a shape are kept), softens each outer boundary, crops the labels off the dental panel, and
converts each GIF (signals, hippocampus, brain fMRI, terrain temperature) to a transparent
animated WebP plus a still frame (the brain and terrain GIFs use every 3rd frame at 80% size to keep
the files near 0.5 MB), which is shown to
visitors who turn off animations.

On the page, the hero is layered HTML: the manifold image plus one `<img>` per icon
(`index.html`, `.hero__art`). Their positions, sizes and transparency are set in
`assets/css/site.css` under `.hero__icon`, in percentages of the figure box, so they can be
moved or resized without regenerating anything. The shapes are lightened there with a CSS
`filter`. The icons stay at fixed positions; only the GIF-based ones animate their content, and
visitors who turn off motion get the still frames instead.
