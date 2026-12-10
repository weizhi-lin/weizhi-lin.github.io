# Website to-do

## 1. Hero illustration (homepage, top right)

**Feedback (Dec 2026):** the selected 3D shapes and primitives look odd and read as
anatomical shapes only. Use parametric surfaces or other generalized freeform shapes
instead. Also remove the step-wise text under the illustration.

Where to change it:

| What | Where |
|---|---|
| Which image the hero shows | `_config.yml` → `hero_image`, `hero_image_alt` |
| Hero markup (image frame + caption) | `index.html`, section `<!-- A. Hero -->`, `<figure class="hero__figure">` |
| Step-wise caption (01–04 under the figure) | `index.html` → `<figcaption><ol class="flow">…</ol></figcaption>`; styles: `.flow` / `.flow li` in `assets/css/site.css` (can be deleted with the markup) |
| Shape geometry (currently bent ellipsoid "shells") | `tools/make_illustrations.py` → `surface()` (the parametric formula), `MEAN` / `OBJECTS` (per-object coefficients), `NU`/`NV` (mesh resolution), `PU`/`PV` + `patch_id()` (how surfaces are split into patches) |
| Target highlight colors | `tools/make_illustrations.py` → `TARGET_COLORS`, `target_fill()` |
| Layout of objects and manifold | `tools/make_illustrations.py` → `hero()` (`pos_obj`, `sizes`, `rots`, `pos_mf`) and `manifold_xy()` |
| Regenerate | `python3 tools/make_illustrations.py` → writes `assets/img/illustrations/hero-shape-manifold.svg` |

Alternatively, drop in final artwork (SVG, or PNG/JPG ≥ 1920 px wide, ~16:10) and point
`hero_image` at it.

## 2. Theme 1 illustration — done

Redrawn after the proposal figure: three generic parametric shapes (rounded block, wavy ring,
freeform sheet) with surface patches -> clusters of patch primitives -> deviation functions.
Code: `theme_geometry()`, `grid_surface()` and `render_grid()` in `tools/make_illustrations.py`.
The hero can reuse `grid_surface()` to replace its anatomical-looking shapes.
