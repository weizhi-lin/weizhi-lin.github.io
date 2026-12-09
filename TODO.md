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

## 2. Theme 1 illustration (Geometric Representation and Spatial Modeling card)

**Feedback (Dec 2026):** the shape is odd, and the flattened "spatial field" panel
(reads like a covariance matrix) is unclear. Use a different visualization.

| What | Where |
|---|---|
| Drawing code | `tools/make_illustrations.py` → `theme_geometry()` (shape: `render_object(OBJECTS[1], …)`; flattened field: the `gx, gy, gs` grid loop) |
| Output file | `assets/img/illustrations/theme-geometry.svg` |
| Card text / alt text | `_data/research.yml` → `themes[0]` (`image`, `alt`) |

Uses the same shape generator as the hero, so revise both together.

## 3. Fonts

Palette chosen: burgundy & mist (applied). Fonts are being compared with the temporary font
switcher (branch `burgundy-redesign`). After one is chosen, apply it and remove the switcher
(see README, "Font experiment").
