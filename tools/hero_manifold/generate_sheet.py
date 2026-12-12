"""Hero background: a large, curvy manifold drawn as a dense coordinate grid only (no surface
colour). Reuses the renderer in generate_manifold.py with its own parameters.

Run from anywhere:  python3 generate_sheet.py [--out DIR]   (NumPy + Pillow; about a minute)
Writes manifold_sheet.png (transparent) and manifold_sheet_preview.png (on white) to output/.
"""
import argparse
import copy
import json
import os

import generate_manifold as gm

HERE = os.path.dirname(os.path.abspath(__file__))

SHEET = copy.deepcopy(gm.PARAMS)
SHEET.update({
    "image": {"width": 2000, "height": 1500, "supersample": 2},       # 4:3, the hero figure box
    "domain": {"x": [-3.6, 3.6], "y": [-2.6, 2.6], "nx": 361, "ny": 261},
    "gaussians": [  # a, mx, my, sx, sy  -- a crest at the back right, a trough, a rise at the front left
        [1.45, 1.70, 1.15, 1.05, 0.90],
        [-0.85, 0.15, -0.10, 1.00, 0.95],
        [0.80, -2.15, -1.05, 0.95, 0.85],
    ],
    "undulation": {"amp": 0.16, "kx": 1.25, "ky": 0.95, "phase": 0.9, "tilt": 0.12},
    "window": {"a": 3.05, "b": 2.05, "power": 6, "taper": 0.3},
    "camera": {"azimuth_deg": -32.0, "elevation_deg": 38.0, "distance": 10.0,
               "fill_width": 1.0, "fit_alpha": 0.002, "center_y": 0.50},
    "grid": {"spacing": 0.12, "width_px": 1.6},
    "allow_fold": True,      # steep parts may hide the sheet behind them; the z-buffer handles it
})

STYLE = {"surface": "flat", "surface_alpha": 0.0, "shade": 0.0,
         "grid_colors": ["deep_slate"], "grid_alpha": 0.50}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    buf = gm.render_buffers(SHEET)
    rgb_pm, a = gm.shade_variant(buf, STYLE, SHEET)
    img = gm.to_image(gm.downsample(rgb_pm, a, SHEET["image"]["supersample"]))
    img.save(os.path.join(args.out, "manifold_sheet.png"), optimize=True)
    gm.on_white(img).save(os.path.join(args.out, "manifold_sheet_preview.png"), optimize=True)
    with open(os.path.join(args.out, "manifold_sheet_params.json"), "w") as fh:
        json.dump({"params": SHEET, "style": STYLE}, fh, indent=2)
    print(f"manifold_sheet.png  {img.size[0]}x{img.size[1]}  max slope {buf['max_slope']:.1f} deg")


if __name__ == "__main__":
    main()
