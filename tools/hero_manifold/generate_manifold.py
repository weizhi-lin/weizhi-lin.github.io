"""Publication-quality manifold illustration (hero section, proposals, talks, papers).

A smooth height surface M = {(x, y, f(x, y))}, f a sum of broad Gaussian components plus a
low-frequency non-periodic undulation, is rendered with a small NumPy z-buffer renderer:

  1. the surface is triangulated on a computational domain larger than the visible area;
  2. each pixel gets interpolated (x, y), normal and depth (supersampled for anti-aliasing);
  3. a smooth window alpha(x, y) fades surface AND grid lines to exactly zero before the
     domain edge, so no rectangular boundary is ever drawn;
  4. coordinate grid lines are drawn per pixel from the interpolated (x, y), with a constant
     on-screen width, so they follow the curvature and fade with the surface;
  5. colours come from the Burgundy & Mist Blue palette; the result is composited in
     premultiplied alpha and downsampled (no halos), and saved with a transparent background.

The camera elevation is kept above the steepest surface slope, so the surface never folds over
itself in the image: a single translucent layer is the exact result.

Only NumPy and Pillow are needed.   Run:  python3 generate_manifold.py [--out DIR]
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------------------------
# Parameters (all in one place; saved to manifold_params.json with every run)
# --------------------------------------------------------------------------------------------
PALETTE = {
    "mist_blue": "#90A1B2", "pale_blue": "#C2CFD8", "deep_slate": "#526B7C",
    "dusty_rose": "#A65D63", "soft_rose": "#D4A0A2", "cream": "#E1D5C5",
    "wine_red": "#6D1E21", "dark_burgundy": "#351018",
}

PARAMS = {
    "image": {"width": 2400, "height": 1350, "supersample": 2},
    # computational domain (larger than what stays visible after the window)
    "domain": {"x": [-3.2, 3.2], "y": [-2.0, 2.0], "nx": 321, "ny": 201},
    # f(x, y) = sum_k a_k exp(-(x-mx)^2/(2 sx^2) - (y-my)^2/(2 sy^2)) + undulation
    "gaussians": [  # a, mx, my, sx, sy
        [0.36, -0.55, 0.25, 0.82, 0.64],
        [-0.24, 0.95, -0.35, 0.76, 0.70],
        [0.18, 1.60, 0.75, 0.64, 0.58],
    ],
    # low-frequency undulation with incommensurate frequencies (no visible periodicity)
    "undulation": {"amp": 0.07, "kx": 0.83, "ky": 1.17, "phase": 0.6, "tilt": 0.035},
    # window alpha = exp(-(x/a)^p - (y/b)^p) * smooth taper to 0 at the domain edge
    "window": {"a": 2.45, "b": 1.50, "power": 6, "taper": 0.25},
    # camera: azimuth about z, elevation above the xy-plane, perspective distance
    "camera": {"azimuth_deg": -28.0, "elevation_deg": 26.0, "distance": 9.0,
               "fill_width": 1.0, "fit_alpha": 0.002,   # fit the alpha > 0.002 footprint to the width
               "center_y": 0.62},                       # surface centre at 62% of the height
    "light": {"direction": [-0.35, -0.55, 0.85], "ambient": 0.62, "diffuse": 0.38},
    "grid": {"spacing": 0.40, "width_px": 1.3},          # 0.40 -> ~16 x 10 lines visible
}

VARIANTS = {
    # surface: colour mode + peak opacity; grid: colour(s) + peak opacity
    "minimal": {"surface": "flat", "surface_alpha": 0.40, "shade": 0.35, "lighten": 0.40,
                "grid_colors": ["deep_slate"], "grid_alpha": 0.55, "grid_width": 1.5},
    "gradient": {"surface": "height", "surface_alpha": 0.52, "shade": 0.85,
                 "grid_colors": ["deep_slate"], "grid_alpha": 0.34},
    "wireframe": {"surface": "flat", "surface_alpha": 0.08, "shade": 0.4,
                  "grid_colors": ["deep_slate", "dusty_rose", "wine_red"], "grid_alpha": 0.78},
}


def hex_rgb(h):
    h = PALETTE.get(h, h).lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def lerp_colors(t, names):
    """Piecewise-linear interpolation through palette colours; t in [0, 1]."""
    cs = np.array([hex_rgb(n) for n in names])
    t = np.clip(t, 0, 1) * (len(cs) - 1)
    i = np.minimum(t.astype(int), len(cs) - 2)
    f = (t - i)[..., None]
    return cs[i] * (1 - f) + cs[i + 1] * f


# --------------------------------------------------------------------------------------------
# 1. Manifold and window
# --------------------------------------------------------------------------------------------
def height(x, y, p=PARAMS):
    z = np.zeros_like(x)
    for a, mx, my, sx, sy in p["gaussians"]:
        z += a * np.exp(-(x - mx) ** 2 / (2 * sx ** 2) - (y - my) ** 2 / (2 * sy ** 2))
    u = p["undulation"]
    z += u["amp"] * np.sin(u["kx"] * x + u["phase"]) * np.cos(u["ky"] * y - 0.4 * u["phase"])
    z += u["tilt"] * y
    return z


def window(x, y, p=PARAMS):
    w, d = p["window"], p["domain"]
    al = np.exp(-np.abs(x / w["a"]) ** w["power"] - np.abs(y / w["b"]) ** w["power"])

    def taper(s, lo, hi):          # smooth 1 -> 0 over the last `taper` units of the domain
        e = np.minimum(s - lo, hi - s) / w["taper"]
        e = np.clip(e, 0, 1)
        return e * e * (3 - 2 * e)
    return al * taper(x, *d["x"]) * taper(y, *d["y"])


# --------------------------------------------------------------------------------------------
# 2. Mesh and camera
# --------------------------------------------------------------------------------------------
def make_mesh(p=PARAMS):
    d = p["domain"]
    xs, ys = np.linspace(*d["x"], d["nx"]), np.linspace(*d["y"], d["ny"])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = height(X, Y, p)
    gx, gy = np.gradient(Z, xs, ys)
    N = np.stack([-gx, -gy, np.ones_like(Z)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, e = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, e], 1)])
    max_slope = math.degrees(math.atan(np.hypot(gx, gy)[window(X, Y, p) > 0.01].max()))
    return np.stack([X, Y, Z], -1).reshape(-1, 3), N.reshape(-1, 3), tris, max_slope


def camera(P, p=PARAMS):
    """Fit the camera to the visible (non-faded) part of the surface points P and return
    project(Q) -> (screen x, screen y, depth) in supersampled pixels; mild perspective."""
    c, im = p["camera"], p["image"]
    az, el = math.radians(c["azimuth_deg"]), math.radians(c["elevation_deg"])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.sin(el), math.cos(el)], [0, -math.cos(el), math.sin(el)]])
    R = Rx @ Rz                              # x right, y up (screen), z towards the viewer
    W, H = im["width"] * im["supersample"], im["height"] * im["supersample"]

    def persp(Q):
        q = Q @ R.T
        s = c["distance"] / (c["distance"] - q[:, 2])
        return q[:, 0] * s, q[:, 1] * s, q[:, 2]
    u, v, _ = persp(P[window(P[:, 0], P[:, 1], p) > c["fit_alpha"]])
    k = c["fill_width"] * W / (u.max() - u.min())
    cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2

    def project(Q):
        u_, v_, z_ = persp(Q)
        return W / 2 + k * (u_ - cu), c["center_y"] * H - k * (v_ - cv), z_
    return project


# --------------------------------------------------------------------------------------------
# 3. Rasteriser: per-pixel (x, y), normal, coverage (z-buffer, nearest layer)
# --------------------------------------------------------------------------------------------
def rasterize(P, N, tris, sx, sy, sz, W, H):
    zb = np.full((H, W), -np.inf)
    attr = np.zeros((H, W, 5), np.float32)   # x, y, nx, ny, nz
    vals = np.concatenate([P[:, :2], N], 1)
    for t in tris:
        xs, ys = sx[t], sy[t]
        x0, x1 = max(0, int(xs.min())), min(W - 1, int(math.ceil(xs.max())))
        y0, y1 = max(0, int(ys.min())), min(H - 1, int(math.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not m.any():
            continue
        z = w0 * sz[t[0]] + w1 * sz[t[1]] + w2 * sz[t[2]]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        m &= z > sub
        if not m.any():
            continue
        sub[m] = z[m]
        a = (w0[..., None] * vals[t[0]] + w1[..., None] * vals[t[1]] + w2[..., None] * vals[t[2]])
        attr[y0:y1 + 1, x0:x1 + 1][m] = a[m]
    return np.isfinite(zb), attr


def render_buffers(p=PARAMS):
    P, N, tris, max_slope = make_mesh(p)
    el = p["camera"]["elevation_deg"]
    assert p.get("allow_fold") or max_slope < el, f"surface would fold over itself: slope {max_slope:.1f} >= elevation {el}"
    im = p["image"]
    W, H = im["width"] * im["supersample"], im["height"] * im["supersample"]
    sx, sy, sz = camera(P, p)(P)
    cover, attr = rasterize(P, N, tris, sx, sy, sz, W, H)
    X, Y = attr[..., 0], attr[..., 1]
    nrm = attr[..., 2:]
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    return {"cover": cover, "X": X, "Y": Y, "N": nrm, "Z": height(X, Y, p),
            "alpha": np.where(cover, window(X, Y, p), 0.0), "max_slope": max_slope}


# --------------------------------------------------------------------------------------------
# 4. Shading, grid, compositing
# --------------------------------------------------------------------------------------------
def grid_coverage(C, spacing, width_px, clamp=False):
    """Anti-aliased coverage of iso-lines C = k * spacing, constant on-screen width."""
    gy, gx = np.gradient(C)
    fw = np.hypot(gx, gy) + 1e-9               # coordinate units per pixel
    if clamp:                                  # folded sheet: no jump artefacts at occlusion edges
        fw = np.minimum(fw, np.percentile(fw, 99))
    d = np.abs((C / spacing + 0.5) % 1.0 - 0.5) * spacing / fw   # distance to line, pixels
    return np.clip(width_px / 2 + 0.5 - d, 0, 1)


def shade_variant(buf, v, p=PARAMS):
    ss = p["image"]["supersample"]
    L = np.array(p["light"]["direction"], float); L /= np.linalg.norm(L)
    lam = np.clip(buf["N"] @ L, 0, 1)
    shade = p["light"]["ambient"] + p["light"]["diffuse"] * lam
    shade = 1 - v["shade"] * (1 - shade)               # shading strength per variant

    if v["surface"] == "height":                       # pale blue base, mist in the low, rose on the crest
        z = buf["Z"]
        lo, hi = np.percentile(z[buf["alpha"] > 0.1], [3, 97])
        t = np.clip((z - lo) / (hi - lo), 0, 1)
        t = t * t * (3 - 2 * t)                        # smooth, no saturated plateaus
        w_low = (0.45 * (1 - t) ** 2)[..., None]       # mist blue in the low regions
        w_high = (0.40 * t ** 2)[..., None]            # a faint dusty-rose blush on the crests
        base = (hex_rgb("pale_blue") * (1 - w_low - w_high) + hex_rgb("mist_blue") * w_low
                + (hex_rgb("soft_rose") * 0.7 + hex_rgb("dusty_rose") * 0.3) * w_high)
    else:
        base = np.broadcast_to(hex_rgb("pale_blue") * 0.8 + hex_rgb("mist_blue") * 0.2, buf["N"].shape)
    surf_rgb = np.clip(base * shade[..., None], 0, 1)
    surf_rgb = surf_rgb * (1 - v.get("lighten", 0.0)) + v.get("lighten", 0.0)   # mix towards white
    surf_a = buf["alpha"] * v["surface_alpha"]

    g = p["grid"]
    gw = v.get("grid_width", g["width_px"]) * ss
    fold = bool(p.get("allow_fold"))
    cov = np.maximum(grid_coverage(buf["X"], g["spacing"], gw, fold),
                     grid_coverage(buf["Y"], g["spacing"], gw, fold)) * buf["cover"]
    if len(v["grid_colors"]) == 1:
        grid_rgb = np.broadcast_to(hex_rgb(v["grid_colors"][0]), surf_rgb.shape)
    else:                                              # blue -> burgundy across the surface (by x)
        xr = p["window"]["a"]
        grid_rgb = lerp_colors((buf["X"] + xr) / (2 * xr), v["grid_colors"])
    grid_a = cov * buf["alpha"] * v["grid_alpha"]

    # premultiplied "grid over surface"
    a = grid_a + surf_a * (1 - grid_a)
    rgb_pm = grid_rgb * grid_a[..., None] + surf_rgb * (surf_a * (1 - grid_a))[..., None]
    return rgb_pm, a


def downsample(rgb_pm, a, ss):
    H, W = a.shape
    h, w = H // ss, W // ss
    rgb = rgb_pm[:h * ss, :w * ss].reshape(h, ss, w, ss, 3).mean((1, 3))
    al = a[:h * ss, :w * ss].reshape(h, ss, w, ss).mean((1, 3))
    out = np.where(al[..., None] > 1e-6, rgb / np.maximum(al, 1e-6)[..., None], 0)   # un-premultiply
    return np.dstack([np.clip(out, 0, 1), np.clip(al, 0, 1)])


def to_image(rgba):
    return Image.fromarray(np.round(rgba * 255).astype(np.uint8), "RGBA")


def on_white(img):
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


# --------------------------------------------------------------------------------------------
# 5. Vector grid (SVG): same geometry and camera, opacity follows the window
# --------------------------------------------------------------------------------------------
def grid_svg(v, p=PARAMS, chunk=6):
    im, g, d = p["image"], p["grid"], p["domain"]
    ss = im["supersample"]
    P, *_ = make_mesh(p)
    proj = camera(P, p)                               # same camera fit as the raster render
    lines = []
    ks = np.arange(math.ceil(d["x"][0] / g["spacing"]), math.floor(d["x"][1] / g["spacing"]) + 1)
    kt = np.arange(math.ceil(d["y"][0] / g["spacing"]), math.floor(d["y"][1] / g["spacing"]) + 1)
    s = np.linspace(0, 1, 400)
    for k in ks:
        x = np.full_like(s, k * g["spacing"]); y = d["y"][0] + (d["y"][1] - d["y"][0]) * s
        lines.append((x, y))
    for k in kt:
        y = np.full_like(s, k * g["spacing"]); x = d["x"][0] + (d["x"][1] - d["x"][0]) * s
        lines.append((x, y))

    def project(x, y):
        u, w_, _ = proj(np.stack([x, y, height(x, y, p)], 1))
        return u / ss, w_ / ss

    out = []
    xr = p["window"]["a"]
    for x, y in lines:
        al = window(x, y, p) * v["grid_alpha"]
        if al.max() < 0.01:
            continue
        u, w_ = project(x, y)
        for i in range(0, len(s) - 1, chunk):
            j = min(i + chunk, len(s) - 1)
            a_ = al[i:j + 1].mean()
            if a_ < 0.006:
                continue
            if len(v["grid_colors"]) == 1:
                col = hex_rgb(v["grid_colors"][0])
            else:
                col = lerp_colors(np.array([(x[i:j + 1].mean() + xr) / (2 * xr)]), v["grid_colors"])[0]
            hexc = "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in col)
            pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(u[i:j + 1], w_[i:j + 1]))
            out.append(f'<polyline points="{pts}" stroke="{hexc}" stroke-opacity="{a_:.3f}"/>')
    W, H = im["width"], im["height"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'<g fill="none" stroke-width="{v.get("grid_width", g["width_px"]):.2f}" stroke-linecap="round" stroke-linejoin="round">\n'
            + "\n".join(out) + "\n</g>\n</svg>\n")


# --------------------------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------------------------
def comparison(images, labels):
    from PIL import ImageDraw, ImageFont
    w, h = images[0].size
    tw = w // 2
    th = h * tw // w
    pad, lab = 24, 64
    sheet = Image.new("RGB", (3 * tw + 4 * pad, th + 2 * pad + lab), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=30)
    for i, (img, text) in enumerate(zip(images, labels)):
        x = pad + i * (tw + pad)
        sheet.paste(on_white(img).resize((tw, th), Image.LANCZOS), (x, pad))
        draw.rectangle([x, pad, x + tw - 1, pad + th - 1], outline=(226, 232, 237))
        draw.text((x + 4, pad + th + 16), text, fill=(53, 16, 24), font=font)
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--no-svg", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    buf = render_buffers()
    ss = PARAMS["image"]["supersample"]
    imgs = []
    for name in ("minimal", "gradient", "wireframe"):
        rgb_pm, a = shade_variant(buf, VARIANTS[name])
        img = to_image(downsample(rgb_pm, a, ss))
        img.save(os.path.join(args.out, f"manifold_{name}.png"), optimize=True)
        on_white(img).save(os.path.join(args.out, f"manifold_{name}_preview.png"), optimize=True)
        imgs.append(img)
        if not args.no_svg and name in ("minimal", "wireframe"):
            with open(os.path.join(args.out, f"manifold_{name}_grid.svg"), "w") as fh:
                fh.write(grid_svg(VARIANTS[name]))
        print(f"manifold_{name}.png  {img.size[0]}x{img.size[1]}")
    comparison(imgs, ["A - Minimal mathematical", "B - Scientific gradient", "C - Elegant wireframe"]).save(os.path.join(args.out, "manifold_comparison.png"), optimize=True)

    with open(os.path.join(args.out, "manifold_params.json"), "w") as fh:
        json.dump({"params": PARAMS, "variants": VARIANTS, "palette": PALETTE,
                   "max_visible_slope_deg": round(buf["max_slope"], 2)}, fh, indent=2)
    print(f"max visible slope {buf['max_slope']:.1f} deg < camera elevation "
          f"{PARAMS['camera']['elevation_deg']} deg (no self-occlusion)")


if __name__ == "__main__":
    main()
