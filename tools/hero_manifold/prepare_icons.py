"""Prepare the hero icons (data illustrations made by Weizhi Lin) for the website.

Inputs in icons_src/ (the original files, unchanged):
  brain_fmri.gif           brain surface, fMRI-like colour field changing over time (white bg)
  terrain_temperature.gif  terrain height map, temperature field changing over time  (white bg)
  brain.webp    still brain surface (earlier version, not used at present)
  terrain.webp  terrain geometry                        (not used on the site at present)
  hippocampus.gif   hippocampus surface mesh, rotating (white background)
  terrain_map.webp  still terrain height map (earlier version, not used at present)
  dental.webp   dental model: design / scan / deviation (transparent, with labels)
  signals.gif   biosensing signals, animated            (white background)

For each one this script removes the background, softens the outer boundary so it blends into
the page, trims to the content, and writes WebP files to assets/img/hero/. Global transparency
and placement are set in CSS (assets/css/site.css, .hero__icon), so they can be tuned without
re-running this.

Run from the repository root:  python3 tools/hero_manifold/prepare_icons.py   (needs Pillow, NumPy)
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "icons_src")
OUT = os.path.join(HERE, "..", "..", "assets", "img", "hero")

FEATHER = 2.5          # px, Gaussian softening of object boundaries
WHITE_THRESHOLD = 236  # a pixel is "background-white" if all channels are at least this


def background_mask(rgb, thr=WHITE_THRESHOLD):
    """Near-white pixels connected to the image border (so white highlights inside the object
    are kept)."""
    near = (rgb.min(-1) >= thr).astype(np.uint8) * 255
    m = Image.fromarray(near, "L").copy()      # a copy: flood fill does not modify array-backed images
    h, w = near.shape
    border = [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)] + \
             [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]
    for xy in border:
        if m.getpixel(xy) == 255:
            ImageDraw.floodfill(m, xy, 128)
    return np.asarray(m) == 128


def decontaminate(rgb, a):
    """Remove the white that was mixed into partly transparent edge pixels."""
    a3 = np.clip(a, 1e-3, 1)[..., None]
    return np.clip((rgb - (1 - a3) * 255.0) / a3, 0, 255)


def cut_out(rgb):
    """Object on white -> RGBA with a soft boundary."""
    obj = ~background_mask(rgb)
    m = Image.fromarray(obj.astype(np.uint8) * 255, "L").filter(ImageFilter.MinFilter(3))
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(FEATHER))).astype(float) / 255
    out = decontaminate(rgb.astype(float), a)
    return np.dstack([out, a * 255]).astype(np.uint8)


def color_to_alpha(rgb, floor=0.04):
    """Thin dark lines on white -> RGBA (exact inverse of compositing onto white)."""
    rgb = rgb.astype(float)
    a = ((255 - rgb) / 255).max(-1)
    a = np.clip((a - floor) / (1 - floor), 0, 1)      # off-white paper -> fully transparent
    out = decontaminate(rgb, a)
    return np.dstack([out, a * 255]).astype(np.uint8)


def edge_fade(rgba, left=0.0, right=0.0, top=0.0, bottom=0.0):
    """Fade the alpha towards the given sides (fractions of the width/height)."""
    h, w = rgba.shape[:2]
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]

    def ramp(t, f):
        if f <= 0:
            return np.ones_like(t)
        s = np.clip(t / f, 0, 1)
        return s * s * (3 - 2 * s)
    f = ramp(x, left) * ramp(1 - x, right) * ramp(y, top) * ramp(1 - y, bottom)
    out = rgba.copy()
    out[..., 3] = (out[..., 3] * f).astype(np.uint8)
    return out


def trim(rgba, pad=8):
    ys, xs = np.where(rgba[..., 3] > 3)
    y0, y1 = max(0, ys.min() - pad), min(rgba.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(rgba.shape[1], xs.max() + pad + 1)
    return rgba[y0:y1, x0:x1]


def save(rgba, name):
    path = os.path.join(OUT, name)
    Image.fromarray(rgba, "RGBA").save(path, "WEBP", quality=90, alpha_quality=100, method=6)
    print(f"{name:28s} {rgba.shape[1]}x{rgba.shape[0]}  {os.path.getsize(path) / 1024:.0f} KB")


def animated_cutout(name, out, step=3, fade=0.0, pad=8, scale=0.8):
    """GIF on white -> transparent animated WebP + still. One alpha mask (union over frames) and
    one crop for every frame, so the outline stays put while the colour field changes."""
    gif = Image.open(os.path.join(SRC, name))
    keep = list(range(0, gif.n_frames, step))
    rgb = []
    for k in keep:
        gif.seek(k)
        rgb.append(np.asarray(gif.convert("RGB")))
    obj = np.any([~background_mask(f) for f in rgb], axis=0)
    m = Image.fromarray(obj.astype(np.uint8) * 255, "L").filter(ImageFilter.MinFilter(3))
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(FEATHER))).astype(float) / 255
    ys, xs = np.where(a > 3 / 255)
    box = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    frames = []
    for f in rgb:
        rgba = np.dstack([decontaminate(f.astype(float), a), a * 255]).astype(np.uint8)[box]
        if fade:
            rgba = edge_fade(rgba, left=fade, right=fade, top=fade, bottom=fade)
        fr = Image.fromarray(rgba, "RGBA")
        if scale != 1:
            fr = fr.resize((round(fr.width * scale), round(fr.height * scale)), Image.LANCZOS)
        frames.append(fr)
    path = os.path.join(OUT, out + ".webp")
    frames[0].save(path, "WEBP", save_all=True, append_images=frames[1:],
                   duration=gif.info.get("duration", 80) * step, loop=0,
                   quality=72, alpha_quality=80, method=4)
    print(f"{out + '.webp':28s} {frames[0].width}x{frames[0].height}  {len(frames)} frames  "
          f"{os.path.getsize(path) / 1024:.0f} KB")
    save(np.asarray(frames[0]), out + "-still.webp")


def main():
    os.makedirs(OUT, exist_ok=True)

    animated_cutout("brain_fmri.gif", "hero-brain")

    # hippocampus: a few rotating views -> animated WebP on one shared crop, plus a still frame
    gif = Image.open(os.path.join(SRC, "hippocampus.gif"))
    cut = []
    for k in range(gif.n_frames):
        gif.seek(k)
        cut.append(cut_out(np.asarray(gif.convert("RGB"))))
    a = np.max([c[..., 3] for c in cut], axis=0)
    ys, xs = np.where(a > 3)
    box = (slice(max(0, ys.min() - 8), ys.max() + 9), slice(max(0, xs.min() - 8), xs.max() + 9))
    frames = [Image.fromarray(c[box], "RGBA") for c in cut]
    path = os.path.join(OUT, "hero-hippocampus.webp")
    frames[0].save(path, "WEBP", save_all=True, append_images=frames[1:],
                   duration=gif.info.get("duration", 500), loop=0, quality=88, alpha_quality=90, method=4)
    print(f"{'hero-hippocampus.webp':28s} {frames[0].width}x{frames[0].height}  {len(frames)} frames  "
          f"{os.path.getsize(path) / 1024:.0f} KB")
    save(np.asarray(frames[0]), "hero-hippocampus-still.webp")

    # terrain height map: a square tile; soften all four sides so it has no hard frame
    animated_cutout("terrain_temperature.gif", "hero-terrain-map", fade=0.16, pad=0)

    dental = np.asarray(Image.open(os.path.join(SRC, "dental.webp")).convert("RGBA"))
    body = dental[150:560]                                  # drop the labels above the models
    for name, (x0, x1) in (("design", (150, 630)), ("scan", (824, 1300)), ("deviation", (1498, 1975))):
        save(trim(body[:, x0:x1]), f"hero-dental-{name}.webp")

    # signals: animated (traces drawn over time) + a still frame for reduced-motion visitors
    gif = Image.open(os.path.join(SRC, "signals.gif"))
    frames, durations = [], []
    step = 2                                                 # every 2nd frame keeps the file small
    for k in list(range(0, gif.n_frames, step)) + ([gif.n_frames - 1] if (gif.n_frames - 1) % step else []):
        gif.seek(k)
        rgba = color_to_alpha(np.asarray(gif.convert("RGB")))
        frames.append(Image.fromarray(edge_fade(rgba, left=0.06, right=0.06), "RGBA"))
        durations.append(gif.info.get("duration", 50) * step)
    durations[-1] = 2500                                     # hold the finished traces before looping
    path = os.path.join(OUT, "hero-signals.webp")
    frames[0].save(path, "WEBP", save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, quality=80, alpha_quality=80, method=4)   # method 2: fast for 90 frames
    print(f"{'hero-signals.webp':28s} {frames[0].width}x{frames[0].height}  {len(frames)} frames  "
          f"{os.path.getsize(path) / 1024:.0f} KB")
    save(np.asarray(frames[-1]), "hero-signals-still.webp")


if __name__ == "__main__":
    main()
