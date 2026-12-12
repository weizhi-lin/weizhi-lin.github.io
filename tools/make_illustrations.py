#!/usr/bin/env python3
"""Generate the site's conceptual SVG illustrations in the site palette.

These are *schematic* drawings (no research data, no results). They are meant
to communicate the research identity and can be replaced at any time with
real figures.

Usage:  python3 tools/make_illustrations.py
Writes: assets/img/illustrations/theme-individualized.svg and theme-monitoring.svg
(the hero and Theme 1 figures come from tools/make_theme_geometry.py)
Requires: numpy
"""
import math
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "img", "illustrations")

# Site palette (burgundy & mist). The old role names are kept so the drawing code
# is unchanged; each now points at the palette colour for that role.
BURGUNDY = "#351018"    # primary text / emphasis
WINE = "#6D1E21"        # main contribution
DUSTY_ROSE = "#A65D63"  # human interaction
SOFT_ROSE = "#D4A0A2"   # secondary emphasis
DEEP_SLATE = "#526B7C"  # modeling / inference
MIST = "#90A1B2"        # geometry / sensing
PALE_BLUE = "#C2CFD8"   # supporting structure
CREAM = "#E1D5C5"       # context / background

SLATE = DEEP_SLATE      # models, reference objects, axes marks
BLUE = MIST             # geometry, related cases
TEAL = "#A7B8C5"        # supporting fills (pale blue, one step darker for visibility)
CORAL = WINE            # target / main contribution
ORANGE = DUSTY_ROSE     # secondary emphasis (change point, tangent plane)
PURPLE = SOFT_ROSE
GRAY = "#9A9192"
INK = BURGUNDY


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def rgb2hex(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def mix(a, b, t):
    return rgb2hex(hex2rgb(a) * (1 - t) + hex2rgb(b) * t)


def shade(base, k):
    """k in [0,1]: 0 = darkest, 1 = lightest."""
    c = hex2rgb(base)
    dark = c * 0.70 + hex2rgb(INK) * 0.06
    light = c * 0.55 + 255 * 0.45
    return rgb2hex(dark * (1 - k) + light * k)


def f(x):
    return f"{x:.1f}"


def svg_doc(w, h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="t d">\n<title id="t">{title}</title>\n'
            f'<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")


# --------------------------------------------------------------------------
# Theme 2: small-sample learning & individualized inference
# --------------------------------------------------------------------------
def theme_individual():
    w, h = 480, 300
    x0, x1, y0, y1 = 48, 448, 40, 250
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 120)

    def X(v):
        return x0 + v * (x1 - x0)

    def Y(v):
        return y1 - v * (y1 - y0)

    mean = 0.22 + 0.40 * t + 0.07 * np.sin(2 * np.pi * t)
    body = [f'<rect width="{w}" height="{h}" fill="#fff"/>',
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{y0 - 10}" x2="{x0}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>']
    # related individuals
    for k in range(7):
        c = rng.normal(0, 0.045, 3)
        curve = mean + c[0] + c[1] * t + c[2] * np.sin(3 * np.pi * t + k)
        body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t, curve)) +
                    f'" fill="none" stroke="{BLUE}" stroke-opacity="0.45" stroke-width="1.2"/>')
    body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t, mean)) +
                f'" fill="none" stroke="{SLATE}" stroke-width="2.4"/>')
    # target: partial observations + individualized prediction with band
    target = mean + 0.10 + 0.08 * np.sin(2.4 * np.pi * t + 0.6) * t
    cut = 0.42
    m = t >= cut
    band = 0.025 + 0.12 * (t[m] - cut)
    upper = [f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m], target[m] + band)]
    lower = [f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m][::-1], (target[m] - band)[::-1])]
    body.append('<path d="M' + " L".join(upper + lower) + f'Z" fill="{TEAL}" fill-opacity="0.45"/>')
    body.append('<polyline points="' + " ".join(f"{f(X(a))},{f(Y(b))}" for a, b in zip(t[m], target[m])) +
                f'" fill="none" stroke="{CORAL}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    obs_t = np.sort(rng.uniform(0.02, cut, 14))
    obs = np.interp(obs_t, t, target) + rng.normal(0, 0.014, obs_t.size)
    for a, b in zip(obs_t, obs):
        body.append(f'<circle cx="{f(X(a))}" cy="{f(Y(b))}" r="3.6" fill="{CORAL}"/>')
    body.append(f'<line x1="{f(X(cut))}" y1="{y0 - 10}" x2="{f(X(cut))}" y2="{y1}" stroke="{ORANGE}" '
                f'stroke-width="1.4" stroke-dasharray="3 4"/>')
    return svg_doc(w, h, body, "Individualized prediction from shared structure",
                   "Thin curves from related individuals and their shared mean; a target individual "
                   "with a few early observations and an individualized forecast with an uncertainty band.")


# --------------------------------------------------------------------------
# Theme 3: statistical process monitoring & quality control
# --------------------------------------------------------------------------
def theme_monitoring():
    w, h = 480, 300
    x0, x1, y0, y1 = 48, 448, 40, 250
    rng = np.random.default_rng(3)
    n = 34
    shift = 23
    vals = np.clip(rng.normal(0.36, 0.11, n), 0.08, 0.68)
    vals[shift:] += np.linspace(0.25, 0.55, n - shift) + np.abs(rng.normal(0, 0.08, n - shift))
    ucl = 0.78

    def X(i):
        return x0 + 10 + i * (x1 - x0 - 20) / (n - 1)

    def Y(v):
        return y1 - v / 1.3 * (y1 - y0)

    body = [f'<rect width="{w}" height="{h}" fill="#fff"/>',
            f'<rect x="{x0}" y="{f(Y(ucl))}" width="{x1 - x0}" height="{f(y1 - Y(ucl))}" fill="{TEAL}" fill-opacity="0.25"/>',
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{y0 - 10}" x2="{x0}" y2="{y1}" stroke="{GRAY}" stroke-width="1"/>',
            f'<line x1="{x0}" y1="{f(Y(ucl))}" x2="{x1}" y2="{f(Y(ucl))}" stroke="{CORAL}" stroke-width="1.4" stroke-dasharray="7 5"/>',
            f'<line x1="{f(X(shift - 0.5))}" y1="{y0 - 10}" x2="{f(X(shift - 0.5))}" y2="{y1}" stroke="{ORANGE}" stroke-width="1.4" stroke-dasharray="3 4"/>']
    body.append('<polyline points="' + " ".join(f"{f(X(i))},{f(Y(v))}" for i, v in enumerate(vals)) +
                f'" fill="none" stroke="{SLATE}" stroke-opacity="0.55" stroke-width="1.2"/>')
    for i, v in enumerate(vals):
        if v > ucl:
            body.append(f'<circle cx="{f(X(i))}" cy="{f(Y(v))}" r="4.4" fill="{CORAL}" stroke="#fff" stroke-width="1.2"/>')
        else:
            body.append(f'<circle cx="{f(X(i))}" cy="{f(Y(v))}" r="3.6" fill="{SLATE}" stroke="#fff" stroke-width="1"/>')
    # small profile glyphs: in-control vs shifted functional profile
    for gx, col, amp in ((92, BLUE, 0.0), (330, CORAL, 1.0)):
        tt = np.linspace(0, 1, 40)
        prof = np.sin(2 * np.pi * tt) * 0.5 + amp * 0.6 * np.exp(-((tt - 0.65) / 0.08) ** 2)
        body.append(f'<rect x="{gx - 6}" y="16" width="92" height="44" rx="6" fill="#fff" stroke="{GRAY}" stroke-opacity="0.5"/>')
        body.append('<polyline points="' + " ".join(f"{f(gx + a * 80)},{f(38 - b * 14)}" for a, b in zip(tt, prof)) +
                    f'" fill="none" stroke="{col}" stroke-width="1.6"/>')
    return svg_doc(w, h, body, "Monitoring statistic with a detected process change",
                   "A control chart: in-control points in slate inside a pale-blue band, a dashed control "
                   "limit, a change point marked in rose, and out-of-control points in wine red. Two "
                   "small inset profiles contrast an in-control and a shifted functional profile.")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("theme-individualized", theme_individual), ("theme-monitoring", theme_monitoring)]:
        path = os.path.join(OUT, name + ".svg")
        with open(path, "w") as fh:
            fh.write(fn())
        print(f"{path}: {os.path.getsize(path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
