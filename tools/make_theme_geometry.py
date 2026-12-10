"""Theme 1 illustration: heterogeneous 3D objects -> patch primitives -> deviation functions.

Writes assets/img/illustrations/theme-geometry.svg (vector layout with embedded WebP renders).
Needs numpy, Pillow and scikit-image (marching cubes):  pip install numpy pillow scikit-image
Run from the repository root:  python3 tools/make_theme_geometry.py

The three objects are simple procedural stand-ins (signed-distance models), not scanned data:
a molar tooth (healthcare), a spur gear (mechanical product) and a bunny (freeform shape).
Their coloured surface patches use the same colours as the primitive clusters they belong to.
"""
import base64
import io
import math
import os

import numpy as np
from PIL import Image
from skimage.measure import marching_cubes

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "img", "illustrations", "theme-geometry.svg")

BURGUNDY, WINE, DUSTY_ROSE, SOFT_ROSE = "#351018", "#6D1E21", "#A65D63", "#D4A0A2"
DEEP_SLATE, MIST, PALE_BLUE, CREAM = "#526B7C", "#90A1B2", "#C2CFD8", "#E1D5C5"
MUTED = "#66585A"
CLUSTER = [DEEP_SLATE, WINE, MIST, SOFT_ROSE]     # one colour per primitive cluster
SS = 3                                             # supersampling for the renders


def rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


# ---------------------------------------------------------------------------
# Signed-distance models
# ---------------------------------------------------------------------------
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def ellipsoid(X, Y, Z, c, r):
    q = np.sqrt(((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2)
    return (q - 1) * min(r)


def capsule(X, Y, Z, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    ba = b - a
    P = np.stack([X - a[0], Y - a[1], Z - a[2]], -1)
    t = np.clip((P @ ba) / (ba @ ba), 0, 1)
    d = np.linalg.norm(P - t[..., None] * ba, axis=-1)
    return d - (ra + (rb - ra) * t)


def bunny(X, Y, Z):
    d = ellipsoid(X, Y, Z, (-0.15, 0, -0.05), (0.95, 0.68, 0.70))                     # body
    d = smin(d, ellipsoid(X, Y, Z, (0.78, 0, 0.42), (0.42, 0.38, 0.38)), 0.22)       # head
    d = smin(d, ellipsoid(X, Y, Z, (1.12, 0, 0.30), (0.16, 0.16, 0.14)), 0.12)       # muzzle
    for s in (-1, 1):
        d = smin(d, capsule(X, Y, Z, (0.70, 0.14 * s, 0.70), (0.22, 0.34 * s, 1.50), 0.17, 0.13), 0.12)  # ears
        d = smin(d, ellipsoid(X, Y, Z, (0.50, 0.30 * s, -0.58), (0.30, 0.15, 0.13)), 0.18)               # front paws
        d = smin(d, ellipsoid(X, Y, Z, (-0.45, 0.48 * s, -0.55), (0.48, 0.20, 0.22)), 0.15)              # haunches
    d = smin(d, ellipsoid(X, Y, Z, (-1.08, 0, 0.12), (0.20, 0.20, 0.20)), 0.10)      # tail
    return d


def tooth(X, Y, Z):
    e = 4.0   # rounded-box crown (superellipsoid)
    q = (np.abs(X / 0.95) ** e + np.abs(Y / 0.85) ** e + np.abs((Z - 0.25) / 0.55) ** e) ** (1 / e)
    d = (q - 1) * 0.55
    for cx in (-0.42, 0.42):
        for cy in (-0.36, 0.36):
            d = smin(d, ellipsoid(X, Y, Z, (cx, cy, 0.72), (0.36, 0.34, 0.26)), 0.16)   # cusps
    d = np.maximum(d, -ellipsoid(X, Y, Z, (0, 0, 0.98), (0.75, 0.12, 0.22)))           # central fissure
    for cx, tip in ((-0.48, -0.62), (0.48, 0.62)):
        d = smin(d, capsule(X, Y, Z, (cx, 0, -0.10), (tip, 0, -1.55), 0.36, 0.10), 0.22)  # roots
    return d


def gear(X, Y, Z):
    r = np.sqrt(X ** 2 + Y ** 2)
    th = np.arctan2(Y, X)
    teeth = 14
    prof = 0.88 + 0.15 * np.tanh(2.6 * np.cos(teeth * th))
    d = np.maximum(r - prof, np.abs(Z) - 0.20)                     # toothed disc
    hub = np.maximum(r - 0.42, np.abs(Z - 0.12) - 0.34)
    d = smin(d, hub, 0.05)
    d = np.maximum(d, -(r - 0.20))                                  # bore
    for k in range(5):                                              # lightening holes
        a = 2 * math.pi * k / 5
        h = np.sqrt((X - 0.62 * math.cos(a)) ** 2 + (Y - 0.62 * math.sin(a)) ** 2) - 0.11
        d = np.maximum(d, -h)
    return d


def mesh(sdf, lo, hi, n=72):
    xs = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    D = sdf(X, Y, Z)
    sp = [(hi[i] - lo[i]) / (n - 1) for i in range(3)]
    v, fc, nrm, _ = marching_cubes(D, 0.0, spacing=sp)
    v = v + np.array(lo)
    return v, fc, -nrm


# ---------------------------------------------------------------------------
# Patches: k-means on vertex positions + normals
# ---------------------------------------------------------------------------
def patches(v, nrm, k, seed):
    rng = np.random.default_rng(seed)
    F = np.hstack([v, 0.35 * nrm])
    C = F[rng.choice(len(F), k, replace=False)]
    for _ in range(25):
        lab = np.argmin(((F[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C = np.array([F[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return lab


# ---------------------------------------------------------------------------
# Z-buffer rasteriser with Gouraud shading and patch boundaries
# ---------------------------------------------------------------------------
def rot(ax, ay, az):
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def render(v, fc, nrm, vcol, R, W, H, pad=0.06, patch=None, edge=None, gloss=0.35):
    """Return an RGBA PIL image (W x H) of the mesh. vcol: per-vertex RGB (0-255)."""
    W2, H2 = W * SS, H * SS
    p = v @ R.T
    n = nrm @ R.T
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    mn, mx = p[:, :2].min(0), p[:, :2].max(0)
    s = min(W2 * (1 - 2 * pad) / (mx[0] - mn[0]), H2 * (1 - 2 * pad) / (mx[1] - mn[1]))
    off = np.array([W2, H2]) / 2 - s * (mn + mx) / 2
    sx = p[:, 0] * s + off[0]
    sy = H2 - (p[:, 1] * s + off[1])
    z = p[:, 2]
    L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
    Hh = L + np.array([0, 0, 1]); Hh /= np.linalg.norm(Hh)
    lam = np.clip(n @ L, 0, 1)
    spec = np.clip(n @ Hh, 0, 1) ** 28
    rim = (1 - np.clip(n[:, 2], 0, 1)) ** 2
    shade = 0.42 + 0.58 * lam
    col = vcol * shade[:, None] + 255 * (gloss * spec)[:, None] - 30 * rim[:, None]
    col = np.clip(col, 0, 255)

    img = np.zeros((H2, W2, 3)); zb = np.full((H2, W2), -np.inf); pid = np.full((H2, W2), -1)
    lab = patch if patch is not None else np.zeros(len(v), int)
    for tri in fc:
        a, b, c = tri
        xs, ys = sx[tri], sy[tri]
        x0, x1 = int(max(0, math.floor(xs.min()))), int(min(W2 - 1, math.ceil(xs.max())))
        y0, y1 = int(max(0, math.floor(ys.min()))), int(min(H2 - 1, math.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        zz = w0 * z[a] + w1 * z[b] + w2 * z[c]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        m &= zz > sub
        if not m.any():
            continue
        sub[m] = zz[m]
        cc = w0[..., None] * col[a] + w1[..., None] * col[b] + w2[..., None] * col[c]
        img[y0:y1 + 1, x0:x1 + 1][m] = cc[m]
        W_ = np.stack([w0, w1, w2], -1)
        pid[y0:y1 + 1, x0:x1 + 1][m] = lab[tri][np.argmax(W_, -1)][m]

    cover = np.isfinite(zb)
    if edge is not None and patch is not None:      # patch boundaries
        e = np.zeros_like(cover)
        e[:, 1:] |= (pid[:, 1:] != pid[:, :-1]) & cover[:, 1:] & cover[:, :-1]
        e[1:, :] |= (pid[1:, :] != pid[:-1, :]) & cover[1:, :] & cover[:-1, :]
        img[e] = img[e] * 0.55 + rgb(edge) * 0.45
    rgba = np.dstack([np.clip(img, 0, 255), cover * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA").resize((W, H), Image.LANCZOS)


def object_render(sdf, lo, hi, R, W, H, k, coloured, seed, n=96):
    v, fc, nrm = mesh(sdf, lo, hi, n)
    lab = patches(v, nrm, k, seed)
    base = rgb("#DDE3E8")
    vcol = np.tile(base, (len(v), 1))
    for pidx, ci in coloured.items():
        vcol[lab == pidx] = rgb(CLUSTER[ci]) * 0.80 + base * 0.20
    return render(v, fc, nrm, vcol, R, W, H, patch=lab, edge="#3F5363")


def deviation_render(seed, W, H):
    rng = np.random.default_rng(seed)
    u = np.linspace(-1, 1, 46)
    U, V = np.meshgrid(u, u, indexing="ij")
    Zf = np.zeros_like(U)
    for _ in range(5):
        cx, cy = rng.uniform(-0.65, 0.65, 2)
        Zf += rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * np.exp(-((U - cx) ** 2 + (V - cy) ** 2) / 0.12)
    Zf /= np.abs(Zf).max()
    mask = np.ones_like(U, bool)       # square parameter domain of the patch
    v = np.stack([U, V, 0.55 * Zf], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    fc = []
    for i in range(45):
        for j in range(45):
            if mask[i:i + 2, j:j + 2].all():
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                fc += [(a, b, c), (a, c, d)]
    fc = np.array(fc)
    # normals from the height field
    gz_u, gz_v = np.gradient(0.55 * Zf, u, u)
    nrm = np.stack([-gz_u, -gz_v, np.ones_like(Zf)], -1).reshape(-1, 3)
    zf = Zf.reshape(-1)
    lo_c, mid, hi_c = rgb(DEEP_SLATE), np.array([236, 232, 230.0]), rgb(WINE)
    t = np.clip(zf, -1, 1)[:, None]
    vcol = np.where(t > 0, mid * (1 - t) + hi_c * t, mid * (1 + t) + lo_c * (-t))
    return render(v, fc, nrm, vcol, rot(-0.95, 0.0, 0.62), W, H, pad=0.03, gloss=0.15)


def embed(img, x, y, w, h):
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=88, method=6)
    data = base64.b64encode(buf.getvalue()).decode()
    return (f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
            f'href="data:image/webp;base64,{data}"/>')


def arrow(x, y, length, col, direction=1, h=10):
    """Block arrow pointing right (direction=1) or left (-1), centred on y."""
    t = h * 0.45
    if direction == 1:
        pts = [(x, y - t), (x + length - h, y - t), (x + length - h, y - h), (x + length, y),
               (x + length - h, y + h), (x + length - h, y + t), (x, y + t)]
    else:
        pts = [(x + length, y - t), (x + h, y - t), (x + h, y - h), (x, y),
               (x + h, y + h), (x + h, y + t), (x + length, y + t)]
    return '<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'Z" fill="{col}"/>'


def main():
    W, H = 480, 300
    RS = 2   # raster scale relative to the viewBox (crisp on high-density screens)
    body = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

    # column titles
    for x, label in ((80, "Heterogeneous objects"), (258, "Latent shape manifold"), (408, "Deviation functions")):
        body.append(f'<text x="{x}" y="22" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                    f'font-size="12" font-weight="600" fill="{MUTED}">{label}</text>')

    # 1. objects (healthcare / mechanical / freeform), patches coloured by cluster
    objs = [
        (tooth, (-1.25, -1.1, -1.75), (1.25, 1.1, 1.25), rot(-1.25, 0.0, 0.45), 9, {1: 0, 4: 1, 6: 2}, 3),
        (gear, (-1.2, -1.2, -0.35), (1.2, 1.2, 0.6), rot(-0.95, 0.0, 0.35), 10, {2: 0, 5: 3, 8: 2}, 5),
        (bunny, (-1.45, -0.85, -0.95), (1.45, 0.85, 1.80), rot(-1.35, 0.0, -0.55), 12, {1: 1, 4: 0, 7: 3, 10: 2}, 2),
    ]
    slots = [(18, 34, 124, 80), (14, 120, 132, 82), (16, 206, 128, 88)]
    for (sdf, lo, hi, R, k, col, seed), (x, y, w, h) in zip(objs, slots):
        im = object_render(sdf, lo, hi, R, w * RS, h * RS, k, col, seed, n=140 if sdf is gear else 96)
        body.append(embed(im, x, y, w, h))

    # arrow: objects -> primitive space
    body.append(arrow(152, 162, 28, DUSTY_ROSE, 1, 11))

    # 2. latent manifold: a curved sheet; patch primitives form clusters on it
    def mz(u, t):
        return 0.42 * np.sin(1.9 * u + 0.3) - 0.30 * t * t + 0.12 * u * t

    def mp(u, t):        # (u, t) in [-1, 1]^2 -> screen
        return 260 + 52 * u + 14 * t, 168 + 52 * t - 56 * mz(u, t)

    def poly(pts):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    ss = np.linspace(-1, 1, 41)
    outline = ([mp(u, -1) for u in ss] + [mp(1, t) for t in ss] +
               [mp(u, 1) for u in ss[::-1]] + [mp(-1, t) for t in ss[::-1]])
    body.append(f'<polygon points="{poly(outline)}" fill="url(#mfill)" stroke="{DEEP_SLATE}" '
                f'stroke-opacity="0.55" stroke-width="1"/>')
    for g in np.linspace(-1, 1, 9)[1:-1]:
        body.append(f'<polyline points="{poly([mp(g, t) for t in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.18" stroke-width="0.7"/>')
        body.append(f'<polyline points="{poly([mp(u, g) for u in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.18" stroke-width="0.7"/>')
    rng = np.random.default_rng(7)
    cen = [(-0.52, -0.55), (0.48, -0.50), (-0.50, 0.50), (0.50, 0.52)]
    ang = np.linspace(0, 2 * np.pi, 60)
    for (cu, ct), c in zip(cen, CLUSTER):
        ring = [mp(cu + 0.36 * math.cos(q), ct + 0.30 * math.sin(q)) for q in ang]
        body.append(f'<polygon points="{poly(ring)}" fill="{c}" fill-opacity="0.08" stroke="{c}" stroke-width="1.3"/>')
        for du, dt in rng.normal(0, 1, (30, 2)) * [0.13, 0.11]:
            if (du / 0.33) ** 2 + (dt / 0.27) ** 2 < 1:
                x, y = mp(cu + du, ct + dt)
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="{c}" fill-opacity="0.9"/>')
    hi_pts = [mp(0.60, -0.45), mp(0.62, 0.58)]
    for x, y in hi_pts:
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{BURGUNDY}" stroke="#fff" stroke-width="1.5"/>')

    # encode / decode arrows
    body.append(arrow(330, 150, 22, DUSTY_ROSE, 1, 9))
    body.append(arrow(330, 175, 22, DUSTY_ROSE, -1, 9))

    # 3. deviation functions on two patches, linked to the highlighted primitives
    for (x, y), seed, (hx, hy) in (((356, 44), 11, hi_pts[0]), ((356, 176), 4, hi_pts[1])):
        im = deviation_render(seed, 104 * RS, 92 * RS)
        body.append(embed(im, x, y, 104, 92))
        body.append(f'<rect x="{x + 108}" y="{y + 18}" width="5" height="56" rx="2.5" fill="url(#cbar)"/>')
        body.append(f'<path d="M{hx + 6},{hy} C {hx + 30},{hy} {x - 4},{y + 46} {x + 10},{y + 46}" fill="none" '
                    f'stroke="{BURGUNDY}" stroke-width="1" stroke-dasharray="3 3"/>')

    body.insert(0, '<defs><linearGradient id="cbar" x1="0" y1="1" x2="0" y2="0">'
                   f'<stop offset="0" stop-color="{DEEP_SLATE}"/><stop offset=".5" stop-color="#F8F6F4"/>'
                   f'<stop offset="1" stop-color="{WINE}"/></linearGradient>'
                   '<linearGradient id="mfill" x1="0" y1="0" x2="0" y2="1">'
                   f'<stop offset="0" stop-color="{PALE_BLUE}" stop-opacity="0.45"/>'
                   f'<stop offset="1" stop-color="{CREAM}" stop-opacity="0.35"/></linearGradient></defs>')

    title = "From heterogeneous 3D objects to patch primitives and deviation functions"
    desc = ("A molar tooth, a spur gear and a bunny, each divided into surface patches. Coloured patches "
            "are mapped to a curved latent manifold, where they form four clusters of primitives; two "
            "highlighted primitives are linked to deviation functions defined on their patches.")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">\n'
           f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")
    with open(OUT, "w") as fh:
        fh.write(svg)
    print(f"{OUT}: {os.path.getsize(OUT) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
