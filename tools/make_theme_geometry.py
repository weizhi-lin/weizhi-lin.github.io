"""Homepage hero and Theme 1 illustrations: heterogeneous 3D objects -> surface patches ->
latent shape manifold.

Writes assets/img/illustrations/hero-shape-manifold.svg and theme-geometry.svg (vector layout
with embedded WebP renders).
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

DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "img", "illustrations")

BURGUNDY, WINE, DUSTY_ROSE, SOFT_ROSE = "#351018", "#6D1E21", "#A65D63", "#D4A0A2"
DEEP_SLATE, MIST, PALE_BLUE, CREAM = "#526B7C", "#90A1B2", "#C2CFD8", "#E1D5C5"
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


def gear_patches(v, nrm):
    """Gear: patches follow the part's features instead of k-means, so no patch spans a hole.
    100 = cylindrical outer face of the hub, 101 = one tooth (top and flanks), 102 = top face of
    the disc between teeth and hub, 103 = everything else."""
    r = np.hypot(v[:, 0], v[:, 1])
    th = np.arctan2(v[:, 1], v[:, 0])
    lab = np.full(len(v), 103)
    lab[(r > 0.52) & (r < 0.76) & (nrm[:, 2] > 0.7) & (v[:, 2] > 0.15)] = 102
    tooth_c = 2 * math.pi * 10 / 14      # a tooth facing the viewer
    dth = np.angle(np.exp(1j * (th - tooth_c)))
    lab[(r > 0.80) & (np.abs(dth) < math.pi / 14 * 0.9)] = 101
    lab[(r > 0.36) & (r < 0.48) & (np.abs(nrm[:, 2]) < 0.5) & (v[:, 2] > 0.18)] = 100
    return lab


def object_render(sdf, lo, hi, R, W, H, k, coloured, seed, n=96):
    v, fc, nrm = mesh(sdf, lo, hi, n)
    lab = gear_patches(v, nrm) if sdf is gear else patches(v, nrm, k, seed)
    base = rgb("#DDE3E8")
    vcol = np.tile(base, (len(v), 1))
    for pidx, ci in coloured.items():
        vcol[lab == pidx] = rgb(CLUSTER[ci]) * 0.80 + base * 0.20
    return render(v, fc, nrm, vcol, R, W, H, patch=lab, edge="#3F5363")


def patch_render(kind, colour, W, H):
    """A single extracted surface patch: an irregular piece of a curved surface."""
    u = np.linspace(-1, 1, 41)
    U, V = np.meshgrid(u, u, indexing="ij")
    Zf = {"dome": 0.55 * (1 - 0.55 * (U ** 2 + V ** 2)),
          "saddle": 0.40 * (U ** 2 - V ** 2),
          "cylinder": 0.55 * np.sqrt(np.clip(1.3 - U ** 2, 0, None)),
          "ridge": 0.35 * np.exp(-(U - 0.35 * V) ** 2 / 0.25) + 0.12 * V}[kind]
    th = np.arctan2(V, U)
    rad = 0.95 + 0.07 * np.sin(3 * th + len(kind)) + 0.04 * np.cos(5 * th)
    mask = np.sqrt(U ** 2 + V ** 2) <= rad          # irregular patch boundary
    v = np.stack([U, V, Zf], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    fc = []
    for i in range(40):
        for j in range(40):
            if mask[i:i + 2, j:j + 2].all():
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                fc += [(a, b, c), (a, c, d)]
    fc = np.array(fc)
    gz_u, gz_v = np.gradient(Zf, u, u)
    nrm = np.stack([-gz_u, -gz_v, np.ones_like(Zf)], -1).reshape(-1, 3)
    vcol = np.tile(rgb(colour) * 0.75 + rgb("#DDE3E8") * 0.25, (len(v), 1))
    return render(v, fc, nrm, vcol, rot(-0.80, 0.0, 0.6), W, H, pad=0.04, gloss=0.30, patch=np.zeros(len(v), int), edge="#3F5363")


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


def theme_figure():
    W, H = 480, 300
    RS = 2   # raster scale relative to the viewBox (crisp on high-density screens)
    body = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

    # 1. objects (healthcare / mechanical / freeform), patches coloured by cluster
    objs = [OBJECTS[n] for n in ("tooth", "gear", "bunny")]
    slots = [(18, 16, 124, 86), (12, 108, 134, 86), (14, 198, 130, 94)]
    for (sdf, lo, hi, R, k, col, seed), (x, y, w, h) in zip(objs, slots):
        im = object_render(sdf, lo, hi, R, w * RS, h * RS, k, col, seed, n=140 if sdf is gear else 96)
        body.append(embed(im, x, y, w, h))

    # arrow: objects -> primitive space
    body.append(arrow(148, 158, 28, DUSTY_ROSE, 1, 11))

    # 2. extracted surface patches, one per primitive cluster (same colours), stacked so that
    #    their links to the manifold do not cross
    order = [1, 0, 3, 2]                        # cluster index for each row, top to bottom
    pslots = [(192, 22 + 64 * r) for r in range(4)]
    for (x, y), ci in zip(pslots, order):
        body.append(embed(patch_render(PATCH_KIND[ci], CLUSTER[ci], 76 * RS, 58 * RS), x, y, 76, 58))

    # 3. latent manifold: a curved sheet; patch primitives form clusters on it
    def mz(u, t):
        return 0.42 * np.sin(1.9 * u + 0.3) - 0.30 * t * t + 0.12 * u * t

    def mp(u, t):        # (u, t) in [-1, 1]^2 -> screen
        return 405 + 56 * u + 14 * t, 162 + 64 * t - 58 * mz(u, t)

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

    # each extracted patch maps to a point in its cluster
    for (x, y), ci in zip(pslots, order):
        cu, ct = cen[ci]
        tx, ty = mp(cu - 0.05, ct + 0.02)
        sx, sy = x + 78, y + 29
        body.append(f'<path d="M{sx},{sy} C {sx + 34},{sy} {tx - 30},{ty:.1f} {tx - 5:.1f},{ty:.1f}" fill="none" '
                    f'stroke="{BURGUNDY}" stroke-opacity="0.75" stroke-width="1" stroke-dasharray="3 3"/>')
        body.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{BURGUNDY}" stroke="#fff" stroke-width="1.4"/>')

    body.insert(0, '<defs><linearGradient id="mfill" x1="0" y1="0" x2="0" y2="1">'
                   f'<stop offset="0" stop-color="{PALE_BLUE}" stop-opacity="0.45"/>'
                   f'<stop offset="1" stop-color="{CREAM}" stop-opacity="0.35"/></linearGradient></defs>')

    title = "From heterogeneous 3D objects to surface patches on a latent shape manifold"
    desc = ("A molar tooth, a spur gear and a bunny, each divided into surface patches. Four extracted "
            "patches, coloured like the patches on the objects, are mapped to clusters of primitives on a "
            "curved latent manifold.")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">\n'
           f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")
    return svg


OBJECTS = {   # sdf, bounding box, view rotation, number of patches, {patch: cluster}, k-means seed
    "tooth": (tooth, (-1.25, -1.1, -1.75), (1.25, 1.1, 1.25), rot(-1.25, 0.0, 0.45), 9, {1: 0, 4: 1, 6: 2}, 3),
    "gear": (gear, (-1.2, -1.2, -0.35), (1.2, 1.2, 0.6), rot(-0.95, 0.0, 0.35), 10, {100: 2, 101: 3}, 5),
    "bunny": (bunny, (-1.45, -0.85, -0.95), (1.45, 0.85, 1.80), rot(-1.35, 0.0, -0.55), 12,
              {1: 1, 4: 0, 7: 3, 10: 2}, 2),
}
PATCH_KIND = {0: "dome", 1: "saddle", 2: "cylinder", 3: "ridge"}


def field_render(seed, W, H):
    """A spatial field: a function (colour) defined over a freeform surface."""
    rng = np.random.default_rng(seed)
    u = np.linspace(-1, 1, 46)
    U, V = np.meshgrid(u, u, indexing="ij")
    Zf = np.zeros_like(U)
    for _ in range(4):
        cx, cy = rng.uniform(-0.6, 0.6, 2)
        Zf += rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * np.exp(-((U - cx) ** 2 + (V - cy) ** 2) / 0.14)
    Zf /= np.abs(Zf).max()
    G = 0.55 * np.sin(1.5 * U + 0.4) * np.cos(0.9 * V) + 0.25 * V ** 2    # freeform base surface
    Hs = G + 0.10 * Zf                                                     # small relief from the field
    v = np.stack([U, V, Hs], -1).reshape(-1, 3)
    idx = np.arange(U.size).reshape(U.shape)
    fc = np.array([t for i in range(45) for j in range(45) for t in
                   ((idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]), (idx[i, j], idx[i + 1, j + 1], idx[i, j + 1]))])
    gu, gv = np.gradient(Hs, u, u)
    nrm = np.stack([-gu, -gv, np.ones_like(Zf)], -1).reshape(-1, 3)
    t = np.clip(Zf.reshape(-1), -1, 1)[:, None]
    mid = np.array([238, 234, 231.0])
    vcol = np.where(t > 0, mid * (1 - t) + rgb(WINE) * t, mid * (1 + t) + rgb(DEEP_SLATE) * (-t))
    return render(v, fc, nrm, vcol, rot(-1.0, 0.0, 0.55), W, H, pad=0.03, gloss=0.25)


def hero_figure():
    """Hero: heterogeneous observations of three kinds (3D shapes, sensing signals and spatial
    fields) float above a curved latent manifold; each lands on its own point, coloured by kind,
    so the shared space visibly brings geometric and functional data together."""
    W, H = 960, 600
    RS = 2
    body = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def mz(u, t):
        return 0.45 * np.sin(2.0 * u + 0.7) - 0.30 * t * t + 0.12 * u * t

    def mp(u, t):        # (u, t) in [-1, 1]^2 -> screen
        return 480 + 340 * u + 52 * t, 470 + 78 * t - 80 * mz(u, t)

    def poly(pts):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    # manifold sheet
    ss = np.linspace(-1, 1, 61)
    outline = ([mp(u, -1) for u in ss] + [mp(1, t) for t in ss] +
               [mp(u, 1) for u in ss[::-1]] + [mp(-1, t) for t in ss[::-1]])
    body.append(f'<polygon points="{poly(outline)}" fill="url(#mfill)" stroke="{DEEP_SLATE}" '
                f'stroke-opacity="0.5" stroke-width="1.4"/>')
    for g in np.linspace(-1, 1, 17)[1:-1]:
        body.append(f'<polyline points="{poly([mp(g, t) for t in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.13" stroke-width="1"/>')
    for g in np.linspace(-1, 1, 9)[1:-1]:
        body.append(f'<polyline points="{poly([mp(u, g) for u in ss])}" fill="none" stroke="{DEEP_SLATE}" '
                    f'stroke-opacity="0.13" stroke-width="1"/>')

    # shared structure: density contours on the manifold
    mean = (0.0, 0.05)
    ang = np.linspace(0, 2 * np.pi, 90)
    for k, (ru, rt) in enumerate(((0.86, 0.66), (0.60, 0.46), (0.34, 0.26))):
        ring = [mp(mean[0] + ru * math.cos(q), mean[1] + rt * math.sin(q)) for q in ang]
        body.append(f'<polygon points="{poly(ring)}" fill="{MIST}" fill-opacity="{0.06 + 0.05 * k:.2f}" '
                    f'stroke="{MIST}" stroke-opacity="0.65" stroke-width="1.2"/>')

    # observations: kind, slot (x, y, w, h), manifold coordinates
    KIND_COL = {"shape": DEEP_SLATE, "signal": DUSTY_ROSE, "field": WINE}
    obs = [
        ("shape", "tooth", (28, 138, 160, 150), (-0.78, 0.18)),
        ("signal", 1, (196, 34, 150, 96), (-0.46, -0.42)),
        ("shape", "gear", (330, 160, 190, 128), (-0.10, 0.40)),
        ("field", 7, (440, 10, 184, 132), (0.16, -0.40)),
        ("signal", 2, (622, 176, 150, 96), (0.42, 0.22)),
        ("shape", "bunny", (768, 52, 176, 160), (0.76, -0.12)),
    ]

    # leader lines, then points
    for kind, _, (x, y, w, h), (u, t) in obs:
        px, py = mp(u, t)
        body.append(f'<path d="M{x + w / 2:.1f},{y + h - 4:.1f} L{px:.1f},{py - 9:.1f}" stroke="{KIND_COL[kind]}" '
                    f'stroke-opacity="0.6" stroke-width="1.4" stroke-dasharray="5 5" fill="none"/>')
    for kind, _, _, (u, t) in obs:
        px, py = mp(u, t)
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{KIND_COL[kind]}" stroke="#fff" stroke-width="2.6"/>')
    # a few more, unlabelled observations of each kind (small samples)
    for (u, t), kind in (((-0.55, 0.42), "signal"), ((-0.28, 0.02), "shape"), ((0.30, 0.05), "field"),
                         ((0.58, -0.38), "shape"), ((0.08, 0.50), "signal")):
        px, py = mp(u, t)
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{KIND_COL[kind]}" fill-opacity="0.55" '
                    f'stroke="#fff" stroke-width="1.6"/>')

    # draw the observations
    tt_ = np.linspace(0, 1, 80)
    for kind, ref, (x, y, w, h), _ in obs:
        if kind == "shape":
            sdf, lo, hi, R, k, col, seed = OBJECTS[ref]
            im = object_render(sdf, lo, hi, R, w * RS, h * RS, k, {}, seed, n=150 if sdf is gear else 110)
            body.append(embed(im, x, y, w, h))
        elif kind == "field":
            body.append(embed(field_render(ref, w * RS, h * RS), x, y, w, h))
        else:   # a bundle of sensing signals over light axes
            rng = np.random.default_rng(ref)
            x0, x1, yb = x + 10, x + w - 6, y + h - 12
            body.append(f'<path d="M{x0},{y + 6} L{x0},{yb} L{x1},{yb}" fill="none" stroke="{PALE_BLUE}" stroke-width="1.6"/>')
            base_ph = rng.uniform(0, 2 * np.pi)
            for j in range(5):
                a1, ph, sh = rng.uniform(0.7, 1.1), rng.uniform(-0.5, 0.5), rng.uniform(-0.06, 0.06)
                if ref == 1:   # peak-shaped responses (e.g. a sensor sweep)
                    yy = (a1 * np.exp(-((tt_ - 0.35 - sh) / 0.14) ** 2)
                          + 0.22 * np.sin(2 * np.pi * 2.2 * tt_ + base_ph + ph) + 0.45 * tt_)
                else:          # oscillating, slowly drifting signals (e.g. a monitoring stream)
                    yy = (0.55 + 0.38 * a1 * np.sin(2 * np.pi * (3.2 + 4 * sh) * tt_ + ph) * np.exp(-1.3 * tt_)
                          + 0.35 * tt_ ** 2)
                pts = [(x0 + 6 + (x1 - x0 - 10) * a, yb - 10 - 40 * b) for a, b in zip(tt_, yy)]
                op, sw = (1.0, 2.4) if j == 0 else (0.45, 1.3)
                body.append(f'<polyline points="{poly(pts)}" fill="none" stroke="{DUSTY_ROSE}" stroke-opacity="{op}" '
                            f'stroke-width="{sw}" stroke-linecap="round"/>')

    body.insert(0, '<defs><linearGradient id="mfill" x1="0" y1="0" x2="0" y2="1">'
                   f'<stop offset="0" stop-color="{PALE_BLUE}" stop-opacity="0.45"/>'
                   f'<stop offset="1" stop-color="{CREAM}" stop-opacity="0.40"/></linearGradient></defs>')
    title = "Geometric and functional observations on a shared latent manifold"
    desc = ("Heterogeneous observations float above a curved latent manifold: 3D shapes (a molar tooth, a "
            "gear and a bunny), bundles of sensing signals, and a spatial field over a surface. Each lands "
            "on its own point, coloured by data type, inside shared density contours.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    import sys
    which = sys.argv[1:] or ["hero", "theme"]
    for name, fn, fname in (("hero", hero_figure, "hero-shape-manifold.svg"),
                            ("theme", theme_figure, "theme-geometry.svg")):
        if name in which:
            path = os.path.join(DIR, fname)
            with open(path, "w") as fh:
                fh.write(fn())
            print(f"{path}: {os.path.getsize(path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
